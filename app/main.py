import sys
import json
import pathlib
import pickle
import requests
import numpy as np
import pandas as pd
from urllib.parse import unquote
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from dotenv import load_dotenv
import os

load_dotenv(dotenv_path=pathlib.Path(__file__).parent.parent / ".env")
VWORLD_KEY      = os.getenv("VWORLD_KEY", "").strip()
DATA_GO_KR_KEY  = unquote(os.getenv("DATA_GO_KR_KEY", "").strip())
SGIS_SERVICE_ID = os.getenv("SGIS_SERVICE_ID", "").strip()
SGIS_SECRET_KEY = os.getenv("SGIS_SECRET_KEY", "").strip()

MODEL_DIR  = pathlib.Path(__file__).parent.parent / "models"
STATIC_DIR = pathlib.Path(__file__).parent / "static"
DATA_CSV   = pathlib.Path(__file__).parent.parent / "data" / "raw" / "features_raw.csv"

app = FastAPI(title="미술학원 상권 분석")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_MODELS          = None
_DONG_DF         = None
_SGIS_TOKEN      = None
_SGIS_TOKEN_TS   = 0.0
_FEATURE_MEANS   = {}
_TRAINED_COLS    = []
_HOTSPOT         = {}
_SIM             = None
_FACILITIES      = {}     # kind -> np.ndarray (N,2) [lon,lat] : 교육시설 좌표 (지도 마커용)


def _load_facilities():
    """교육시설 좌표 캐시 로드 → {kind: ndarray[[lon,lat],...]}.
    elem=초등(school_coords), mid/high/daycare/kinder=중/고/어린이집/유치원(segment_poi)."""
    raw = pathlib.Path(__file__).parent.parent / "data" / "raw"
    fac = {}

    def _to_arr(pts):
        arr = np.array([[p[0], p[1]] for p in (pts or []) if p and len(p) == 2], dtype=float)
        return arr if len(arr) else None

    sp = raw / "school_coords.json"
    if sp.exists():
        a = _to_arr(json.load(open(sp, encoding="utf-8")))
        if a is not None:
            fac["elem"] = a
    seg = raw / "segment_poi_coords.json"
    if seg.exists():
        d = json.load(open(seg, encoding="utf-8"))
        for k in ("mid", "high", "daycare", "kinder"):
            a = _to_arr(d.get(k))
            if a is not None:
                fac[k] = a
    return fac

from src.train import (FEATURE_COLS, FEATURE_LABELS, FEATURE_META, engineer_features,
                       ensemble_predict, ensemble_member_preds, load_metrics,
                       load_feature_means, load_trained_feature_cols,
                       CAPITAL_ONLY, CAPITAL_SIDO, filter_capital)
from src.explain import explain_row
from src import similar as _similar
from src.opportunity import score_opportunity
from src import segment as _segment


def _load_models():
    models = {}
    for name in ("xgb", "lgbm", "rf", "et", "hurdle"):
        p = MODEL_DIR / f"{name}_oof_models.pkl"
        if p.exists():
            with open(p, "rb") as f:
                models[name] = pickle.load(f)
    return models


_OOF_BY_ADM = {}
_CAPITAL_PREFIX = set()   # 수도권 adm_cd7 시도 접두(2자리) 화이트리스트
_MARKET = {}              # 시군구 시장정보 (NEIS 수강료): "시도|시군구" → {...}
_SGG_BY_ADM = {}          # adm_cd7 → "시도|시군구"
_SEG = None               # 세그먼트(연령대) 수요지수 인덱스

@app.on_event("startup")
def startup():
    global _MODELS, _DONG_DF, _FEATURE_MEANS, _TRAINED_COLS, _HOTSPOT, _OOF_BY_ADM, _CAPITAL_PREFIX, _MARKET, _SGG_BY_ADM, _SEG, _FACILITIES
    _MODELS       = _load_models()
    _FACILITIES   = _load_facilities()
    _FEATURE_MEANS = load_feature_means()
    _TRAINED_COLS  = load_trained_feature_cols()
    # 행정동별 누수 없는 OOF 예측 맵 (학습셋 동은 in-sample 대신 이 값을 노출)
    _OOF_BY_ADM = {
        str(r["adm_cd7"]).strip(): int(r["oof_pred"])
        for r in load_metrics().get("dong_data", [])
        if r.get("adm_cd7") is not None and r.get("oof_pred") is not None
    }
    if DATA_CSV.exists():
        _DONG_DF = pd.read_csv(DATA_CSV)
        if "adm_cd7" in _DONG_DF.columns:
            _DONG_DF["adm_cd7"] = _DONG_DF["adm_cd7"].astype(str).str.strip()
        if CAPITAL_ONLY:                      # 수도권 한정 → 지도/유사도/검색 모두 수도권만
            _DONG_DF = filter_capital(_DONG_DF).reset_index(drop=True)
        _CAPITAL_PREFIX = set(_DONG_DF["adm_cd7"].astype(str).str[:2]) if CAPITAL_ONLY else set()
    else:
        _DONG_DF = None
    # 지역 시장정보 (NEIS 미술학원 수강료, 시군구 단위) + 행정동→시군구 매핑
    mp = pathlib.Path(__file__).parent.parent / "data" / "raw" / "market_info.json"
    _MARKET = json.load(open(mp, encoding="utf-8")) if mp.exists() else {}
    _SGG_BY_ADM = {}
    if _DONG_DF is not None and "adm_nm_full" in _DONG_DF.columns:
        for _, r in _DONG_DF.iterrows():
            parts = str(r.get("adm_nm_full", "")).split()
            if len(parts) >= 2:
                cd = str(r["adm_cd7"]); key = f"{parts[0]}|{parts[1]}"
                _SGG_BY_ADM[cd] = key
                _SGG_BY_ADM[cd[:5]] = key   # 시군구 코드(5자리) 폴백 — 미등록 읍면 대응
    hp = pathlib.Path(__file__).parent.parent / "data" / "raw" / "hotspot.json"
    if hp.exists():
        with open(hp, encoding="utf-8") as f:
            _HOTSPOT = json.load(f)
    # 유사 지점 비교 인덱스 (피처 중요도 가중)
    global _SIM
    if _DONG_DF is not None and _TRAINED_COLS:
        m = load_metrics()
        fi = m.get("feature_importance", {})
        importance = dict(zip(fi.get("features", []), fi.get("values", [])))
        try:
            _SIM = _similar.prepare(_DONG_DF, _TRAINED_COLS, importance)
        except Exception as e:
            print(f"[경고] 유사도 인덱스 빌드 실패: {e}")
    # 세그먼트(연령대) 수요지수 인덱스
    if _DONG_DF is not None:
        try:
            _SEG = _segment.build_index(_DONG_DF)
        except Exception as e:
            print(f"[경고] 세그먼트 인덱스 빌드 실패: {e}")
    n = len(_DONG_DF) if _DONG_DF is not None else 0
    fac_txt = ", ".join(f"{k}={len(v)}" for k, v in _FACILITIES.items()) or "없음"
    print(f"모델 {len(_MODELS)}개, 행정동 {n}행, 학습 피처 {len(_TRAINED_COLS)}개, "
          f"핫스팟 {len(_HOTSPOT.get('dongs', {}))}동, 교육시설[{fac_txt}] 로드")


# ── SGIS 역지오코딩 유틸 ──────────────────────────────────────────
import time as _time

def _get_sgis_token() -> str:
    global _SGIS_TOKEN, _SGIS_TOKEN_TS
    if _SGIS_TOKEN and (_time.time() - _SGIS_TOKEN_TS) < 3600:
        return _SGIS_TOKEN
    try:
        r = requests.get(
            "https://sgisapi.kostat.go.kr/OpenAPI3/auth/authentication.json",
            params={"consumer_key": SGIS_SERVICE_ID, "consumer_secret": SGIS_SECRET_KEY},
            timeout=10)
        _SGIS_TOKEN = r.json()["result"]["accessToken"]
        _SGIS_TOKEN_TS = _time.time()
        return _SGIS_TOKEN
    except Exception:
        return ""


def _sgis_geocode_address(address: str):
    """SGIS 지오코딩 API: 주소 → (adm_cd 8자리, sgg_cd 5자리, adm_nm)
    SGIS 내부코드 사용 (충북=33, 충남=34, ... 행안부 코드와 다름)"""
    try:
        token = _get_sgis_token()
        if not token:
            return None, None, None
        r = requests.get(
            "https://sgisapi.kostat.go.kr/OpenAPI3/addr/geocodewgs84.json",
            params={"accessToken": token, "address": address, "pagenum": 0, "resultcount": 1},
            timeout=10)
        data = r.json().get("result", {}).get("resultdata", [])
        if not data:
            return None, None, None
        item     = data[0]
        adm_cd8  = str(item.get("adm_cd", ""))    # 8자리 (SGIS 내부)
        sgg_cd   = str(item.get("sgg_cd", ""))    # 5자리 시군구 (SGIS 내부)
        adm_nm   = str(item.get("adm_nm", ""))
        return adm_cd8, sgg_cd, adm_nm
    except Exception:
        return None, None, None


def _sgis_live_population(sigungu_cd: str, adm_cd7: str) -> dict:
    """SGIS 인구 API에서 특정 동의 피처를 직접 가져옴 (CSV에 없을 때 사용)"""
    try:
        token = _get_sgis_token()
        if not token or not sigungu_cd:
            return {}
        r = requests.get(
            "https://sgisapi.kostat.go.kr/OpenAPI3/stats/population.json",
            params={"accessToken": token, "year": "2020",
                    "adm_cd": sigungu_cd, "low_search": "1"},
            timeout=15)
        result = r.json().get("result", [])
        for item in result:
            cd = str(item.get("adm_cd", ""))
            if cd[:7] == adm_cd7:
                def _f(k): return float(item.get(k, 0) or 0)
                return {
                    "tot_ppltn":       _f("tot_ppltn"),
                    "ppltn_dnsty":     _f("ppltn_dnsty"),
                    "avg_fmember":     _f("avg_fmember_cnt"),
                    "households":      _f("tot_family"),
                    "avg_age":         _f("avg_age"),
                    "single_hh_ratio": 0.30,
                    "non_apt_ratio":   0.052,
                    "bila_ratio":      0.085,
                    "juv_suprt_per":   float(item.get("juv_suprt_per") or 14.2),
                    "corp_cnt":        float(item.get("corp_cnt") or 1446),
                    "adm_nm":          item.get("adm_nm", ""),
                }
        return {}
    except Exception:
        return {}


# ── 공통 유틸 ──────────────────────────────────────────────────────
def _geocode(address: str):
    candidates = [
        (address, "parcel"), (address, "road"),
        (" ".join(address.split()[:-1]), "parcel"),
        (" ".join(address.split()[:-1]), "road"),
    ]
    for addr, t in candidates:
        if not addr.strip():
            continue
        try:
            r = requests.get("https://api.vworld.kr/req/address", params={
                "service": "address", "request": "getcoord", "version": "2.0",
                "crs": "epsg:4326", "address": addr, "refine": "true",
                "format": "json", "type": t, "key": VWORLD_KEY,
            }, timeout=10)
            resp = r.json()
            if resp.get("response", {}).get("status") == "OK":
                pt = resp["response"]["result"]["point"]
                return float(pt["x"]), float(pt["y"])
        except Exception:
            continue
    return None, None


def _haversine_dist_km(lon1, lat1, lons_arr, lats_arr):
    R = 6371.0
    clon, clat = np.radians(lon1), np.radians(lat1)
    d_lat = np.radians(lats_arr) - clat
    d_lon = np.radians(lons_arr) - clon
    a = np.sin(d_lat / 2) ** 2 + np.cos(clat) * np.cos(np.radians(lats_arr)) * np.sin(d_lon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def _get_dong_features(address: str, lon: float, lat: float) -> dict:
    """
    피처 조회 우선순위:
    1) SGIS 지오코딩(주소) → 정확한 adm_cd7로 CSV 조회
    2) CSV에 없으면 SGIS population API 직접 호출 (비수도권 등 학습 범위 밖)
    3) 둘 다 실패 시 nearest-centroid 폴백 + ood_distance 경고
    """
    if _DONG_DF is None or len(_DONG_DF) == 0:
        return {}

    # --- 경로 1: SGIS 지오코딩으로 정확한 adm_cd 획득 ---
    adm_cd8, sgg_cd, adm_nm_sgis = _sgis_geocode_address(address)
    if adm_cd8 and len(adm_cd8) >= 7:
        adm_cd7 = adm_cd8[:7]
        if "adm_cd7" in _DONG_DF.columns:
            mask = _DONG_DF["adm_cd7"] == adm_cd7
            if mask.any():
                row = _DONG_DF[mask].iloc[0]
                result = {k: float(row.get(k, 0)) for k in FEATURE_COLS}
                result["tot_ppltn"]    = float(row.get("tot_ppltn", 0))  # 가지치기됐어도 기회점수가 사용
                result["adm_nm"]       = str(row.get("adm_nm", adm_nm_sgis or ""))
                result["adm_cd7"]      = adm_cd7   # 정직한 OOF 예측 조회용
                result["ood_distance"] = 0.0
                return result

        # --- 경로 2: CSV에 없음 → SGIS 인구 API 직접 호출 ---
        if sgg_cd:
            live = _sgis_live_population(sgg_cd, adm_cd7)
            if live:
                result = {k: live.get(k, 0.0) for k in FEATURE_COLS}
                result["tot_ppltn"]    = float(live.get("tot_ppltn", 0))  # 기회점수용
                result["adm_nm"]       = live.get("adm_nm", adm_nm_sgis or "")
                result["adm_cd7"]      = adm_cd7
                result["ood_distance"] = 0.0
                return result

    # --- 경로 3: nearest-centroid 폴백 ---
    dists = _haversine_dist_km(lon, lat,
                                _DONG_DF["centroid_lon"].values,
                                _DONG_DF["centroid_lat"].values)
    idx   = int(np.argmin(dists))
    row   = _DONG_DF.iloc[idx]
    result = {k: float(row.get(k, 0)) for k in FEATURE_COLS}
    result["tot_ppltn"]    = float(row.get("tot_ppltn", 0))  # 기회점수용
    result["adm_nm"]       = str(row.get("adm_nm", ""))
    result["adm_cd7"]      = str(row.get("adm_cd7", ""))   # 시군구·OOF 매핑용
    result["ood_distance"] = round(float(dists[idx]), 1)
    return result


def _nearest_dong(lon: float, lat: float) -> dict:
    """레거시 호환: address 없을 때 nearest-centroid만 사용"""
    return _get_dong_features("", lon, lat)


def _count_laundry(lon: float, lat: float) -> dict:
    # 반경 1km 내 '미술학원만' 서버측 업종필터(indsSclsCd=P10611)로 조회.
    # 업종필터 없이 전 업종을 받으면 밀집지(대치동 ≈1만개)에서 페이지 누락 → 과소집계.
    # 필터하면 수십~수백개라 누락 없이 정확/빠름. 이후 KSIC P85622로 순수 미술학원만.
    all_items = []
    page = 1
    while True:
        r = requests.get(
            "https://apis.data.go.kr/B553077/api/open/sdsc2/storeListInRadius",
            params={"serviceKey": DATA_GO_KR_KEY, "pageNo": page,
                    "numOfRows": 1000, "radius": 1000,
                    "cx": lon, "cy": lat, "indsSclsCd": "P10611", "type": "json"}, timeout=30)
        body = r.json().get("body", {})
        items = body.get("items", [])
        if not items:
            break
        all_items.extend(items)
        if len(all_items) >= body.get("totalCount", 0):
            break
        page += 1
    if not all_items:
        return {"count": 0, "locations": []}
    df = pd.DataFrame(all_items)
    # 학습 타겟과 동일 정의(순수 미술학원 KSIC P85622)로 집계. ksicCd 없으면 업종명 폴백.
    if "ksicCd" in df.columns:
        mask = df["ksicCd"] == "P85622"
    else:
        mask = df.get("indsSclsNm", pd.Series()) == "미술학원"
    laundry_df = df[mask] if mask.any() else pd.DataFrame()
    # 입시 미술학원 제외 (컨셉: 입시 제외 종합 미술학원 — 학습 타겟과 동일 규칙)
    if len(laundry_df) and "bizesNm" in laundry_df.columns:
        _ipsi = "입시|미대|예고|예중|실기|디자인학원|미술대학|정시|수시|수능"
        laundry_df = laundry_df[~laundry_df["bizesNm"].astype(str).str.contains(_ipsi, na=False)]
    locations = []
    for _, row in laundry_df.iterrows():
        try:
            lat_v = float(row.get("lat", 0) or 0)
            lon_v = float(row.get("lon", 0) or 0)
            if lat_v and lon_v:
                locations.append({
                    "name": str(row.get("bizesNm", "")),
                    "addr": str(row.get("rdnmAdr", row.get("lnoAdr", ""))),
                    "lat": lat_v,
                    "lon": lon_v,
                })
        except Exception:
            pass
    return {"count": len(locations), "locations": locations}


# ── 페이지 라우트 ──────────────────────────────────────────────────
@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


# ── 수도권 검색 범위 제한 ─────────────────────────────────────────
def _assert_capital(address: str, lon: float = None, lat: float = None):
    """CAPITAL_ONLY일 때 수도권(서울·경기·인천) 밖 주소면 400.

    ① SGIS가 풀리면 시도코드(adm_cd8 앞 2자리)로 판정 — 가장 정확.
    ② SGIS가 시도 접두 없는 주소('서대문구 북아현동' 등)를 못 풀면 좌표로 폴백 —
       최근접 수도권 행정동 centroid까지 10km 이내면 수도권으로 간주.
    """
    if not CAPITAL_ONLY:
        return
    msg = "현재 수도권(서울·경기·인천)만 분석을 지원합니다. 해당 범위의 주소로 검색해 주세요."
    # ① SGIS 시도코드 판정
    adm_cd8, _, _ = _sgis_geocode_address(address)
    if adm_cd8 and len(str(adm_cd8)) >= 2:
        if str(adm_cd8)[:2] in _CAPITAL_PREFIX:
            return
        raise HTTPException(400, msg)
    # ② SGIS 실패 → 좌표로 최근접 수도권 동 거리 판정
    if lon is None or lat is None:
        lon, lat = _geocode(address)
    if lon is not None and _DONG_DF is not None and len(_DONG_DF):
        d = _haversine_dist_km(lon, lat,
                               _DONG_DF["centroid_lon"].values,
                               _DONG_DF["centroid_lat"].values)
        if float(np.min(d)) <= 10.0:
            return
    raise HTTPException(400, msg)


# ── 기회 점수 계산 (또래 보정 + 확신도 + 시장규모) ────────────────
def _peer_avg(features, exclude_adm=None):
    """유사 상권(또래) top-5의 실제 미술학원 평균. 기회점수·세그먼트가 공유."""
    if _SIM is None:
        return None
    try:
        provided = {c: float(features.get(c, 0)) for c in _TRAINED_COLS}
        sims = _similar.query(_SIM, provided, k=5, exclude_adm=exclude_adm)
        if sims:
            return float(np.mean([s["laundry_cnt"] for s in sims]))
    except Exception:
        pass
    return None


def _compute_opportunity(X, predicted, actual, features, exclude_adm=None, peer_avg=None):
    """유사 상권 또래 평균 + 앙상블 분산(확신도)을 모아 기회 점수를 낸다."""
    # 앙상블 멤버 분산 = 예측 확신도
    pred_spread = None
    try:
        members = ensemble_member_preds(_MODELS, X)   # (n_models, 1)
        pred_spread = float(members[:, 0].std())
    except Exception:
        pred_spread = None
    return score_opportunity(
        predicted, actual, peer_avg=peer_avg,
        market_pop=float(features.get("tot_ppltn", 0) or 0),
        pred_spread=pred_spread, ood_km=float(features.get("ood_distance", 0.0)),
    )


# ── 지역 시장정보 (NEIS 미술학원 수강료, 시군구 단위) ──────────────
def _market_for(adm_cd7):
    a = str(adm_cd7).strip()
    key = _SGG_BY_ADM.get(a) or _SGG_BY_ADM.get(a[:5])
    m = _MARKET.get(key) if key else None
    if not m or m.get("tuition_median") is None:
        return None
    return {"sigungu": key.split("|")[1], **m}


# ── 예측 API ──────────────────────────────────────────────────────
def _compute_segment(adm_cd7, selected, actual=None, peer_avg=None, predicted=None):
    """선택된 세그먼트(연령대) 조합의 수요지수 + 또래 보정 공급 판정. 미선택 시 None."""
    if _SEG is None or not selected:
        return None
    try:
        return _SEG.score(adm_cd7, selected, actual=actual,
                          peer_avg=peer_avg, predicted=predicted)
    except Exception:
        return None


def _parse_segments(raw: str):
    """'유아,중등' → ['유아','중등'] (유효 세그먼트만)."""
    if not raw:
        return []
    out = []
    for s in str(raw).replace("|", ",").split(","):
        s = s.strip()
        if s in _segment.SEGMENTS and s not in out:
            out.append(s)
    return out


@app.get("/predict")
def predict(address: str, segments: str = ""):
    lon, lat = _geocode(address)
    if lon is None:
        raise HTTPException(400, "주소를 찾을 수 없습니다.")
    _assert_capital(address, lon, lat)
    features = _get_dong_features(address, lon, lat)
    if not features:
        raise HTTPException(500, "행정동 데이터 없음.")
    feat_cols = _TRAINED_COLS if _TRAINED_COLS else FEATURE_COLS
    X = engineer_features(pd.DataFrame([{k: float(features.get(k, 0)) for k in feat_cols}]))
    if not _MODELS:
        raise HTTPException(500, "모델 없음. run_train.py 먼저 실행하세요.")
    live_pred = int(ensemble_predict(_MODELS, X)[0])
    # 학습셋에 포함된 행정동이면 in-sample(live) 대신 누수 없는 OOF 예측을 노출.
    # (이렇게 해야 '예측=실제' 완벽일치 demo가 사라지고 잔차가 정직해진다.)
    adm_cd7   = str(features.get("adm_cd7", "")).strip()
    oof_pred  = _OOF_BY_ADM.get(adm_cd7)
    predicted = oof_pred if oof_pred is not None else live_pred
    pred_kind = "oof" if oof_pred is not None else "model"
    laundry_info = _count_laundry(lon, lat)
    actual    = laundry_info["count"]
    ood_dist  = float(features.get("ood_distance", 0.0))
    peer_avg  = _peer_avg(features, exclude_adm=adm_cd7 or None)  # 기회·세그먼트 공유
    response  = {
        "address":   address,
        "lon": lon, "lat": lat,
        "adm_nm":    str(features.get("adm_nm", "")),
        "features":  {k: float(features.get(k, 0)) for k in feat_cols},
        "predicted": predicted,
        "pred_kind": pred_kind,   # oof=학습셋(정직한 일반화 예측) / model=신규입력
        "actual":    actual,
        "opportunity": _compute_opportunity(X, predicted, actual, features,
                                            exclude_adm=adm_cd7 or None, peer_avg=peer_avg),
        "market_info": _market_for(adm_cd7),
        "segment": _compute_segment(adm_cd7, _parse_segments(segments),
                                    actual=actual, peer_avg=peer_avg, predicted=predicted),
        "segment_options": _segment.SEG_ORDER,
        "laundry_locations": laundry_info["locations"],
    }
    if ood_dist > 10.0:
        response["ood_warning"] = (
            f"학습 데이터 최근접 행정동까지 {ood_dist}km — "
            "이 지역 데이터가 학습 셋에 없어 정확도가 낮을 수 있습니다."
        )
    return response


# ── 시뮬레이션 API (피처값 직접 입력 — 학습된 모든 피처 자동 지원) ──
def _parse_feature_qp(qp) -> dict:
    """쿼리파라미터에서 학습 피처값만 추출 (숫자 변환 가능한 것만)."""
    provided = {}
    for col in _TRAINED_COLS:
        if col in qp:
            try:
                provided[col] = float(qp[col])
            except (TypeError, ValueError):
                pass
    return provided


@app.get("/simulate")
def simulate(request: Request):
    if not _MODELS:
        raise HTTPException(500, "모델 없음.")
    provided = _parse_feature_qp(request.query_params)
    X = _build_explain_row(provided)   # 미입력 피처는 학습 평균값으로 대체
    predicted = int(ensemble_predict(_MODELS, X)[0])
    return {"predicted": predicted, "inputs": X.iloc[0].to_dict(),
            "used_means": [c for c in _TRAINED_COLS if c not in provided]}


# ── SHAP 근거 분석 API ────────────────────────────────────────────
def _build_explain_row(provided: dict) -> pd.DataFrame:
    """제공된 피처값 + 미입력은 학습 평균으로 채워 엔지니어링된 X 반환."""
    row = {}
    for col in _TRAINED_COLS:
        val = provided.get(col)
        if val is None:
            val = _FEATURE_MEANS.get(col, FEATURE_META.get(col, {}).get("default", 0))
        row[col] = float(val)
    return engineer_features(pd.DataFrame([row]))


@app.get("/api/explain")
def api_explain(request: Request, address: str = None):
    """예측 근거를 피처별 SHAP 기여도로 반환.

    address 가 주어지면 행정동 피처를 조회해 설명, 아니면 입력 피처값으로 설명.
    """
    if not _MODELS:
        raise HTTPException(500, "모델 없음.")

    if address:
        lon, lat = _geocode(address)
        if lon is None:
            raise HTTPException(400, "주소를 찾을 수 없습니다.")
        _assert_capital(address, lon, lat)
        feats = _get_dong_features(address, lon, lat)
        if not feats:
            raise HTTPException(500, "행정동 데이터 없음.")
        provided = {c: float(feats.get(c, 0)) for c in _TRAINED_COLS}
    else:
        provided = _parse_feature_qp(request.query_params)

    X = _build_explain_row(provided)
    predicted = int(ensemble_predict(_MODELS, X)[0])
    result = explain_row(_MODELS, X, FEATURE_LABELS)
    result["predicted"] = predicted
    return result


# ── 유사 지점 비교 API ────────────────────────────────────────────
@app.get("/api/similar")
def api_similar(request: Request, address: str = None, k: int = 5):
    """상권 프로파일이 닮은 행정동 top-k + 갭 분석 반환."""
    if _SIM is None:
        raise HTTPException(404, "유사도 인덱스 없음.")
    if not _MODELS:
        raise HTTPException(500, "모델 없음.")

    exclude_adm = None
    if address:
        lon, lat = _geocode(address)
        if lon is None:
            raise HTTPException(400, "주소를 찾을 수 없습니다.")
        _assert_capital(address, lon, lat)
        feats = _get_dong_features(address, lon, lat)
        if not feats:
            raise HTTPException(500, "행정동 데이터 없음.")
        provided = {c: float(feats.get(c, 0)) for c in _TRAINED_COLS}
        # 조회된 동 자기 자신은 비교에서 제외
        adm8, _, _ = _sgis_geocode_address(address)
        if adm8 and len(adm8) >= 7:
            exclude_adm = adm8[:7]
    else:
        provided = _parse_feature_qp(request.query_params)

    X = _build_explain_row(provided)
    predicted = int(ensemble_predict(_MODELS, X)[0])
    sims = _similar.query(_SIM, provided, k=k, exclude_adm=exclude_adm)
    cluster = _similar.assign_cluster(_SIM, provided)

    sim_avg = round(float(np.mean([s["laundry_cnt"] for s in sims])), 1) if sims else 0.0
    gap = round(predicted - sim_avg, 1)
    if gap <= -1.5:
        verdict = "공백 가능성 — 유사 상권 대비 미술학원이 적어 진입 기회"
    elif gap >= 1.5:
        verdict = "포화 주의 — 유사 상권 대비 미술학원이 많음"
    else:
        verdict = "유사 상권과 비슷한 수준"
    return {
        "predicted": predicted,
        "similar": sims,
        "similar_avg_laundry": sim_avg,
        "gap": gap,
        "verdict": verdict,
        "cluster": cluster,
    }


# ── 데이터/메트릭 API ─────────────────────────────────────────────
@app.get("/api/feature_meta")
def api_feature_meta():
    """피처별 메타 + 학습 평균값 + 학습 포함 여부 반환"""
    result = []
    for col, meta in FEATURE_META.items():
        if _TRAINED_COLS and col not in _TRAINED_COLS:
            continue   # 가지치기된 피처는 슬라이더에서 숨김
        result.append({
            "key":      col,
            "label":    meta["label"],
            "unit":     meta["unit"],
            "category": meta["category"],
            "default":  meta["default"],
            "min":      meta["min"],
            "max":      meta["max"],
            "step":     meta["step"],
            "fmt":      meta["fmt"],
            "mean":     _FEATURE_MEANS.get(col),
            "trained":  col in _TRAINED_COLS,
        })
    return {"features": result, "trained_cols": _TRAINED_COLS}


@app.get("/api/metrics")
def api_metrics():
    m = load_metrics()
    if not m:
        raise HTTPException(404, "metrics.json 없음. run_train.py 실행 후 재시도.")
    return m


@app.get("/api/ablation")
def api_ablation(disabled: str = ""):
    """피처 제거 실험: disabled 피처를 평균값으로 대체 후 전체 R²/MAE 반환"""
    from sklearn.metrics import r2_score, mean_absolute_error
    if _DONG_DF is None or not _MODELS:
        raise HTTPException(500, "데이터 또는 모델 없음.")

    disabled_set = set(d.strip() for d in disabled.split(",") if d.strip())
    feat_cols = _TRAINED_COLS if _TRAINED_COLS else FEATURE_COLS
    target_col = "laundry_cnt"

    df = _DONG_DF.dropna(subset=feat_cols + [target_col]).copy()
    df = df[df["tot_ppltn"] > 0].reset_index(drop=True)

    X = engineer_features(df[feat_cols].copy())
    for col in disabled_set:
        if col in X.columns:
            X[col] = _FEATURE_MEANS.get(col, X[col].mean())

    y = df[target_col]
    preds = ensemble_predict(_MODELS, X)
    r2  = float(r2_score(y, preds))
    mae = float(mean_absolute_error(y, preds))

    return {
        "disabled": list(disabled_set),
        "n_samples": len(df),
        "r2":  round(r2, 4),
        "mae": round(mae, 3),
        "insample": True,   # 재학습 없는 in-sample 절대값 → 피처 제거 시 Δ(상대비교)만 유효
    }


@app.get("/api/dong_map")
def api_dong_map():
    if _DONG_DF is None:
        raise HTTPException(404, "데이터 없음.")
    cols = ["adm_nm", "centroid_lon", "centroid_lat", "laundry_cnt"] + FEATURE_COLS
    available = [c for c in cols if c in _DONG_DF.columns]
    df = _DONG_DF[available].dropna(subset=["centroid_lon", "centroid_lat"])
    return df.rename(columns={"centroid_lon": "lon", "centroid_lat": "lat"}).to_dict(orient="records")


@app.get("/api/facilities")
def api_facilities(kinds: str = "", lon: float = None, lat: float = None,
                   radius_km: float = 1.0, limit: int = 3000):
    """세그먼트(타겟 연령층) 대응 교육시설 좌표.

    kinds: elem,mid,high,daycare,kinder 중 콤마 구분.
    lon·lat 주면 반경(radius_km) 내로 필터(주소 분석용), 없으면 전국(수도권 분포용).
    시설이 limit보다 많으면 균등 다운샘플(전국 오버레이 경량화). limit=0이면 전체.
    반환: {kind: {points:[[lon,lat],...], total, shown, truncated}}
    """
    wanted = [k.strip() for k in kinds.split(",") if k.strip()]
    out = {}
    for k in wanted:
        pts = _FACILITIES.get(k)
        if pts is None or len(pts) == 0:
            out[k] = {"points": [], "total": 0, "shown": 0, "truncated": False}
            continue
        if lon is not None and lat is not None:
            d = _haversine_dist_km(lon, lat, pts[:, 0], pts[:, 1])
            sel = pts[d <= radius_km]
        else:
            sel = pts
        total = int(len(sel))
        arr = sel
        truncated = False
        if limit and total > limit:
            step = int(np.ceil(total / limit))
            arr = sel[::step]
            truncated = True
        out[k] = {
            "points": [[round(float(x), 6), round(float(y), 6)] for x, y in arr],
            "total": total, "shown": int(len(arr)), "truncated": truncated,
        }
    return out


@app.get("/api/housing_map")
def api_housing_map():
    """행정동별 주택유형 밀집도 (빌라·다세대 / 비아파트 비율) — 지도 밀집 오버레이용."""
    if _DONG_DF is None:
        raise HTTPException(404, "데이터 없음.")
    cols = ["adm_nm", "centroid_lon", "centroid_lat", "bila_ratio", "non_apt_ratio"]
    avail = [c for c in cols if c in _DONG_DF.columns]
    df = _DONG_DF[avail].dropna(subset=["centroid_lon", "centroid_lat"])
    recs = []
    for _, r in df.iterrows():
        recs.append({
            "adm_nm": r.get("adm_nm"),
            "lon": round(float(r["centroid_lon"]), 6),
            "lat": round(float(r["centroid_lat"]), 6),
            "bila_ratio":    None if pd.isna(r.get("bila_ratio"))    else round(float(r["bila_ratio"]), 4),
            "non_apt_ratio": None if pd.isna(r.get("non_apt_ratio")) else round(float(r["non_apt_ratio"]), 4),
        })
    return recs


@app.get("/api/apartments")
def api_apartments(lon: float, lat: float, radius_km: float = 1.0, limit: int = 150):
    """분석 지점 반경 내 아파트 단지 (VWorld POI 실시간, 단지명 기준 중복 제거).

    전국 아파트는 32만+개라 사전수집이 비현실적 → 미술학원 라이브카운트처럼 그 자리에서 조회.
    '아파트' 키워드 POI엔 관리사무소·상가 등 하위항목이 섞여 나오므로 단지명 접두로 dedupe.
    """
    if not VWORLD_KEY:
        return {"points": [], "total": 0}
    dlat = radius_km / 111.0                 # 위도 1도 ≈ 111km
    dlon = radius_km / 88.0                  # 경도 1도 ≈ 88km (@37.5°N)
    bbox = f"{lon-dlon},{lat-dlat},{lon+dlon},{lat+dlat}"
    seen = {}
    try:
        for page in range(1, 6):             # 최대 5페이지(500 원시) — 1km 반경엔 충분
            r = requests.get("https://api.vworld.kr/req/search", params={
                "service": "search", "request": "search", "version": "2.0",
                "crs": "EPSG:4326", "query": "아파트", "type": "PLACE",
                "format": "json", "errorformat": "json",
                "size": 100, "page": page, "bbox": bbox, "key": VWORLD_KEY,
            }, timeout=8)
            resp = r.json().get("response", {})
            if resp.get("status") != "OK":
                break
            items = resp.get("result", {}).get("items", [])
            if not items:
                break
            for it in items:
                title = str(it.get("title", ""))
                idx = title.find("아파트")
                if idx == -1:
                    continue                 # 아파트가 아닌 POI 제외
                name = title[:idx + 3].strip()   # 단지명(관리사무소·상가 등 접미 제거)
                pt = it.get("point", {})
                try:
                    px, py = float(pt.get("x", 0)), float(pt.get("y", 0))
                except Exception:
                    continue
                if not (px and py) or name in seen:
                    continue
                d = _haversine_dist_km(lon, lat, np.array([px]), np.array([py]))[0]
                if d <= radius_km:
                    seen[name] = [round(px, 6), round(py, 6)]
            total = int(resp.get("record", {}).get("total", 0))
            if page * 100 >= total:
                break
    except Exception as e:
        print(f"[아파트 조회 오류] {e}")
    pts = [{"name": n, "lon": c[0], "lat": c[1]} for n, c in list(seen.items())[:limit]]
    return {"points": pts, "total": len(pts)}


@app.get("/api/hotspot")
def api_hotspot():
    """LISA 핫스팟 분석 결과 + 좌표 (지도 오버레이용)."""
    if not _HOTSPOT or _DONG_DF is None:
        raise HTTPException(404, "핫스팟 데이터 없음. src/hotspot.py 실행 필요.")
    dongs = _HOTSPOT.get("dongs", {})
    points = []
    for _, row in _DONG_DF.iterrows():
        cd = str(row.get("adm_cd7", ""))
        h  = dongs.get(cd)
        if not h or pd.isna(row.get("centroid_lon")) or pd.isna(row.get("centroid_lat")):
            continue
        if h["cat"] == "NS":
            continue   # 유의하지 않은 동은 오버레이에서 제외 (경량화)
        points.append({
            "adm_nm": str(row.get("adm_nm", "")),
            "lon": float(row["centroid_lon"]), "lat": float(row["centroid_lat"]),
            "laundry_cnt": int(row.get("laundry_cnt", 0)),
            "cat": h["cat"], "lisa": h["lisa"], "p": h["p"],
        })
    return {
        "global_moran_i": _HOTSPOT.get("global_moran_i"),
        "counts": _HOTSPOT.get("counts", {}),
        "points": points,
    }
