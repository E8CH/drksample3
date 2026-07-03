# -*- coding: utf-8 -*-
"""세그먼트 수요 시설 밀도 피처 수집 → features_raw.csv.

각 행정동 centroid 반경 1km 내 시설 수 = 해당 세그먼트 '수요' 신호.
- mid_cnt     : 중학교 수   (중등 수요)  — NEIS schoolInfo 중학교
- high_cnt    : 고등학교 수 (고등 수요)  — NEIS schoolInfo 고등학교
- daycare_cnt : 어린이집 수 (유아 수요)  — VWorld POI '어린이집'
(초등=school_cnt 이미 수집, 성인=corp_cnt·single_hh_ratio 기존 보유)

캐시: data/raw/segment_poi_coords.json {kind: [[lon,lat],...]}. 있으면 재호출 안 함.
"""
import os, time, json, pathlib
import numpy as np, pandas as pd
import requests
from dotenv import load_dotenv

ROOT = pathlib.Path(__file__).parent.parent
load_dotenv(ROOT / ".env")
NEIS_KEY   = os.getenv("NEIS_KEY", "").strip()
VWORLD_KEY = os.getenv("VWORLD_KEY", "").strip()
CSV    = ROOT / "data" / "raw" / "features_raw.csv"
COORDS = ROOT / "data" / "raw" / "segment_poi_coords.json"
OFFICES = {"B10": "서울특별시", "E10": "인천광역시", "J10": "경기도"}


def _geocode(address: str):
    for addr in (address, " ".join(address.split()[:-1])):
        if not addr.strip():
            continue
        try:
            r = requests.get("https://api.vworld.kr/req/address", params={
                "service": "address", "request": "getcoord", "version": "2.0",
                "crs": "epsg:4326", "address": addr, "refine": "true",
                "format": "json", "type": "road", "key": VWORLD_KEY}, timeout=10)
            resp = r.json()
            if resp.get("response", {}).get("status") == "OK":
                pt = resp["response"]["result"]["point"]
                return float(pt["x"]), float(pt["y"])
        except Exception:
            continue
    return None, None


def neis_schools(knd: str) -> list:
    """NEIS 수도권 학교 명부 → 지오코딩 좌표 [[lon,lat],...]."""
    rows = []
    for off in OFFICES:
        page = 1
        while True:
            j = requests.get("https://open.neis.go.kr/hub/schoolInfo", params={
                "KEY": NEIS_KEY, "Type": "json", "pIndex": page, "pSize": 1000,
                "ATPT_OFCDC_SC_CODE": off, "SCHUL_KND_SC_NM": knd}, timeout=30).json()
            if "schoolInfo" not in j:
                break
            r = j["schoolInfo"][1]["row"]; rows += r
            if len(r) < 1000:
                break
            page += 1
    print(f"  [{knd}] 명부 {len(rows)}개, 지오코딩 시작")
    coords, miss = [], 0
    for i, s in enumerate(rows):
        addr = str(s.get("ORG_RDNMA", "")).strip()
        lon, lat = _geocode(addr) if addr else (None, None)
        if lon and lat:
            coords.append([lon, lat])
        else:
            miss += 1
        if (i + 1) % 300 == 0:
            print(f"    {i+1}/{len(rows)} (성공 {len(coords)})")
        time.sleep(0.1)
    print(f"  [{knd}] 좌표 {len(coords)} (실패 {miss})")
    return coords


def vworld_poi(query: str) -> list:
    """VWorld 키워드 검색 → title 필터·중복제거된 좌표 [[lon,lat],...]."""
    coords, page = [], 1
    while True:
        r = requests.get("https://api.vworld.kr/req/search", params={
            "service": "search", "request": "search", "version": "2.0",
            "crs": "EPSG:4326", "query": query, "type": "PLACE",
            "format": "json", "size": 1000, "page": page, "key": VWORLD_KEY}, timeout=20)
        d = json.loads(r.text, strict=False)
        if d.get("response", {}).get("status") != "OK":
            break
        items = d["response"].get("result", {}).get("items", [])
        if not items:
            break
        for it in items:
            title = str(it.get("title", ""))
            if query not in title:
                continue
            if any(x in title for x in ["입구", "정류장", "버스", "방면", "사거리", "삼거리", "후문", "정문", "앞"]):
                continue
            pt = it.get("point", {})
            lon, lat = float(pt.get("x", 0) or 0), float(pt.get("y", 0) or 0)
            if lon and lat:
                coords.append((round(lon, 4), round(lat, 4)))  # ~11m 격자 dedup
        total = int(d["response"]["record"].get("total", 0))
        if page * 1000 >= total or page >= 40:
            break
        page += 1; time.sleep(0.15)
    coords = [list(c) for c in {c for c in coords}]
    print(f"  [{query}] 중복제거 좌표 {len(coords)}")
    return coords


def get_coords() -> dict:
    # 키별 수집 방법 (캐시에 없는 것만 새로 받음)
    SOURCES = {
        "mid":     lambda: neis_schools("중학교"),
        "high":    lambda: neis_schools("고등학교"),
        "daycare": lambda: vworld_poi("어린이집"),
        "kinder":  lambda: vworld_poi("유치원"),
    }
    c = json.load(open(COORDS, encoding="utf-8")) if COORDS.exists() else {}
    changed = False
    for k, fn in SOURCES.items():
        if k not in c:
            print(f"[수집] {k} (캐시 없음)")
            c[k] = fn(); changed = True
        else:
            print(f"[캐시] {k}={len(c[k])}")
    if changed:
        json.dump(c, open(COORDS, "w", encoding="utf-8"), ensure_ascii=False)
    return c


def _count(df, pts, r_km=1.0):
    if not pts:
        return np.zeros(len(df), dtype=int)
    plon = np.radians([p[0] for p in pts]); plat = np.radians([p[1] for p in pts])
    R = 6371.0; out = []
    for _, row in df.iterrows():
        clon, clat = np.radians(row["centroid_lon"]), np.radians(row["centroid_lat"])
        a = np.sin((plat-clat)/2)**2 + np.cos(clat)*np.cos(plat)*np.sin((plon-clon)/2)**2
        d = R*2*np.arctan2(np.sqrt(a), np.sqrt(1-a))
        out.append(int((d <= r_km).sum()))
    return np.array(out)


def enrich():
    c = get_coords()
    df = pd.read_csv(CSV)
    df["mid_cnt"]     = _count(df, c["mid"])
    df["high_cnt"]    = _count(df, c["high"])
    df["daycare_cnt"] = _count(df, c["daycare"])
    df["kinder_cnt"]  = _count(df, c["kinder"])
    df.to_csv(CSV, index=False, encoding="utf-8-sig")
    cap = df["adm_nm_full"].astype(str).str.split().str[0].isin(["서울특별시", "경기도", "인천광역시"])
    for col in ["mid_cnt", "high_cnt", "daycare_cnt", "kinder_cnt"]:
        print(f"{col}: 수도권 mean={df.loc[cap, col].mean():.2f} max={df.loc[cap, col].max()}")
    print(f"→ {CSV}")


if __name__ == "__main__":
    enrich()
