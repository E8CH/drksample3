"""
추가 피처 수집 2차:
  - officetel_ratio   : 오피스텔 가구 비율 (KOSIS DT_1JC1505, 시군구)
  - convenience_cnt   : 반경 1km 편의점 수 (소상공인진흥공단, 행정동)
  - cafe_cnt          : 반경 1km 카페 수   (소상공인진흥공단, 행정동)
  - avg_monthly_rent  : 평균 월세금액(만원) (국토부 실거래가, 시군구)
"""
import time, pathlib, requests, pandas as pd
import xml.etree.ElementTree as ET
from dotenv import load_dotenv
import os

requests.packages.urllib3.disable_warnings()

ROOT = pathlib.Path(__file__).parent.parent
load_dotenv(ROOT / ".env")
KOSIS_KEY      = os.getenv("KOSIS_KEY", "").strip()
DATA_GO_KR_KEY = os.getenv("DATA_GO_KR_KEY", "").strip()
try:
    from urllib.parse import unquote
    DATA_GO_KR_KEY = unquote(DATA_GO_KR_KEY)
except Exception:
    pass


# ── 오피스텔 비율 (KOSIS) ───────────────────────────────────────────
def fetch_officetel_ratio() -> pd.DataFrame:
    print("\n[오피스텔 비율] KOSIS DT_1JC1505 수집...")
    BASE = "https://kosis.kr/openapi/Param/statisticsParameterData.do"
    r = requests.get(BASE, params={
        "method": "getList", "apiKey": KOSIS_KEY, "format": "json",
        "jsonVD": "Y", "orgId": "101", "prdSe": "Y",
        "startPrdDe": "2020", "endPrdDe": "2020",
        "tblId": "DT_1JC1505", "itmId": "T00 T201",
        "objL1": "ALL", "objL2": "0",
    }, timeout=60, verify=False)
    data = r.json()
    if not isinstance(data, list):
        print(f"  오류: {data}")
        return pd.DataFrame(columns=["sigungu_cd", "officetel_ratio"])

    rows = [x for x in data if len(x.get("C1", "")) == 5]
    print(f"  5자리 코드 {len(rows)}건")
    if not rows:
        return pd.DataFrame(columns=["sigungu_cd", "officetel_ratio"])

    df = pd.DataFrame(rows)
    df["DT"] = pd.to_numeric(df["DT"], errors="coerce").fillna(0)
    piv = df.pivot_table(index="C1", columns="ITM_ID",
                         values="DT", aggfunc="first").reset_index()
    piv.columns.name = None

    if "T00" not in piv.columns:
        print("  T00(일반가구 합계) 컬럼 없음")
        return pd.DataFrame(columns=["sigungu_cd", "officetel_ratio"])
    if "T201" not in piv.columns:
        piv["T201"] = 0.0

    piv["officetel_ratio"] = (piv["T201"].fillna(0) /
                               piv["T00"].replace(0, 1)).clip(0, 1).round(4)
    piv["sigungu_cd"] = piv["C1"].astype(str)
    result = piv[["sigungu_cd", "officetel_ratio"]]
    print(f"  완료: {len(result)}건, mean={result['officetel_ratio'].mean():.4f}")
    return result


# ── 편의점·카페 수 (소상공인진흥공단 반경 검색) ───────────────────
SBIZ_URL = "https://apis.data.go.kr/B553077/api/open/sdsc2/storeListInRadius"

CONV_NAMES = {"편의점"}
CAFE_NAMES = {"커피숍", "카페", "커피전문점", "베이커리카페", "제과점"}

def _query_radius(lon: float, lat: float, radius: int = 1000) -> list:
    all_items, page = [], 1
    while True:
        try:
            r = requests.get(SBIZ_URL, params={
                "serviceKey": DATA_GO_KR_KEY, "pageNo": page,
                "numOfRows": 1000, "radius": radius,
                "cx": lon, "cy": lat, "type": "json",
            }, timeout=30)
            body = r.json().get("body", {})
            items = body.get("items", [])
            if not items:
                break
            all_items.extend(items)
            if len(all_items) >= body.get("totalCount", 0):
                break
            page += 1
        except Exception:
            break
    return all_items


def fetch_business_counts(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n[편의점/카페] 소상공인진흥공단 반경 1km 수집 ({len(df)}개 행정동)...")
    print("  예상 소요: 약 7~10분")
    results = []
    for i, row in df.iterrows():
        lon, lat = float(row["centroid_lon"]), float(row["centroid_lat"])
        items = _query_radius(lon, lat)
        conv = sum(1 for x in items if x.get("indsSclsNm", "") in CONV_NAMES)
        cafe = sum(1 for x in items
                   if x.get("indsSclsNm", "") in CAFE_NAMES
                   or "커피" in x.get("indsSclsNm", "")
                   or "카페" in x.get("indsSclsNm", ""))
        results.append({
            "adm_cd": str(row["adm_cd"]),
            "convenience_cnt": conv,
            "cafe_cnt": cafe,
        })
        if (len(results)) % 200 == 0:
            print(f"  {len(results)}/{len(df)}")
        time.sleep(0.12)

    print(f"  완료: {len(results)}건")
    return pd.DataFrame(results)


# ── 월세 평균가 (국토부 실거래가) ──────────────────────────────────
MOLIT_URLS = {
    "아파트":    "https://apis.data.go.kr/1613000/RTMSDataSvcAptRent/getRTMSDataSvcAptRent",
    "연립다세대": "https://apis.data.go.kr/1613000/RTMSDataSvcRHRent/getRTMSDataSvcRHRent",
    "오피스텔":  "https://apis.data.go.kr/1613000/RTMSDataSvcOffiRent/getRTMSDataSvcOffiRent",
}
DEAL_MONTHS = ["202312"]   # 1개월 (전국 커버리지 우선)


def _parse_rent_json(text: str) -> list:
    """국토부 실거래가 JSON → 월 환산 임대료 리스트(만원)
    전월세 전환율 연 5% 적용: 환산액 = 보증금 × 0.05 / 12 + 월세금액
    """
    rents = []
    try:
        data = __import__("json").loads(text)
        items = data["response"]["body"]["items"]["item"]
        if isinstance(items, dict):
            items = [items]
        for item in items:
            try:
                # 보증금 (전세금 또는 월세 보증금)
                deposit = 0.0
                for key in ("deposit", "보증금액", "보증금"):
                    v = item.get(key)
                    if v is not None:
                        deposit = float(str(v).replace(",", "").strip())
                        break
                # 월세금액
                monthly = 0.0
                for key in ("monthlyRent", "월세금액", "월세"):
                    v = item.get(key)
                    if v is not None:
                        monthly = float(str(v).replace(",", "").strip())
                        break
                # 전월세 전환: 보증금 × 5% / 12 + 월세
                equiv = deposit * 0.05 / 12 + monthly
                if equiv > 0:
                    rents.append(round(equiv, 1))
            except (ValueError, TypeError):
                pass
    except Exception:
        pass
    return rents


def _get_total_count(text: str) -> int:
    try:
        data = __import__("json").loads(text)
        return int(data["response"]["body"]["totalCount"])
    except Exception:
        return 0


# 행정동 시도코드 → 법정동 시도코드 변환
ADM_TO_LAWD = {
    "11": "11", "21": "21", "22": "22", "23": "23",
    "24": "24", "25": "25", "26": "26", "29": "29",
    "31": "31", "32": "51",  # 강원특별자치도
    "33": "43", "34": "44", "35": "45", "36": "46",
    "37": "47", "38": "48", "39": "50",
}

def _adm_to_lawd(adm_sgg: str) -> str:
    """행정동 5자리 시군구코드 → 법정동 5자리 시군구코드"""
    sido = adm_sgg[:2]
    rest = adm_sgg[2:]
    return ADM_TO_LAWD.get(sido, sido) + rest


def fetch_avg_monthly_rent(sigungu_codes: list) -> pd.DataFrame:
    print(f"\n[월세 평균가] 국토부 실거래가 수집 ({len(sigungu_codes)}개 시군구)...")
    results = []
    for sgg in sigungu_codes:
        lawd_cd = _adm_to_lawd(str(sgg)[:5])
        rents = []
        for tname, url in MOLIT_URLS.items():
            for ym in DEAL_MONTHS:
                try:
                    page = 1
                    while True:
                        r = requests.get(url, params={
                            "serviceKey": DATA_GO_KR_KEY,
                            "LAWD_CD": lawd_cd, "DEAL_YMD": ym,
                            "numOfRows": 1000, "pageNo": page,
                            "_type": "json",
                        }, timeout=30)
                        batch = _parse_rent_json(r.text)
                        rents.extend(batch)
                        total = _get_total_count(r.text)
                        if len(rents) >= total or len(batch) < 1000 or page >= 5:
                            break
                        page += 1
                        time.sleep(0.05)
                    time.sleep(0.08)
                except Exception:
                    pass

        avg = round(sum(rents) / len(rents), 1) if rents else None
        results.append({"sigungu_cd": str(sgg),
                        "avg_monthly_rent": avg})

    df = pd.DataFrame(results)
    valid = df["avg_monthly_rent"].notna().sum()
    print(f"  완료: {valid}/{len(sigungu_codes)}개 시군구 데이터 있음")
    return df


# ── 메인 ──────────────────────────────────────────────────────────
def main():
    csv_path = ROOT / "data" / "raw" / "features_raw.csv"
    df = pd.read_csv(csv_path)
    print(f"기존 데이터: {len(df)}행, 컬럼: {list(df.columns)}")
    df["adm_cd"] = df["adm_cd"].astype(str).str.strip()

    # ① 오피스텔 비율
    if "officetel_ratio" not in df.columns:
        off_df = fetch_officetel_ratio()
        if len(off_df) > 0:
            sgg_key = "sigungu_cd" if "sigungu_cd" in df.columns else None
            if sgg_key:
                df["sigungu_cd"] = df["sigungu_cd"].astype(str).str.strip().str[:5]
            else:
                df["_sgg5"] = df["adm_cd"].str[:5]
                sgg_key = "_sgg5"
            df = df.merge(off_df, left_on=sgg_key,
                          right_on="sigungu_cd", how="left",
                          suffixes=("", "_off"))
            df.drop(columns=["_sgg5", "sigungu_cd_off"], errors="ignore", inplace=True)
            nat = df["officetel_ratio"].mean()
            df["officetel_ratio"] = df["officetel_ratio"].fillna(nat).round(4)
            print(f"  officetel_ratio 매칭: {df['officetel_ratio'].notna().sum()}/{len(df)}")
            df.to_csv(csv_path, index=False, encoding="utf-8-sig")
            print("  → 즉시 저장 완료")
    else:
        print("officetel_ratio 이미 존재, 스킵")

    # ② 월세 평균가
    if "avg_monthly_rent" not in df.columns:
        sgg_col = "sigungu_cd" if "sigungu_cd" in df.columns else None
        if sgg_col:
            sgg_codes = df[sgg_col].astype(str).str[:5].unique().tolist()
        else:
            sgg_codes = df["adm_cd"].str[:5].unique().tolist()
        rent_df = fetch_avg_monthly_rent(sgg_codes)
        sgg_merge = sgg_col if sgg_col else "_sgg5"
        if sgg_merge == "_sgg5":
            df["_sgg5"] = df["adm_cd"].str[:5]
        df[sgg_merge] = df[sgg_merge].astype(str).str[:5]
        rent_df["sigungu_cd"] = rent_df["sigungu_cd"].astype(str).str[:5]
        df = df.merge(rent_df, left_on=sgg_merge,
                      right_on="sigungu_cd", how="left",
                      suffixes=("","_rent"))
        df.drop(columns=["_sgg5","sigungu_cd_rent"], errors="ignore", inplace=True)
        nat = df["avg_monthly_rent"].mean()
        df["avg_monthly_rent"] = df["avg_monthly_rent"].fillna(
            nat if pd.notna(nat) else 50.0).round(1)
        print(f"  avg_monthly_rent mean={df['avg_monthly_rent'].mean():.1f}만원")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print("  → 즉시 저장 완료")
    else:
        print("avg_monthly_rent 이미 존재, 스킵")

    print(f"\n완료: {csv_path}")
    print(f"최종 컬럼: {list(df.columns)}")


if __name__ == "__main__":
    main()
