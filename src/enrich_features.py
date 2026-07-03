"""
features_raw.csv에 새 피처 추가:
  - avg_age        : SGIS 인구 API (평균 연령)
  - single_hh_ratio: KOSIS 인구주택총조사 2020 1인가구 비율 (DT_1JC1502)
"""
import time
import pathlib
import requests
import pandas as pd
from dotenv import load_dotenv
import os

requests.packages.urllib3.disable_warnings()

ROOT = pathlib.Path(__file__).parent.parent
load_dotenv(ROOT / ".env")

SGIS_ID  = os.getenv("SGIS_SERVICE_ID", "").strip()
SGIS_SEC = os.getenv("SGIS_SECRET_KEY", "").strip()
KOSIS_KEY = os.getenv("KOSIS_KEY", "").strip()


# ── SGIS 토큰 ──────────────────────────────────────────────────────
def _sgis_token() -> str:
    r = requests.get(
        "https://sgisapi.kostat.go.kr/OpenAPI3/auth/authentication.json",
        params={"consumer_key": SGIS_ID, "consumer_secret": SGIS_SEC}, timeout=10)
    return r.json()["result"]["accessToken"]


# ── SGIS avg_age 수집 ──────────────────────────────────────────────
def fetch_avg_age(sigungu_codes: list, year: str = "2020") -> pd.DataFrame:
    """시군구 코드 목록 → 행정동별 avg_age 매핑 DataFrame"""
    token = _sgis_token()
    rows = []
    for i, sgg in enumerate(sigungu_codes):
        try:
            r = requests.get(
                "https://sgisapi.kostat.go.kr/OpenAPI3/stats/population.json",
                params={"accessToken": token, "year": year,
                        "adm_cd": sgg, "low_search": "1"}, timeout=15)
            for item in r.json().get("result", []):
                cd = str(item.get("adm_cd", ""))
                if len(cd) == 8:
                    rows.append({
                        "adm_cd7": cd[:7],
                        "avg_age": float(item.get("avg_age", 0) or 0),
                        "oldage_suprt_per": float(item.get("oldage_suprt_per", 0) or 0),
                    })
        except Exception as e:
            print(f"  [경고] SGIS {sgg}: {e}")
        if (i + 1) % 50 == 0:
            print(f"  avg_age 수집: {i+1}/{len(sigungu_codes)}")
        time.sleep(0.1)
    return pd.DataFrame(rows)


# ── KOSIS 1인가구 비율 수집 ────────────────────────────────────────
def fetch_single_hh_ratio() -> pd.DataFrame:
    """KOSIS DT_1JC1502: 전국 읍면동별 1인가구 비율"""
    print("KOSIS 1인가구 데이터 다운로드 중...")
    r = requests.get(
        "https://kosis.kr/openapi/Param/statisticsParameterData.do",
        params={
            "method": "getList", "apiKey": KOSIS_KEY,
            "format": "json", "jsonVD": "Y",
            "orgId": "101", "tblId": "DT_1JC1502",
            "itmId": "T0 T1", "objL1": "ALL",
            "prdSe": "Y", "startPrdDe": "2020", "endPrdDe": "2020",
        }, timeout=60, verify=False)
    data = r.json()
    if not isinstance(data, list):
        raise RuntimeError(f"KOSIS API 오류: {data}")

    # 8자리 코드(읍면동 레벨)만
    rows = [x for x in data if len(x.get("C1", "")) == 8]
    df = pd.DataFrame(rows)
    df = df.pivot_table(index="C1", columns="ITM_ID", values="DT", aggfunc="first").reset_index()
    df.columns = ["adm_cd", "total_hh", "single_hh"]
    df["adm_cd"] = df["adm_cd"].astype(str)
    df["total_hh"] = pd.to_numeric(df["total_hh"], errors="coerce")
    df["single_hh"] = pd.to_numeric(df["single_hh"], errors="coerce")
    df["single_hh_ratio"] = (df["single_hh"] / df["total_hh"].replace(0, 1)).round(4)
    print(f"  읍면동 {len(df)}개 수집 완료")
    return df[["adm_cd", "single_hh_ratio"]]


# ── 메인 ──────────────────────────────────────────────────────────
def main():
    csv_path = ROOT / "data" / "raw" / "features_raw.csv"
    df = pd.read_csv(csv_path)
    print(f"기존 데이터: {len(df)}행, 컬럼: {list(df.columns)}")

    # ① KOSIS 1인가구 비율 조인
    kosis_df = fetch_single_hh_ratio()
    df["adm_cd"] = df["adm_cd"].astype(str).str.strip()
    df = df.merge(kosis_df, on="adm_cd", how="left")

    # 미매칭은 sigungu 평균으로 채우기
    df["sigungu_cd_5"] = df["adm_cd"].str[:5]
    sgg_avg = df.groupby("sigungu_cd_5")["single_hh_ratio"].mean()
    missing_mask = df["single_hh_ratio"].isna()
    df.loc[missing_mask, "single_hh_ratio"] = df.loc[missing_mask, "sigungu_cd_5"].map(sgg_avg)
    # 그래도 남으면 전국 평균
    nat_avg = df["single_hh_ratio"].mean()
    df["single_hh_ratio"] = df["single_hh_ratio"].fillna(nat_avg).round(4)
    df.drop(columns=["sigungu_cd_5"], inplace=True)

    matched = (~missing_mask).sum()
    print(f"  KOSIS 매칭: {matched}/{len(df)} ({matched/len(df)*100:.1f}%)")

    # ② SGIS avg_age 수집
    if "avg_age" not in df.columns:
        print("\nSGIS avg_age 수집 중...")
        unique_sgg = df["sigungu_cd"].dropna().unique().tolist()
        age_df = fetch_avg_age([str(int(float(s))) for s in unique_sgg])
        # adm_cd7 단위로 평균 (일부 행정동은 8자리 세분화로 중복 발생)
        age_df = age_df.groupby("adm_cd7", as_index=False).mean()
        age_df["adm_cd7"] = age_df["adm_cd7"].astype(str).str.strip()
        df["adm_cd7"] = df["adm_cd7"].astype(str).str.strip()
        df = df.merge(age_df, on="adm_cd7", how="left")
        avg_age_nat = df["avg_age"].mean()
        df["avg_age"] = df["avg_age"].fillna(avg_age_nat).round(1)
        df["oldage_suprt_per"] = df["oldage_suprt_per"].fillna(df["oldage_suprt_per"].mean()).round(1)
        print(f"  avg_age 매칭: {df['avg_age'].notna().sum()}/{len(df)}")
    else:
        print("avg_age 이미 존재, 스킵")

    # 저장
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n저장 완료: {csv_path}")
    print(f"최종 컬럼: {list(df.columns)}")
    print(df[["adm_nm", "avg_age", "single_hh_ratio", "laundry_cnt"]].head(5).to_string())


if __name__ == "__main__":
    main()
