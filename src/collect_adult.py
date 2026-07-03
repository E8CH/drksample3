# -*- coding: utf-8 -*-
"""거주 성인 인구(adult_pop) 수집 → features_raw.csv.

성인 미술학원 수요는 '직장(corp_cnt)'보다 '집(거주지)' 기반이 크다.
SGIS searchpopulation age_type=23(15~64세 거주 생산연령인구)을 동별로 수집.
(age_type 22=0~14, 23=15~64, 24=65+ — 합이 총인구와 일치 검증됨)

세그먼트 수요지수의 '성인' 신호로만 사용 — 베이스 모델 피처 아님.
"""
import os, time, pathlib, requests
import pandas as pd
from dotenv import load_dotenv

ROOT = pathlib.Path(__file__).parent.parent
load_dotenv(ROOT / ".env")
SID = os.getenv("SGIS_SERVICE_ID", "").strip()
SEC = os.getenv("SGIS_SECRET_KEY", "").strip()
CSV = ROOT / "data" / "raw" / "features_raw.csv"


def token():
    return requests.get("https://sgisapi.kostat.go.kr/OpenAPI3/auth/authentication.json",
                        params={"consumer_key": SID, "consumer_secret": SEC},
                        timeout=10).json()["result"]["accessToken"]


def fetch(sgg_codes):
    tok = token()
    rows = []
    for i, sgg in enumerate(sgg_codes):
        try:
            r = requests.get("https://sgisapi.kostat.go.kr/OpenAPI3/stats/searchpopulation.json",
                params={"accessToken": tok, "year": "2020", "adm_cd": sgg,
                        "low_search": "1", "age_type": "23"}, timeout=15).json()
            for it in r.get("result", []):
                adm = str(it.get("adm_cd", ""))
                pop = it.get("population")
                if len(adm) == 8 and pop not in (None, "N/A", ""):
                    rows.append({"adm_cd": adm, "adult_pop": float(pop)})
        except Exception as e:
            print(f"  [경고] {sgg}: {e}")
        if (i + 1) % 30 == 0:
            print(f"  {i+1}/{len(sgg_codes)}")
        time.sleep(0.1)
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(CSV)
    df["adm_cd"] = df["adm_cd"].astype(str).str.strip()
    if "adult_pop" in df.columns:
        df.drop(columns=["adult_pop"], inplace=True)
    sgg = df["sigungu_cd"].astype(str).str[:5].unique().tolist()
    print(f"거주 성인 인구(15-64) 수집: {len(sgg)}개 시군구")
    extra = fetch(sgg)
    extra["adm_cd"] = extra["adm_cd"].astype(str).str.strip()
    df = df.merge(extra, on="adm_cd", how="left")
    df["adult_pop"] = df["adult_pop"].fillna(df["adult_pop"].median())
    df.to_csv(CSV, index=False, encoding="utf-8-sig")
    cap = df["adm_nm_full"].astype(str).str.split().str[0].isin(["서울특별시", "경기도", "인천광역시"])
    print(f"adult_pop: 수도권 mean={df.loc[cap,'adult_pop'].mean():.0f} "
          f"유효={df['adult_pop'].notna().sum()}/{len(df)} → {CSV}")


if __name__ == "__main__":
    main()
