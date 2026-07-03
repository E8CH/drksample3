"""
추가 피처 수집 3차 (SGIS population API 재활용):
  - juv_suprt_per : 유소년 부양비 (청년인구 대리지표)
  - corp_cnt      : 사업체 수 (상권 밀도)
그리고 avg_monthly_rent 제거
"""
import time, pathlib, requests, pandas as pd
from dotenv import load_dotenv
import os

ROOT = pathlib.Path(__file__).parent.parent
load_dotenv(ROOT / ".env")
SGIS_ID  = os.getenv("SGIS_SERVICE_ID", "").strip()
SGIS_SEC = os.getenv("SGIS_SECRET_KEY", "").strip()


def get_sgis_token() -> str:
    r = requests.get(
        "https://sgisapi.kostat.go.kr/OpenAPI3/auth/authentication.json",
        params={"consumer_key": SGIS_ID, "consumer_secret": SGIS_SEC},
        timeout=10,
    )
    return r.json()["result"]["accessToken"]


def fetch_sgis_extra(sigungu_codes: list) -> pd.DataFrame:
    print(f"\n[SGIS 추가 피처] juv_suprt_per, corp_cnt 수집 ({len(sigungu_codes)}개 시군구)...")
    token = get_sgis_token()
    rows = []
    for i, sgg in enumerate(sigungu_codes):
        try:
            r = requests.get(
                "https://sgisapi.kostat.go.kr/OpenAPI3/stats/population.json",
                params={"accessToken": token, "year": "2020",
                        "adm_cd": sgg, "low_search": "1"},
                timeout=15,
            )
            for item in r.json().get("result", []):
                adm_cd = str(item.get("adm_cd", ""))
                if len(adm_cd) != 8:
                    continue
                juv = item.get("juv_suprt_per")
                corp = item.get("corp_cnt")
                rows.append({
                    "adm_cd": adm_cd,
                    "juv_suprt_per": float(juv) if juv not in (None, "N/A", "") else None,
                    "corp_cnt":      float(corp) if corp not in (None, "N/A", "") else None,
                })
        except Exception as e:
            print(f"  [경고] {sgg}: {e}")
        if (i + 1) % 30 == 0:
            print(f"  {i+1}/{len(sigungu_codes)} 완료")
        time.sleep(0.1)

    df = pd.DataFrame(rows)
    print(f"  완료: {len(df)}행, juv_suprt_per 유효={df['juv_suprt_per'].notna().sum()}, "
          f"corp_cnt 유효={df['corp_cnt'].notna().sum()}")
    return df


def main():
    csv_path = ROOT / "data" / "raw" / "features_raw.csv"
    df = pd.read_csv(csv_path)
    print(f"기존 데이터: {len(df)}행, 컬럼: {list(df.columns)}")
    df["adm_cd"] = df["adm_cd"].astype(str).str.strip()

    # ① avg_monthly_rent 제거
    if "avg_monthly_rent" in df.columns:
        df.drop(columns=["avg_monthly_rent"], inplace=True)
        print("avg_monthly_rent 제거 완료")

    # ② juv_suprt_per, corp_cnt 수집
    need = [c for c in ["juv_suprt_per", "corp_cnt"] if c not in df.columns]
    if need:
        sgg_codes = df["sigungu_cd"].astype(str).str[:5].unique().tolist()
        extra_df = fetch_sgis_extra(sgg_codes)

        extra_df["adm_cd"] = extra_df["adm_cd"].astype(str).str.strip()
        df = df.merge(extra_df, on="adm_cd", how="left")

        nat_juv  = df["juv_suprt_per"].mean()
        nat_corp = df["corp_cnt"].median()
        df["juv_suprt_per"] = df["juv_suprt_per"].fillna(nat_juv).round(1)
        df["corp_cnt"]      = df["corp_cnt"].fillna(nat_corp).round(0)

        print(f"  juv_suprt_per mean={df['juv_suprt_per'].mean():.1f}")
        print(f"  corp_cnt median={df['corp_cnt'].median():.0f}")
    else:
        print("juv_suprt_per, corp_cnt 이미 존재, 스킵")

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n완료: {csv_path}")
    print(f"최종 컬럼: {list(df.columns)}")


if __name__ == "__main__":
    main()
