"""
KOSIS 추가 피처 수집 (확정 테이블):
  - avg_area_m2        : 1인당 주거면적(㎡), DT_1JC1521 T40, 시군구(5자리) 레벨
  - net_migration_rate : 순이동률(%), DT_1B26006_A01 T30, 시도(2자리) 레벨 → 동 할당
"""
import pathlib, requests, pandas as pd
from dotenv import load_dotenv
import os

requests.packages.urllib3.disable_warnings()

ROOT = pathlib.Path(__file__).parent.parent
load_dotenv(ROOT / ".env")
KOSIS_KEY = os.getenv("KOSIS_KEY", "").strip()

BASE = "https://kosis.kr/openapi/Param/statisticsParameterData.do"
COMMON = dict(method="getList", apiKey=KOSIS_KEY, format="json",
              jsonVD="Y", orgId="101", prdSe="Y",
              startPrdDe="2020", endPrdDe="2020")


def fetch_avg_area() -> pd.DataFrame:
    """
    DT_1JC1521: 면적(전용면적 기준)별 가구, T40=1인당 주거면적(㎡), 시군구 레벨
    C2='00' → 전체 주택 유형 합계
    """
    print("[주거면적] DT_1JC1521 T40(1인당 주거면적) 수집...")
    r = requests.get(BASE, params={**COMMON, "tblId": "DT_1JC1521",
                     "itmId": "T40", "objL1": "ALL", "objL2": "ALL"},
                     timeout=60, verify=False)
    data = r.json()
    if not isinstance(data, list) or not data:
        print(f"  오류: {data}")
        return pd.DataFrame(columns=["sigungu_cd", "avg_area_m2"])

    from collections import Counter
    lens = Counter(len(x.get("C1", "")) for x in data)
    print(f"  총 {len(data)}건, C1 길이분포: {dict(lens)}")

    # 5자리(시군구) + C2='00'(전체)
    rows = [x for x in data if len(x.get("C1", "")) == 5 and x.get("C2", "") == "00"]
    if not rows:
        # C2='00'이 없으면 C2값 중 '합계' 찾기
        c2_totals = [x for x in data if len(x.get("C1", "")) == 5]
        c2_counts = Counter(x.get("C2", "") for x in c2_totals)
        # 가장 많이 등장하는 C2가 합계일 가능성 높음
        total_c2 = c2_counts.most_common(1)[0][0] if c2_counts else "00"
        rows = [x for x in c2_totals if x.get("C2", "") == total_c2]
        print(f"  C2='00' 없음 → C2='{total_c2}' 사용 ({len(rows)}건)")

    df = pd.DataFrame(rows)
    df["avg_area_m2"] = pd.to_numeric(df["DT"], errors="coerce")
    df["sigungu_cd"] = df["C1"].astype(str)
    result = df[["sigungu_cd", "avg_area_m2"]].dropna()
    print(f"  완료: {len(result)}건, mean={result['avg_area_m2'].mean():.1f}㎡/인")
    return result


def fetch_net_migration_rate() -> pd.DataFrame:
    """
    DT_1B26006_A01: 인구이동률(진·입·순), T30=순이동률(%), 시도(2자리) 레벨 2022년
    """
    print("[순이동률] DT_1B26006_A01 T30(순이동률%) 수집...")
    r = requests.get(BASE, params={
        "method": "getList", "apiKey": KOSIS_KEY, "format": "json",
        "jsonVD": "Y", "orgId": "101", "prdSe": "Y",
        "startPrdDe": "2022", "endPrdDe": "2022",
        "tblId": "DT_1B26006_A01", "itmId": "T30", "objL1": "ALL",
    }, timeout=30, verify=False)
    data = r.json()
    if not isinstance(data, list) or not data:
        print(f"  오류: {data}")
        return pd.DataFrame(columns=["sido_cd", "net_migration_rate"])

    # 2자리 시도 코드, 전국(00) 제외
    rows = [x for x in data if len(x.get("C1", "")) == 2 and x.get("C1", "") != "00"]
    df = pd.DataFrame(rows)
    df["net_migration_rate"] = pd.to_numeric(df["DT"], errors="coerce") / 100  # % → 소수
    df["sido_cd"] = df["C1"].astype(str)
    result = df[["sido_cd", "net_migration_rate"]].dropna()
    print(f"  완료: {len(result)}건 (시도별)")
    return result


def main():
    csv_path = ROOT / "data" / "raw" / "features_raw.csv"
    df = pd.read_csv(csv_path)
    print(f"기존 데이터: {len(df)}행, 컬럼: {list(df.columns)}")
    df["adm_cd"] = df["adm_cd"].astype(str).str.strip()

    # ① 1인당 주거면적 (시군구 → 동 매핑)
    if "avg_area_m2" not in df.columns:
        area_df = fetch_avg_area()
        if len(area_df) > 0:
            # sigungu_cd 컬럼이 있으면 직접 사용, 없으면 adm_cd[:5]
            if "sigungu_cd" in df.columns:
                df["sigungu_cd"] = df["sigungu_cd"].astype(str).str.strip().str[:5]
                merge_key = "sigungu_cd"
            else:
                df["_sgg5"] = df["adm_cd"].str[:5]
                merge_key = "_sgg5"

            df = df.merge(area_df, left_on=merge_key, right_on="sigungu_cd", how="left")
            df.drop(columns=["_sgg5"], errors="ignore", inplace=True)
            nat_avg = df["avg_area_m2"].mean()
            df["avg_area_m2"] = df["avg_area_m2"].fillna(nat_avg).round(1)
            matched = df["avg_area_m2"].notna().sum()
            print(f"  avg_area_m2 매칭: {matched}/{len(df)}, mean={nat_avg:.1f}㎡")
    else:
        print("avg_area_m2 이미 존재, 스킵")

    # ② 순이동률 (시도 → 동 매핑)
    if "net_migration_rate" not in df.columns:
        mig_df = fetch_net_migration_rate()
        if len(mig_df) > 0:
            df["_sido2"] = df["adm_cd"].str[:2]
            df = df.merge(mig_df, left_on="_sido2", right_on="sido_cd", how="left")
            df.drop(columns=["_sido2", "sido_cd"], errors="ignore", inplace=True)
            nat_avg = df["net_migration_rate"].mean()
            df["net_migration_rate"] = df["net_migration_rate"].fillna(
                nat_avg if pd.notna(nat_avg) else 0.0).round(4)
            matched = df["net_migration_rate"].notna().sum()
            print(f"  net_migration_rate 매칭: {matched}/{len(df)}")
    else:
        print("net_migration_rate 이미 존재, 스킵")

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n저장 완료: {csv_path}")
    print(f"최종 컬럼: {list(df.columns)}")


if __name__ == "__main__":
    main()
