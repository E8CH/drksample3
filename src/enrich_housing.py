"""
features_raw.csv에 주거 유형 피처 추가:
  - non_apt_ratio : 비아파트 가구 비율 (단독+연립+다세대 등)
                   높을수록 전용 세탁 공간 없는 가구 多 → 빨래방 수요 ↑
  출처: KOSIS 인구주택총조사 2020 - 주택의 종류별 가구 (DT_1JC1503 계열)
"""
import pathlib, json, sys
import requests
import pandas as pd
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


def _kosis_fetch(tbl_id: str, itm_ids: str, label: str) -> list:
    r = requests.get(BASE, params={**COMMON,
        "tblId": tbl_id, "itmId": itm_ids, "objL1": "ALL"
    }, timeout=60, verify=False)
    data = r.json()
    if not isinstance(data, list):
        print(f"  [{label}] 오류: {data}")
        return []
    print(f"  [{label}] 레코드 {len(data)}개 수신")
    return data


def explore_table(tbl_id: str):
    """테이블의 첫 5개 레코드 + 컬럼 확인용"""
    r = requests.get(BASE, params={**COMMON,
        "tblId": tbl_id, "itmId": "ALL", "objL1": "11"  # 서울만
    }, timeout=30, verify=False)
    data = r.json()
    if isinstance(data, list) and data:
        print(f"\n=== {tbl_id} ===")
        df = pd.DataFrame(data[:5])
        print(df.to_string())
        return True
    else:
        print(f"  {tbl_id}: {data}")
        return False


def find_housing_table():
    """KOSIS 인구총조사 주택 관련 테이블 탐색"""
    candidates = [
        "DT_1JC1503", "DT_1JC1504", "DT_1JC1505",
        "DT_1JC1506", "DT_1JC1507", "DT_1JC1508",
        "DT_1JC1509", "DT_1JC1510",
        "DT_1JC1516", "DT_1JC1517", "DT_1JC1518",
        "DT_1JC1519", "DT_1JC1520",
    ]
    for tbl in candidates:
        ok = explore_table(tbl)
        if ok:
            input(f"  → {tbl} 사용? [Enter 계속 / Ctrl+C 중단]")


def fetch_housing_type() -> pd.DataFrame:
    """
    2020 인구주택총조사 주택종류별 가구 수
    항목: T1=계, T2=단독, T3=아파트, T4=연립, T5=다세대, T6=비거주용, T7=주택이외
    반환: adm_cd(8자리), non_apt_ratio
    """
    # 먼저 DT_1JC1503 시도
    for tbl_id in ("DT_1JC1503", "DT_1JC1516", "DT_1JC1504"):
        data = _kosis_fetch(tbl_id, "ALL", tbl_id)
        if not data:
            continue
        df = pd.DataFrame(data)
        print(f"  컬럼: {list(df.columns)}")
        print(df.head(3).to_string())

        # 8자리 읍면동 코드만
        rows_8 = [x for x in data if len(x.get("C1", "")) == 8]
        if not rows_8:
            print(f"  {tbl_id}: 8자리 코드 없음, 다음 시도...")
            continue

        print(f"  {tbl_id}: 8자리 코드 {len(rows_8)}개 - 이 테이블 사용")

        df2 = pd.DataFrame(rows_8)
        print(f"  ITM_ID 목록: {df2['ITM_ID'].unique().tolist()[:10]}")

        # pivot
        piv = df2.pivot_table(index="C1", columns="ITM_ID",
                              values="DT", aggfunc="first").reset_index()
        piv.columns.name = None
        print(f"  pivot 컬럼: {list(piv.columns)}")
        return piv, tbl_id

    raise RuntimeError("주택종류 테이블을 찾을 수 없습니다. find_housing_table()로 탐색하세요.")


def compute_non_apt_ratio(piv: pd.DataFrame) -> pd.DataFrame:
    """
    pivot 결과에서 non_apt_ratio 계산.
    컬럼명은 테이블마다 다를 수 있으므로 휴리스틱 매핑 사용.
    """
    cols = list(piv.columns)
    print(f"  컬럼 목록: {cols}")

    # 숫자 컬럼들
    num_cols = [c for c in cols if c not in ("C1",)]

    for c in num_cols:
        piv[c] = pd.to_numeric(piv[c], errors="coerce")

    # 합계 컬럼 추정 (가장 큰 값 = 합계)
    totals = piv[num_cols].sum()
    total_col = totals.idxmax()
    print(f"  합계 컬럼 추정: {total_col} (합={totals[total_col]:,.0f})")

    # 아파트 컬럼 추정 (두 번째로 큰 값)
    remaining = totals.drop(total_col)
    apt_col = remaining.idxmax()
    print(f"  아파트 컬럼 추정: {apt_col} (합={remaining[apt_col]:,.0f})")

    # non_apt = 합계 - 아파트 (기타 모두 포함)
    total = piv[total_col].replace(0, 1)
    apt   = piv[apt_col].fillna(0)
    piv["non_apt_ratio"] = ((total - apt) / total).round(4)
    piv["adm_cd"] = piv["C1"].astype(str)
    return piv[["adm_cd", "non_apt_ratio"]]


def main():
    csv_path = ROOT / "data" / "raw" / "features_raw.csv"
    df = pd.read_csv(csv_path)
    print(f"현재 데이터: {len(df)}행, 컬럼: {list(df.columns)}")

    if "non_apt_ratio" in df.columns:
        print("non_apt_ratio 이미 존재. 덮어쓰려면 컬럼 삭제 후 재실행하세요.")
        return

    print("\nKOSIS 주택종류별 가구 데이터 수집 중...")
    piv, tbl_id = fetch_housing_type()
    ratio_df = compute_non_apt_ratio(piv)
    print(f"\n수집 완료: {len(ratio_df)}개 읍면동")
    print(ratio_df.describe())

    # JOIN
    df["adm_cd"] = df["adm_cd"].astype(str).str.strip()
    n_before = len(df)
    df = df.merge(ratio_df, on="adm_cd", how="left")
    assert len(df) == n_before, "행 수가 변함"

    missing = df["non_apt_ratio"].isna().sum()
    if missing:
        # 시군구 평균으로 보정
        df["_sgg"] = df["adm_cd"].str[:5]
        sgg_avg = df.groupby("_sgg")["non_apt_ratio"].mean()
        df.loc[df["non_apt_ratio"].isna(), "non_apt_ratio"] = \
            df.loc[df["non_apt_ratio"].isna(), "_sgg"].map(sgg_avg)
        df["non_apt_ratio"] = df["non_apt_ratio"].fillna(df["non_apt_ratio"].mean()).round(4)
        df.drop(columns=["_sgg"], inplace=True)
        print(f"  미매칭 {missing}개 → 시군구 평균으로 보정")

    matched = n_before - missing
    print(f"  매칭률: {matched}/{n_before} ({matched/n_before*100:.1f}%)")
    print(df[["adm_nm", "non_apt_ratio", "laundry_cnt"]].sort_values("non_apt_ratio", ascending=False).head(10).to_string())

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n저장 완료: {csv_path}")


if __name__ == "__main__":
    if "--explore" in sys.argv:
        find_housing_table()
    else:
        main()
