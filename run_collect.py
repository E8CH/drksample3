# 데이터 수집 실행 스크립트
import sys, pathlib, os
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from dotenv import load_dotenv
from urllib.parse import unquote

load_dotenv()
SGIS_SERVICE_ID = os.getenv("SGIS_SERVICE_ID", "").strip()
SGIS_SECRET_KEY = os.getenv("SGIS_SECRET_KEY", "").strip()
DATA_GO_KR_KEY  = unquote(os.getenv("DATA_GO_KR_KEY", "").strip())

from src.collect import (
    get_sgis_token, get_sigungu_codes, get_dong_centroids,
    get_dong_population, get_all_selflaundry, count_laundry_in_radius
)
import pandas as pd

print("=== Step 1. SGIS 토큰 발급 ===")
token = get_sgis_token(SGIS_SERVICE_ID, SGIS_SECRET_KEY)
print("완료:", token[:20], "...")

print("\n=== Step 2. 전국 시군구 코드 조회 ===")
sigungu_codes = get_sigungu_codes(token)   # 기본값 ALL_SIDO (전국)
print(f"시군구 수: {len(sigungu_codes)}")

print("\n=== Step 3. 전국 행정동 centroid 수집 ===")
centroids_df = get_dong_centroids(token, sigungu_codes)
print(f"행정동 수: {len(centroids_df)}")

print("\n=== Step 4. 전국 행정동 인구 피처 수집 ===")
pop_df = get_dong_population(token, sigungu_codes)
print(f"인구 데이터: {len(pop_df)}행")

print("\n=== Step 5. 전국 셀프빨래방 목록 수집 ===")
laundry_df = get_all_selflaundry(DATA_GO_KR_KEY)
print(f"전국 셀프빨래방: {len(laundry_df)}개")

print("\n=== Step 6. merge + 타겟 집계 ===")
merged = centroids_df.merge(pop_df, on="adm_cd7", how="inner")
print(f"merge 후: {len(merged)}행")
print("반경 1km 내 셀프빨래방 집계 중...")
merged["laundry_cnt"] = count_laundry_in_radius(merged, laundry_df)
print("완료!")
print(merged["laundry_cnt"].describe())

print("\n=== Step 7. CSV 저장 ===")
out = pathlib.Path("data/raw/features_raw.csv")
out.parent.mkdir(parents=True, exist_ok=True)
merged.to_csv(out, index=False, encoding="utf-8-sig")
print(f"저장: {out} ({len(merged)}행)")

print("\n=== 샘플 (셀프빨래방 1개 이상, 상위 10개) ===")
sample = merged[merged["laundry_cnt"] > 0].sort_values("laundry_cnt", ascending=False).head(10)
print(sample[["adm_nm", "tot_ppltn", "households", "ppltn_dnsty", "avg_fmember", "laundry_cnt"]].to_string())
