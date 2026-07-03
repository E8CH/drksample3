"""
추가 피처 수집 실행 스크립트
  1) VWorld POI → subway_dist_km, univ_dist_km
  2) KOSIS      → monthly_rent_ratio, avg_area_m2, net_migration_rate
이후 run_train.py 실행 필요.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from src.collect_poi       import enrich_poi_distances
from src.collect_kosis_extra import main as enrich_kosis_extra

CSV_PATH = pathlib.Path(__file__).parent / "data" / "raw" / "features_raw.csv"

if __name__ == "__main__":
    print("=" * 50)
    print("STEP 1: VWorld POI (지하철역/대학교 거리)")
    print("=" * 50)
    enrich_poi_distances(CSV_PATH)

    print("\n" + "=" * 50)
    print("STEP 2: KOSIS 추가 피처 (월세/면적/이동)")
    print("=" * 50)
    enrich_kosis_extra()

    print("\n완료! 이제 run_train.py를 실행하세요.")
