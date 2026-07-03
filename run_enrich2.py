"""
2차 추가 피처 수집 실행 스크립트
  - 오피스텔 비율 (KOSIS, 빠름)
  - 편의점/카페 수 (소상공인진흥공단, ~10분)
  - 월세 평균가   (국토부 실거래가, ~5분)
완료 후 run_train.py 실행하면 새 피처로 재학습
"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from src.collect_enrich2 import main
main()
