# ML 학습 실행 스크립트
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error
from src.train import (
    FEATURE_COLS, TARGET_COL, CAPITAL_ONLY, CAPITAL_SIDO, filter_capital,
    engineer_features,
    train_xgboost, train_lgbm, train_rf, train_et, train_hurdle,
    save_models, save_metrics, save_feature_means, ensemble_predict
)

df = pd.read_csv("data/raw/features_raw.csv")

# 수도권 한정 학습 (서울+경기+인천)
if CAPITAL_ONLY:
    n0 = len(df)
    df = filter_capital(df)
    print(f"[수도권 한정] {n0} → {len(df)}행 ({', '.join(sorted(CAPITAL_SIDO))})")

# CSV에 존재하는 피처만 사용 (새 피처가 아직 수집 안 됐을 수 있음)
available_cols = [c for c in FEATURE_COLS if c in df.columns]
missing_cols   = [c for c in FEATURE_COLS if c not in df.columns]
if missing_cols:
    print(f"[경고] 미수집 피처 ({len(missing_cols)}개): {missing_cols}")
    print("  → run_enrich_extra.py 실행 후 재학습하면 포함됩니다.")
FEATURE_COLS = available_cols

df_clean = df.dropna(subset=FEATURE_COLS + [TARGET_COL]).copy()
df_clean = df_clean[df_clean["tot_ppltn"] > 0].reset_index(drop=True)
print(f"학습 데이터: {len(df_clean)}행  타겟 mean={df_clean[TARGET_COL].mean():.2f}")
print(f"사용 피처 ({len(FEATURE_COLS)}개): {FEATURE_COLS}")

# 교호작용 피처 추가
df_eng  = engineer_features(df_clean[FEATURE_COLS])
ALL_COLS = list(df_eng.columns)
X = df_eng
y = df_clean[TARGET_COL]
print(f"피처: {ALL_COLS}")

print("\n=== XGBoost ===")
xgb_models, xgb_oof, xgb_r2, xgb_mae, xgb_folds = train_xgboost(X, y)

print("\n=== LightGBM ===")
lgbm_models, lgbm_oof, lgbm_r2, lgbm_mae, lgbm_folds = train_lgbm(X, y)

print("\n=== RandomForest ===")
rf_models, rf_oof, rf_r2, rf_mae, rf_folds = train_rf(X, y)

print("\n=== ExtraTrees ===")
et_models, et_oof, et_r2, et_mae, et_folds = train_et(X, y)

print("\n=== Hurdle (LGBM) ===")
hurdle_models, hurdle_oof, hurdle_r2, hurdle_mae, hurdle_folds = train_hurdle(X, y)

all_models = {"xgb": xgb_models, "lgbm": lgbm_models, "rf": rf_models, "et": et_models, "hurdle": hurdle_models}

# ── 앙상블 성능은 OOF 예측 평균으로 측정 (in-sample 누수 방지) ────────────
# 주의: ensemble_predict(all_models, X)는 5-fold 모델 전부로 학습셋 전체를 예측하므로
# 각 행이 4/5 fold 모델의 '학습 데이터'에 포함된 in-sample 예측이 된다 → R²가 부풀려짐
# (이전 0.96대 수치의 원인). 일반화 성능은 각 모델의 OOF(검증 fold) 예측을 평균해야 정직하다.
oof_ensemble = np.maximum(
    np.vstack([xgb_oof, lgbm_oof, rf_oof, et_oof, hurdle_oof]).mean(axis=0), 0
).round().astype(int)
ens_r2     = float(r2_score(y, oof_ensemble))
ens_mae    = float(mean_absolute_error(y, oof_ensemble))
print(f"\n앙상블 OOF R²={ens_r2:.4f}  MAE={ens_mae:.3f}  (누수 없는 일반화 성능)")

# 참고: in-sample 적합도 — OOF와의 갭은 과적합 진단용 (지표/UI에는 미사용)
insample_pred = ensemble_predict(all_models, X)
insample_r2   = float(r2_score(y, insample_pred))
print(f"(참고) 앙상블 in-sample R²={insample_r2:.4f}  ← OOF와의 갭 = 과적합 정도")

# 피처 중요도 (XGBoost fold 평균, engineered 포함)
fi_mean = np.mean([m.feature_importances_ for m in xgb_models], axis=0).tolist()

# OOF scatter data (정직한 잔차 — '예측=실제' 완벽일치 demo 방지)
scatter = [{"actual": int(a), "predicted": int(p)}
           for a, p in zip(y.values.tolist(), oof_ensemble.tolist())]

# 타겟 분포
target_dist = df_clean[TARGET_COL].value_counts().sort_index()

# 행정동별 데이터 (지도용) + 누수 없는 OOF 예측 (정직한 잔차/기회점수용)
dong_cols = (["adm_cd7"] if "adm_cd7" in df_clean.columns else []) + \
            ["adm_nm", "centroid_lon", "centroid_lat", "laundry_cnt"] + FEATURE_COLS
dong_data = df_clean[dong_cols].copy()
dong_data["oof_pred"] = oof_ensemble        # 검증 fold 예측 = 모델이 '안 본' 상태의 추정
dong_data["residual"] = oof_ensemble - df_clean[TARGET_COL].values  # +면 공급부족(기회)

metrics = {
    "models": {
        "XGBoost":      {"r2": round(xgb_r2,4),    "mae": round(xgb_mae,3),    "folds": xgb_folds},
        "LightGBM":     {"r2": round(lgbm_r2,4),   "mae": round(lgbm_mae,3),   "folds": lgbm_folds},
        "RandomForest": {"r2": round(rf_r2,4),      "mae": round(rf_mae,3),     "folds": rf_folds},
        "ExtraTrees":   {"r2": round(et_r2,4),      "mae": round(et_mae,3),     "folds": et_folds},
        "Hurdle":       {"r2": round(hurdle_r2,4),  "mae": round(hurdle_mae,3), "folds": hurdle_folds},
        "Ensemble":     {"r2": round(ens_r2,4),     "mae": round(ens_mae,3),
                         "insample_r2": round(insample_r2,4), "kind": "OOF"},
    },
    "feature_importance": {
        "features": ALL_COLS,
        "values":   [round(v, 6) for v in fi_mean],
    },
    "scatter": scatter[:500],
    "target_dist": {str(k): int(v) for k, v in target_dist.items()},
    "dong_data": dong_data.rename(columns={"centroid_lon":"lon","centroid_lat":"lat"})
                          .dropna(subset=["lon","lat"])
                          .to_dict(orient="records"),
    "feature_stats": {
        col: {
            "mean":  round(float(df_clean[col].mean()), 2),
            "std":   round(float(df_clean[col].std()),  2),
            "min":   round(float(df_clean[col].min()),  2),
            "max":   round(float(df_clean[col].max()),  2),
            "p25":   round(float(df_clean[col].quantile(0.25)), 2),
            "p50":   round(float(df_clean[col].quantile(0.50)), 2),
            "p75":   round(float(df_clean[col].quantile(0.75)), 2),
            "hist":  [int(v) for v in pd.cut(df_clean[col], bins=20).value_counts(sort=False).values],
        }
        for col in FEATURE_COLS
    },
    "n_samples": len(df_clean),
}

save_models(all_models)
save_metrics(metrics)
save_feature_means(df_clean, FEATURE_COLS)
print("저장 완료: models/ 디렉토리")
