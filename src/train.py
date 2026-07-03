import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error
import pickle, pathlib, json

# ── 전체 피처 목록 (CSV에 있는 것만 실제 학습에 사용) ──────────────
FEATURE_COLS = [
    # 인구통계 (SGIS)
    "tot_ppltn",
    "households",
    "ppltn_dnsty",
    "avg_fmember",
    "avg_age",
    # 가구 구성 (KOSIS)
    "single_hh_ratio",
    # 주거 유형 (KOSIS)
    "non_apt_ratio",
    "bila_ratio",
    # 접근성 (VWorld POI)
    "subway_dist_km",
    "univ_dist_km",
    # 이동 인구 (KOSIS)
    "net_migration_rate",
    # 주거 면적 (KOSIS)
    "avg_area_m2",
    # 주거 유형 심화 (KOSIS)
    "officetel_ratio",
    # 인구구조 (SGIS)
    "juv_suprt_per",
    # 상권 밀도 (SGIS)
    "corp_cnt",
    # 공간 자기상관 — 인접 행정동 평균 (SGIS 경계 기반, src/enrich_spatial.py)
    "nbr_ppltn_dnsty",
    "nbr_single_hh_ratio",
    "nbr_bila_ratio",
    "nbr_non_apt_ratio",
    "nbr_avg_age",
    "nbr_avg_area_m2",
    "nbr_officetel_ratio",
    "nbr_corp_cnt",
    "nbr_cnt",
    # 접근성/도시형태 (centroid 기반, src/enrich_access.py)
    "dist_to_center",
    "pop_within_3km",
    "pop_within_5km",
    # 비주택 1인거처 수요 (VWorld POI, src/collect_poi2.py)
    "dist_to_gosiwon",
    "gosiwon_2km",
    # 학원가 밀도 — 주변 미술 외 학원 수 (소상공인 POI, src/collect_academy.py)
    "academy_cnt",
    # 이웃 동 학원밀도 공간랙 — 검증된 강신호 (앙상블 OOF +0.010, src/enrich_spatial.py)
    "nbr_academy_cnt",
    # 주의: school_cnt(초등학교 밀도)는 베이스 모델에 미채택 — academy_cnt가 흡수해
    # 앙상블 OOF −0.003로 오히려 손해(검증됨). 단 CSV 컬럼은 유지(초등 세그먼트 수요지수가 사용).
]

# ── 가지치기 (2026-06-29) ──────────────────────────────────────────
# 저중요도·중복(거주/교통 신호 등)을 모델 학습에서만 제외 → 앙상블 OOF 0.7486→0.7556.
# academy_cnt·nbr_academy_cnt(학원가)가 이 신호들을 이미 흡수해 직접 피처론 노이즈였음.
# CSV 컬럼·세그먼트 수요지수엔 그대로 둠. tot_ppltn은 기회점수가 참조 → _get_dong_features가 별도 노출.
PRUNED_COLS = ["nbr_cnt", "tot_ppltn", "avg_area_m2", "non_apt_ratio", "nbr_non_apt_ratio",
               "single_hh_ratio", "bila_ratio", "univ_dist_km", "nbr_bila_ratio",
               "pop_within_5km", "subway_dist_km", "juv_suprt_per", "households",
               # corp_cnt(사업체 수): target 상관 0.087로 무관, 제거 시 앙상블 OOF +0.006 (2026-06-29).
               # nbr_corp_cnt(이웃 사업체)은 상관 0.21로 유지. 성인 세그먼트는 CSV corp_cnt를 계속 사용.
               "corp_cnt"]
FEATURE_COLS = [c for c in FEATURE_COLS if c not in PRUNED_COLS]

FEATURE_LABELS = {
    "tot_ppltn":          "총 인구",
    "households":         "세대 수",
    "ppltn_dnsty":        "인구밀도",
    "avg_fmember":        "평균 가구원",
    "avg_age":            "평균 연령",
    "single_hh_ratio":    "1인가구 비율",
    "non_apt_ratio":      "비주택거처 비율",
    "bila_ratio":         "빌라·다세대 비율",
    "subway_dist_km":     "지하철역 거리",
    "univ_dist_km":       "대학교 거리",
    "net_migration_rate": "순이동률",
    "avg_area_m2":        "주거 전용면적",
    "officetel_ratio":    "오피스텔 비율",
    "juv_suprt_per":      "유소년 부양비",
    "corp_cnt":           "사업체 수",
    "nbr_ppltn_dnsty":    "이웃 인구밀도",
    "nbr_single_hh_ratio":"이웃 1인가구 비율",
    "nbr_bila_ratio":     "이웃 빌라·다세대 비율",
    "nbr_non_apt_ratio":  "이웃 비주택거처 비율",
    "nbr_avg_age":        "이웃 평균 연령",
    "nbr_avg_area_m2":    "이웃 주거 전용면적",
    "nbr_officetel_ratio":"이웃 오피스텔 비율",
    "nbr_corp_cnt":       "이웃 사업체 수",
    "nbr_cnt":            "인접 행정동 수",
    "dist_to_center":     "권역중심 거리",
    "pop_within_3km":     "3km 인구 도달권",
    "pop_within_5km":     "5km 인구 도달권",
    "dist_to_gosiwon":    "고시원 거리",
    "gosiwon_2km":        "2km 고시원 수",
    "academy_cnt":        "주변 학원 수",
    "nbr_academy_cnt":    "이웃 동 학원밀도",
}

# 피처별 메타 (UI 입력 범위/기본값/단위/카테고리)
FEATURE_META = {
    "tot_ppltn":          {"label": "총 인구",         "unit": "명",    "category": "인구통계", "default": 20000, "min": 500,    "max": 60000,  "step": 500,   "fmt": "int"},
    "households":         {"label": "세대 수",         "unit": "세대",  "category": "인구통계", "default": 8000,  "min": 200,    "max": 25000,  "step": 200,   "fmt": "int"},
    "ppltn_dnsty":        {"label": "인구밀도",        "unit": "명/km²","category": "인구통계", "default": 15000, "min": 100,    "max": 80000,  "step": 100,   "fmt": "int"},
    "avg_fmember":        {"label": "평균 가구원",     "unit": "명",    "category": "인구통계", "default": 2.3,   "min": 1.0,    "max": 4.5,    "step": 0.1,   "fmt": "f1"},
    "avg_age":            {"label": "평균 연령",       "unit": "세",    "category": "인구통계", "default": 42.0,  "min": 25.0,   "max": 65.0,   "step": 0.5,   "fmt": "f1"},
    "single_hh_ratio":    {"label": "1인가구 비율",   "unit": "%",     "category": "가구구성", "default": 0.30,  "min": 0.05,   "max": 0.75,   "step": 0.01,  "fmt": "pct"},
    "non_apt_ratio":      {"label": "비주택거처 비율", "unit": "%",     "category": "주거유형", "default": 0.052, "min": 0.0,    "max": 0.50,   "step": 0.005, "fmt": "pct"},
    "bila_ratio":         {"label": "빌라·다세대 비율","unit": "%",     "category": "주거유형", "default": 0.085, "min": 0.0,    "max": 0.60,   "step": 0.005, "fmt": "pct"},
    "subway_dist_km":     {"label": "지하철역 거리",   "unit": "km",    "category": "접근성",   "default": 1.5,   "min": 0.0,    "max": 20.0,   "step": 0.1,   "fmt": "f1"},
    "univ_dist_km":       {"label": "대학교 거리",     "unit": "km",    "category": "접근성",   "default": 3.0,   "min": 0.0,    "max": 30.0,   "step": 0.1,   "fmt": "f1"},
    "net_migration_rate": {"label": "순이동률",        "unit": "",      "category": "이동인구", "default": 0.0,   "min": -0.20,  "max": 0.20,   "step": 0.01,  "fmt": "f2"},
    "avg_area_m2":        {"label": "주거 전용면적",   "unit": "m²",    "category": "주거유형", "default": 45.0,  "min": 10.0,   "max": 120.0,  "step": 1.0,   "fmt": "f1"},
    "officetel_ratio":    {"label": "오피스텔 비율",   "unit": "%",     "category": "주거유형", "default": 0.03,  "min": 0.0,    "max": 0.40,   "step": 0.005, "fmt": "pct"},
    "juv_suprt_per":      {"label": "유소년 부양비",   "unit": "",      "category": "인구구조", "default": 20.0,  "min": 5.0,    "max": 60.0,   "step": 0.5,   "fmt": "f1"},
    "corp_cnt":           {"label": "사업체 수",       "unit": "개",    "category": "상권",     "default": 3000,  "min": 100,    "max": 30000,  "step": 100,   "fmt": "int"},
    # ── GIS 추론: 이웃 평균 (spatial lag) ──
    "nbr_ppltn_dnsty":    {"label": "이웃 인구밀도",     "unit": "명/km²","category": "이웃 (GIS)", "default": 9200,  "min": 0,    "max": 40000,  "step": 100,   "fmt": "int"},
    "nbr_single_hh_ratio":{"label": "이웃 1인가구 비율", "unit": "%",     "category": "이웃 (GIS)", "default": 0.33,  "min": 0.05, "max": 0.70,   "step": 0.01,  "fmt": "pct"},
    "nbr_bila_ratio":     {"label": "이웃 빌라·다세대",  "unit": "%",     "category": "이웃 (GIS)", "default": 0.10,  "min": 0.0,  "max": 0.60,   "step": 0.005, "fmt": "pct"},
    "nbr_non_apt_ratio":  {"label": "이웃 비주택거처",   "unit": "%",     "category": "이웃 (GIS)", "default": 0.05,  "min": 0.0,  "max": 0.60,   "step": 0.005, "fmt": "pct"},
    "nbr_avg_age":        {"label": "이웃 평균 연령",    "unit": "세",    "category": "이웃 (GIS)", "default": 45.0,  "min": 30.0, "max": 61.0,   "step": 0.5,   "fmt": "f1"},
    "nbr_avg_area_m2":    {"label": "이웃 전용면적",     "unit": "m²",    "category": "이웃 (GIS)", "default": 30.0,  "min": 24.0, "max": 36.0,   "step": 0.5,   "fmt": "f1"},
    "nbr_officetel_ratio":{"label": "이웃 오피스텔 비율","unit": "%",     "category": "이웃 (GIS)", "default": 0.03,  "min": 0.0,  "max": 0.16,   "step": 0.005, "fmt": "pct"},
    "nbr_corp_cnt":       {"label": "이웃 사업체 수",    "unit": "개",    "category": "이웃 (GIS)", "default": 2000,  "min": 0,    "max": 11000,  "step": 100,   "fmt": "int"},
    "nbr_cnt":            {"label": "인접 행정동 수",    "unit": "개",    "category": "이웃 (GIS)", "default": 5,     "min": 0,    "max": 14,     "step": 1,     "fmt": "int"},
    # ── GIS 추론: 접근성·POI ──
    "dist_to_center":     {"label": "권역중심 거리",     "unit": "km",    "category": "접근성·POI (GIS)", "default": 13.6, "min": 0.0, "max": 100.0,   "step": 0.5,   "fmt": "f1"},
    "pop_within_3km":     {"label": "3km 인구 도달권",   "unit": "명",    "category": "접근성·POI (GIS)", "default": 135000,"min": 0,  "max": 900000,  "step": 5000,  "fmt": "int"},
    "pop_within_5km":     {"label": "5km 인구 도달권",   "unit": "명",    "category": "접근성·POI (GIS)", "default": 304000,"min": 0,  "max": 1900000, "step": 10000, "fmt": "int"},
    "dist_to_gosiwon":    {"label": "고시원 거리",       "unit": "km",    "category": "접근성·POI (GIS)", "default": 2.0,  "min": 0.0, "max": 75.0,    "step": 0.1,   "fmt": "f1"},
    "gosiwon_2km":        {"label": "2km 고시원 수",     "unit": "개",    "category": "접근성·POI (GIS)", "default": 0,    "min": 0,   "max": 190,     "step": 1,     "fmt": "int"},
    "academy_cnt":        {"label": "주변 학원 수",      "unit": "개",    "category": "학원가 (POI)",     "default": 60,   "min": 0,   "max": 1500,    "step": 10,    "fmt": "int"},
    "nbr_academy_cnt":    {"label": "이웃 동 학원밀도",  "unit": "개",    "category": "이웃 (GIS)",       "default": 60,   "min": 0,   "max": 1500,    "step": 10,    "fmt": "int"},
}

TARGET_COL     = "laundry_cnt"
MODEL_DIR      = pathlib.Path(__file__).parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)
N_FOLDS        = 5
USE_LOG_TARGET = False

# ── 수도권 한정 학습/검색 (서울+경기+인천) ────────────────────────────
# True면 학습 데이터와 앱 검색을 수도권으로 제한. False면 전국.
CAPITAL_ONLY   = True
CAPITAL_SIDO   = {"서울특별시", "경기도", "인천광역시"}


def filter_capital(df: pd.DataFrame) -> pd.DataFrame:
    """adm_nm_full의 시도가 수도권(서울·경기·인천)인 행만 반환.
    CAPITAL_ONLY=False면 원본 그대로."""
    if not CAPITAL_ONLY or "adm_nm_full" not in df.columns:
        return df
    sido = df["adm_nm_full"].astype(str).str.split().str[0]
    return df[sido.isin(CAPITAL_SIDO)].copy()


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    return df.copy()


def _kfold_oof(model_cls, params, X, y, model_name):
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    oof         = np.zeros(len(y))
    fold_scores = []
    models      = []
    y_fit = np.log1p(y) if USE_LOG_TARGET else y

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), 1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr = y_fit.iloc[tr_idx]
        m = model_cls(**params)
        m.fit(X_tr, y_tr)
        raw_pred    = m.predict(X_val)
        pred        = np.expm1(raw_pred) if USE_LOG_TARGET else raw_pred
        oof[val_idx] = pred
        fold_mae = mean_absolute_error(y.iloc[val_idx], pred)
        fold_r2  = r2_score(y.iloc[val_idx], pred)
        fold_scores.append({"fold": fold, "r2": round(float(fold_r2), 4), "mae": round(float(fold_mae), 4)})
        models.append(m)
        print(f"  [{model_name}] fold {fold}  R²={fold_r2:.4f}  MAE={fold_mae:.3f}")

    r2  = r2_score(y, oof)
    mae = mean_absolute_error(y, oof)
    print(f"  [{model_name}] OOF R²={r2:.4f}  MAE={mae:.3f}")
    return models, oof, r2, mae, fold_scores


def train_xgboost(X, y):
    from xgboost import XGBRegressor
    params = dict(
        n_estimators=1000, learning_rate=0.05,
        max_depth=5, subsample=0.8, colsample_bytree=0.7,
        min_child_weight=3, gamma=0.05,
        reg_alpha=0.1, reg_lambda=1.5,
        random_state=42, n_jobs=-1, verbosity=0,
    )
    return _kfold_oof(XGBRegressor, params, X, y, "XGBoost")


def train_lgbm(X, y):
    from lightgbm import LGBMRegressor
    params = dict(
        n_estimators=1000, learning_rate=0.05,
        num_leaves=63, subsample=0.8, colsample_bytree=0.7,
        min_child_samples=15, reg_alpha=0.1, reg_lambda=1.5,
        random_state=42, n_jobs=-1, verbosity=-1,
    )
    return _kfold_oof(LGBMRegressor, params, X, y, "LightGBM")


def train_rf(X, y):
    from sklearn.ensemble import RandomForestRegressor
    params = dict(
        n_estimators=500, max_depth=None,
        max_features="sqrt", min_samples_leaf=2,
        random_state=42, n_jobs=-1,
    )
    return _kfold_oof(RandomForestRegressor, params, X, y, "RandomForest")


def train_et(X, y):
    from sklearn.ensemble import ExtraTreesRegressor
    params = dict(
        n_estimators=500, max_depth=None,
        max_features="sqrt", min_samples_leaf=2,
        random_state=42, n_jobs=-1,
    )
    return _kfold_oof(ExtraTreesRegressor, params, X, y, "ExtraTrees")


def train_hurdle(X, y):
    """Stage1: LGBM classifier (0 vs >0), Stage2: LGBM regressor (>0 subset only)"""
    from lightgbm import LGBMClassifier, LGBMRegressor

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    oof = np.zeros(len(y))
    fold_scores = []
    clf_models, reg_models = [], []
    y_bin = (y > 0).astype(int)

    clf_params = dict(n_estimators=500, learning_rate=0.05, num_leaves=31,
                      min_child_samples=10, reg_alpha=0.1, reg_lambda=1.0,
                      random_state=42, n_jobs=-1, verbosity=-1)
    reg_params = dict(n_estimators=800, learning_rate=0.05, num_leaves=63,
                      subsample=0.8, colsample_bytree=0.7,
                      min_child_samples=10, reg_alpha=0.1, reg_lambda=1.5,
                      random_state=42, n_jobs=-1, verbosity=-1)

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X), 1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr = y.iloc[tr_idx]

        clf = LGBMClassifier(**clf_params)
        clf.fit(X_tr, y_bin.iloc[tr_idx])

        nz = y_tr > 0
        reg = LGBMRegressor(**reg_params)
        reg.fit(X_tr[nz], y_tr[nz])

        p_pos  = clf.predict_proba(X_val)[:, 1]
        reg_p  = np.maximum(reg.predict(X_val), 0)
        pred   = np.maximum(p_pos * reg_p, 0)

        oof[val_idx] = pred
        fold_r2  = r2_score(y.iloc[val_idx], pred)
        fold_mae = mean_absolute_error(y.iloc[val_idx], pred)
        fold_scores.append({"fold": fold, "r2": round(float(fold_r2), 4), "mae": round(float(fold_mae), 4)})
        clf_models.append(clf)
        reg_models.append(reg)
        print(f"  [Hurdle] fold {fold}  R²={fold_r2:.4f}  MAE={fold_mae:.3f}")

    r2  = r2_score(y, oof)
    mae = mean_absolute_error(y, oof)
    print(f"  [Hurdle] OOF R²={r2:.4f}  MAE={mae:.3f}")
    return (clf_models, reg_models), oof, r2, mae, fold_scores


def hurdle_predict(clf_models, reg_models, X: pd.DataFrame) -> np.ndarray:
    p_pos  = np.mean([m.predict_proba(X)[:, 1] for m in clf_models], axis=0)
    reg_p  = np.maximum(np.mean([m.predict(X) for m in reg_models], axis=0), 0)
    pred   = np.maximum(p_pos * reg_p, 0)
    return np.round(pred).astype(int)


def save_models(models_dict: dict):
    for name, models in models_dict.items():
        with open(MODEL_DIR / f"{name}_oof_models.pkl", "wb") as f:
            pickle.dump(models, f)
    print(f"모델 저장: {MODEL_DIR}")


def save_metrics(metrics: dict):
    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def load_metrics() -> dict:
    p = MODEL_DIR / "metrics.json"
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_models(name: str):
    with open(MODEL_DIR / f"{name}_oof_models.pkl", "rb") as f:
        return pickle.load(f)


def save_feature_means(df: pd.DataFrame, trained_cols: list):
    """학습에 사용된 피처의 평균값 저장 (simulate API 기본값으로 활용)"""
    means = {col: round(float(df[col].mean()), 6) for col in trained_cols if col in df.columns}
    with open(MODEL_DIR / "feature_means.json", "w", encoding="utf-8") as f:
        json.dump(means, f, ensure_ascii=False, indent=2)
    with open(MODEL_DIR / "trained_feature_cols.json", "w", encoding="utf-8") as f:
        json.dump(trained_cols, f, ensure_ascii=False, indent=2)
    print(f"피처 평균값 저장: {list(means.keys())}")


def load_feature_means() -> dict:
    p = MODEL_DIR / "feature_means.json"
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_trained_feature_cols() -> list:
    p = MODEL_DIR / "trained_feature_cols.json"
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return [c for c in FEATURE_COLS if c in ["tot_ppltn","households","ppltn_dnsty",
                                               "avg_fmember","avg_age","single_hh_ratio",
                                               "non_apt_ratio","bila_ratio"]]


def ensemble_member_preds(models_dict: dict, X: pd.DataFrame) -> np.ndarray:
    """앙상블 각 모델의 예측을 (n_models, n_samples) 배열로 반환.
    멤버 간 표준편차 = 예측 불확실성(확신도) 추정에 사용."""
    preds = []
    for name, models in models_dict.items():
        if name == "hurdle":
            clf_models, reg_models = models
            pred = hurdle_predict(clf_models, reg_models, X).astype(float)
        else:
            raw  = np.mean([m.predict(X) for m in models], axis=0)
            pred = np.expm1(raw) if USE_LOG_TARGET else raw
        preds.append(np.maximum(pred, 0))
    return np.array(preds)


def ensemble_predict(models_dict: dict, X: pd.DataFrame) -> np.ndarray:
    preds = []
    for name, models in models_dict.items():
        if name == "hurdle":
            clf_models, reg_models = models
            pred = hurdle_predict(clf_models, reg_models, X).astype(float)
        else:
            raw  = np.mean([m.predict(X) for m in models], axis=0)
            pred = np.expm1(raw) if USE_LOG_TARGET else raw
        preds.append(pred)
    result = np.mean(preds, axis=0)
    return np.maximum(result, 0).round().astype(int)
