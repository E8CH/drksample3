"""SHAP 기반 예측 근거 분석.

앙상블 중 가법(additive) 트리 모델 4종(xgb/lgbm/rf/et)의 SHAP 값을 평균해
피처별 기여도를 산출한다. (hurdle 모델은 clf×reg 곱셈 구조라 SHAP 분해가
깔끔하지 않아 제외 — 진짜 OOF 블렌드 철학과도 일치)

각 트리 모델은 가법적이므로  pred = base_value + Σ shap_i  가 성립하고,
모델 평균도 base 평균 + shap 평균으로 그대로 분해된다.

XGBoost/LightGBM은 라이브러리 네이티브 SHAP(pred_contribs / pred_contrib)을
사용한다 — shap 패키지의 XGB 로더가 새 XGBoost의 벡터형 base_score를
파싱하지 못하는 버전 비호환을 피하기 위함. sklearn 포레스트(rf/et)만
shap.TreeExplainer로 처리한다.
"""
import numpy as np
import pandas as pd

ADDITIVE_MODELS = ("xgb", "lgbm", "rf", "et")

_ENTRIES = None  # [(kind, model_or_explainer)] — 최초 호출 시 1회 빌드 후 캐시


def _build_entries(models_dict: dict):
    import shap
    entries = []
    for m in models_dict.get("xgb", []):
        entries.append(("xgb", m))
    for m in models_dict.get("lgbm", []):
        entries.append(("lgbm", m))
    for name in ("rf", "et"):
        for m in models_dict.get(name, []):
            entries.append(("tree", shap.TreeExplainer(m)))
    return entries


def _contrib_xgb(model, X):
    """XGBoost 네이티브 SHAP. 반환 (shap_vec, base)."""
    import xgboost as xgb
    booster = model.get_booster()
    dm = xgb.DMatrix(X, feature_names=list(X.columns))
    c = booster.predict(dm, pred_contribs=True)[0]  # 길이 n_features+1, 마지막=bias
    return c[:-1].astype(float), float(c[-1])


def _contrib_lgbm(model, X):
    """LightGBM 네이티브 SHAP. 반환 (shap_vec, base)."""
    c = model.predict(X, pred_contrib=True)[0]  # 길이 n_features+1, 마지막=bias
    c = np.asarray(c, dtype=float)
    return c[:-1], float(c[-1])


def _contrib_tree(explainer, X):
    """sklearn 포레스트 shap.TreeExplainer. 반환 (shap_vec, base)."""
    sv = np.asarray(explainer.shap_values(X)).reshape(-1)
    base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    return sv, base


def explain_row(models_dict: dict, X: pd.DataFrame, labels: dict = None) -> dict:
    """단일 행 X에 대한 피처별 SHAP 기여도 반환.

    반환: {base_value, predicted_recon, contributions:[{feature,label,value,shap}], n_models}
    contributions 는 |shap| 내림차순 정렬.
    """
    global _ENTRIES
    if _ENTRIES is None:
        _ENTRIES = _build_entries(models_dict)
    if not _ENTRIES:
        return {"base_value": 0.0, "predicted_recon": 0.0,
                "contributions": [], "n_models": 0}

    cols = list(X.columns)
    shap_sum = np.zeros(len(cols), dtype=float)
    base_sum = 0.0
    n = 0
    for kind, obj in _ENTRIES:
        if kind == "xgb":
            sv, base = _contrib_xgb(obj, X)
        elif kind == "lgbm":
            sv, base = _contrib_lgbm(obj, X)
        else:
            sv, base = _contrib_tree(obj, X)
        shap_sum += sv
        base_sum += base
        n += 1

    shap_mean = shap_sum / n
    base_mean = base_sum / n
    labels = labels or {}

    contributions = sorted(
        ({"feature": c,
          "label": labels.get(c, c),
          "value": round(float(X.iloc[0][c]), 4),
          "shap":  round(float(s), 4)}
         for c, s in zip(cols, shap_mean)),
        key=lambda d: abs(d["shap"]), reverse=True,
    )
    pred_recon = base_mean + float(shap_mean.sum())
    return {
        "base_value":      round(base_mean, 3),
        "predicted_recon": round(max(pred_recon, 0.0), 3),
        "contributions":   contributions,
        "n_models":        n,
    }
