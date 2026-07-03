"""유사 지점 비교 (case-based reasoning).

피처 공간(상권 프로파일) 최근접 행정동을 찾는다 — 물리적 거리가 아니라
인구·1인가구·고시원 등 '상권 구조'가 닮은 동. 피처 중요도로 가중해 빨래방
수요에 중요한 차원 위주로 유사도를 잰다.

⚠️ 타겟(빨래방 수)은 유사도 계산에 넣지 않는다(순환 방지). 빨래방 수는
비교 '결과'로만 보여준다. 이를 통해 "상권은 닮았는데 빨래방이 적은 동"
(=진입 기회)을 정직하게 식별한다.
"""
import numpy as np


def prepare(df, feature_cols, importance: dict):
    """유사도 인덱스 사전계산. df는 _DONG_DF(원본), feature_cols=학습 피처."""
    cols = [c for c in feature_cols if c in df.columns]
    M = df[cols].astype(float).values
    mean = M.mean(axis=0)
    std  = M.std(axis=0) + 1e-9
    # 중요도 가중 (sqrt), 평균 1로 정규화
    w = np.array([max(importance.get(c, 0.0), 0.0) for c in cols])
    w = w / w.sum() * len(w) if w.sum() > 0 else np.ones(len(cols))
    wsqrt = np.sqrt(np.maximum(w, 1e-6))
    Z = (M - mean) / std * wsqrt          # 표준화·가중 행렬

    # 유사도% 스케일: 전형적 최근접(1st NN) 거리가 ~90%가 되도록 d0 보정
    # sim% = 100*exp(-dist/d0), d0 = median(1st-NN dist) / -ln(0.9)
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=min(2, len(Z))).fit(Z)
    d, _ = nn.kneighbors(Z)
    d1 = float(np.median(d[:, 1])) if d.shape[1] > 1 else 1.0
    d0 = (d1 / 0.10536) or 1.0   # -ln(0.9)=0.10536

    laundry = df["laundry_cnt"].astype(float).values if "laundry_cnt" in df else np.zeros(len(df))

    # K-Means 상권 유형 (유사도와 동일한 가중 공간). 명명은 비가중 z로.
    K = 6
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Z)
    labels = km.labels_
    uz = (M - mean) / std                       # 비가중 표준화 (명명용)
    cluster_names, cluster_avg, cluster_size = {}, {}, {}
    for c in range(K):
        m = labels == c
        zc = uz[m].mean(axis=0)
        cluster_names[c] = _name_cluster(dict(zip(cols, zc)))
        cluster_avg[c]   = round(float(laundry[m].mean()), 1)
        cluster_size[c]  = int(m.sum())

    return {
        "cols": cols, "mean": mean, "std": std, "wsqrt": wsqrt,
        "Z": Z, "d0": d0,
        "km": km, "cluster_names": cluster_names,
        "cluster_avg": cluster_avg, "cluster_size": cluster_size,
        "adm_cd7":   df["adm_cd7"].astype(str).values if "adm_cd7" in df else None,
        "adm_nm":    df.get("adm_nm", df.get("adm_nm_full", "")).astype(str).values,
        "laundry":   laundry,
        "lon":       df["centroid_lon"].astype(float).values if "centroid_lon" in df else np.zeros(len(df)),
        "lat":       df["centroid_lat"].astype(float).values if "centroid_lat" in df else np.zeros(len(df)),
    }


def _name_cluster(z: dict) -> str:
    """군집 중심의 비가중 z-score로 상권 유형 명명 (가장 두드러진 특성 기준)."""
    if z.get("gosiwon_2km", 0) > 0.8 or z.get("dist_to_gosiwon", 0) < -0.7:
        return "고시원 밀집형"
    if z.get("ppltn_dnsty", 0) > 0.9:
        return "고밀도 도심형"
    if z.get("single_hh_ratio", 0) > 0.6:
        return "1인가구 밀집형"
    if z.get("corp_cnt", 0) > 0.8:
        return "상업 밀집형"
    if z.get("univ_dist_km", 0) > 1.0 or z.get("dist_to_gosiwon", 0) > 1.2:
        return "외곽 고립형"
    if z.get("avg_age", 0) > 0.6:
        return "고령 주거형"
    if z.get("ppltn_dnsty", 0) < -0.6:
        return "교외·농촌형"
    return "일반 주거형"


def _zvec(state, feat: dict) -> np.ndarray:
    cols = state["cols"]
    v = np.array([float(feat.get(c, state["mean"][i])) for i, c in enumerate(cols)])
    return (v - state["mean"]) / state["std"] * state["wsqrt"]


def assign_cluster(state, feat: dict) -> dict:
    """조회 동의 상권 유형(K-Means) 반환."""
    if "km" not in state:
        return {}
    zq = _zvec(state, feat).reshape(1, -1)
    c = int(state["km"].predict(zq)[0])
    return {
        "type": state["cluster_names"].get(c, f"유형{c}"),
        "type_avg_laundry": state["cluster_avg"].get(c),
        "type_size": state["cluster_size"].get(c),
    }


def query(state, feat: dict, k: int = 5, exclude_adm: str = None):
    """feat(피처 dict) → 유사 동 top-k. 반환 리스트 + 비교용 메타."""
    cols = state["cols"]
    v = np.array([float(feat.get(c, state["mean"][i])) for i, c in enumerate(cols)])
    zq = (v - state["mean"]) / state["std"] * state["wsqrt"]
    dist = np.sqrt(((state["Z"] - zq) ** 2).sum(axis=1))

    order = np.argsort(dist)
    results, seen = [], 0
    for idx in order:
        adm = state["adm_cd7"][idx] if state["adm_cd7"] is not None else None
        if exclude_adm and adm == exclude_adm:
            continue
        sim = round(100 * float(np.exp(-dist[idx] / state["d0"])), 1)
        results.append({
            "adm_cd7": adm,
            "adm_nm":  state["adm_nm"][idx],
            "similarity": sim,
            "laundry_cnt": int(round(state["laundry"][idx])),
            "lon": float(state["lon"][idx]),
            "lat": float(state["lat"][idx]),
        })
        seen += 1
        if seen >= k:
            break
    return results
