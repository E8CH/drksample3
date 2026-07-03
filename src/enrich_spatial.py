"""SGIS 행정동 경계 → 인접 행정동(spatial lag) 피처를 features_raw.csv에 추가.

이웃 행정동의 '피처' 평균만 사용 (타겟 제외 → 타겟 누수 없음).
인접성은 폴리곤이 맞닿는지(touches/intersects)로 판정. SGIS 단순화 폴리곤의
미세 갭을 보정하기 위해 EPS(m) 버퍼 후 교차 판정.

선행: src/collect_boundary.py 실행 → data/raw/dong_boundaries.json
검증된 효과: blend OOF R² 0.668 → 0.707 (Δ+0.039), 타겟 누수 없음.
"""
import json, pathlib
import numpy as np
import pandas as pd
from shapely.geometry import shape
from shapely.strtree import STRtree

ROOT     = pathlib.Path(__file__).parent.parent
CSV      = ROOT / "data" / "raw" / "features_raw.csv"
BOUND    = ROOT / "data" / "raw" / "dong_boundaries.json"
EPS_M    = 20.0  # TM(UTM-K) meters — 단순화 폴리곤 갭 보정

# 이웃 평균을 낼 원본 피처 (타겟/식별자 제외)
# academy_cnt(학원밀도) 공간랙은 검증된 강신호 — 앙상블 OOF +0.010 (단, academy_cnt가
# CSV에 먼저 있어야 함: collect_academy 이후 실행할 것).
LAG_SRC = ["ppltn_dnsty", "single_hh_ratio", "bila_ratio", "non_apt_ratio",
           "avg_age", "avg_area_m2", "officetel_ratio", "corp_cnt", "academy_cnt"]
NBR_COLS = ["nbr_" + c for c in LAG_SRC] + ["nbr_cnt"]


def build_adjacency(adm_codes):
    """adm_cd7 리스트 → {adm_cd7: [neighbor adm_cd7...]}"""
    polys_raw = json.load(open(BOUND, encoding="utf-8"))
    geoms, codes = [], []
    for cd, g in polys_raw.items():
        try:
            geoms.append(shape(g)); codes.append(cd)
        except Exception:
            pass
    tree = STRtree(geoms)
    code_of = {i: codes[i] for i in range(len(codes))}
    geom_of = {codes[i]: geoms[i] for i in range(len(codes))}

    adj = {}
    for cd in adm_codes:
        g = geom_of.get(cd)
        if g is None:
            adj[cd] = []
            continue
        gb = g.buffer(EPS_M)
        nbrs = []
        for j in np.atleast_1d(tree.query(gb)):
            ncd = code_of[int(j)]
            if ncd != cd and gb.intersects(geoms[int(j)]):
                nbrs.append(ncd)
        adj[cd] = nbrs
    return adj


def enrich():
    df = pd.read_csv(CSV)
    df["adm_cd7"] = df["adm_cd7"].astype(str)
    adj = build_adjacency(set(df["adm_cd7"]))

    ncnt = [len(adj[c]) for c in df["adm_cd7"]]
    print(f"인접성: 이웃 mean={np.mean(ncnt):.1f} median={np.median(ncnt):.0f} "
          f"이웃0개={sum(1 for n in ncnt if n==0)}개")

    by_code = {cd: df[df["adm_cd7"] == cd].iloc[0] for cd in df["adm_cd7"]}
    rows = []
    for cd in df["adm_cd7"]:
        nbrs = adj[cd]
        rec = {}
        if nbrs:
            sub = df[df["adm_cd7"].isin(nbrs)]
            for c in LAG_SRC:
                rec["nbr_" + c] = float(sub[c].mean())
            rec["nbr_cnt"] = len(nbrs)
        else:                       # 이웃 없음(섬/경계 누락) → 자기값으로 폴백
            own = by_code[cd]
            for c in LAG_SRC:
                rec["nbr_" + c] = float(own[c])
            rec["nbr_cnt"] = 0
        rows.append(rec)

    lag_df = pd.DataFrame(rows, index=df.index)
    for c in NBR_COLS:              # 재실행 시 기존 컬럼 갱신
        df[c] = lag_df[c].values

    df.to_csv(CSV, index=False, encoding="utf-8-sig")
    print(f"저장 완료: {CSV}")
    print(f"추가/갱신 컬럼 ({len(NBR_COLS)}): {NBR_COLS}")


if __name__ == "__main__":
    enrich()
