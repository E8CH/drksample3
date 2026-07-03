"""LISA(국지적 공간 자기상관) 핫스팟 분석.

SGIS 경계 인접성으로 행 표준화 가중치 W를 만들고, laundry_cnt의
local Moran's I와 순열검정 p값을 계산해 각 행정동을 분류:
  HH = 핫스팟(높은 수요가 높은 이웃에 둘러싸임)
  LL = 콜드스팟(낮은 수요 군집)
  HL = 이상치(높은데 주변은 낮음)  / LH = 이상치(낮은데 주변은 높음)
  NS = 유의하지 않음

결과를 data/raw/hotspot.json 에 저장. Global Moran's I ≈ 0.67(강한 군집).
"""
import json, pathlib
import numpy as np
import pandas as pd
from shapely.geometry import shape
from shapely.strtree import STRtree

ROOT  = pathlib.Path(__file__).parent.parent
CSV   = ROOT / "data" / "raw" / "features_raw.csv"
BOUND = ROOT / "data" / "raw" / "dong_boundaries.json"
OUT   = ROOT / "data" / "raw" / "hotspot.json"
EPS_M = 20.0
N_PERM = 999
SEED  = 42


def build_neighbors(adm_codes):
    polys = json.load(open(BOUND, encoding="utf-8"))
    geoms, codes = [], []
    for cd, g in polys.items():
        try:
            geoms.append(shape(g)); codes.append(cd)
        except Exception:
            pass
    tree = STRtree(geoms)
    code_of = {i: codes[i] for i in range(len(codes))}
    goc = {codes[i]: geoms[i] for i in range(len(codes))}
    idx_of = {cd: i for i, cd in enumerate(adm_codes)}
    nbrs = {i: [] for i in range(len(adm_codes))}
    for i, cd in enumerate(adm_codes):
        g = goc.get(cd)
        if g is None:
            continue
        gb = g.buffer(EPS_M)
        for j in np.atleast_1d(tree.query(gb)):
            ncd = code_of[int(j)]
            if ncd != cd and ncd in idx_of and gb.intersects(geoms[int(j)]):
                nbrs[i].append(idx_of[ncd])
    return nbrs


def compute():
    df = pd.read_csv(CSV)
    df["adm_cd7"] = df["adm_cd7"].astype(str)
    adm = list(df["adm_cd7"])
    nbrs = build_neighbors(adm)

    x = df["laundry_cnt"].astype(float).values
    n = len(x)
    z = x - x.mean()
    m2 = (z**2).sum() / n

    # global Moran's I (행 표준화)
    num = S0 = 0.0
    for i in range(n):
        if nbrs[i]:
            lag = z[list(nbrs[i])].mean()
            num += z[i] * lag * len(nbrs[i]); S0 += len(nbrs[i])
    # 행표준화 환산: I = (1/m2) * mean_i( z_i * lag_i )
    lag_arr = np.array([z[nbrs[i]].mean() if nbrs[i] else 0.0 for i in range(n)])
    global_I = float((z * lag_arr).mean() / m2)

    rng = np.random.default_rng(SEED)
    Ii = (z * lag_arr) / m2
    cats, ps = [], []
    for i in range(n):
        k = len(nbrs[i])
        if k == 0:
            cats.append("NS"); ps.append(1.0); continue
        # 조건부 순열: 나머지 z에서 k개 표본추출 → lag* → I*
        others = np.delete(z, i)
        perms = rng.choice(others, size=(N_PERM, k), replace=True).mean(axis=1)
        Iperm = z[i] * perms / m2
        p = (np.sum(np.abs(Iperm) >= abs(Ii[i])) + 1) / (N_PERM + 1)
        ps.append(float(round(p, 4)))
        if p < 0.05:
            hi, hn = z[i] > 0, lag_arr[i] > 0
            cats.append("HH" if hi and hn else "LL" if (not hi and not hn)
                        else "HL" if hi and not hn else "LH")
        else:
            cats.append("NS")

    result = {adm[i]: {"cat": cats[i], "lisa": round(float(Ii[i]), 4), "p": ps[i]}
              for i in range(n)}
    payload = {"global_moran_i": round(global_I, 4),
               "n_perm": N_PERM,
               "counts": {c: cats.count(c) for c in ("HH", "LL", "HL", "LH", "NS")},
               "dongs": result}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    print(f"Global Moran's I = {global_I:.4f}")
    print(f"분류: {payload['counts']}")
    print(f"저장 완료: {OUT}")


if __name__ == "__main__":
    compute()
