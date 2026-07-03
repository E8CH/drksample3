"""NEIS 미술학원 수강료 → 시군구 단위 시장정보(market_info.json) 생성.

소상공인 데이터엔 없는 '가격/소득' 신호. 모델 피처로는 academy_cnt가 흡수해
효과 ~0이지만(검증됨), 창업자 의사결정용 '지역 시장정보'로는 직접 유용하다.
지오코딩 불필요 — NEIS가 시군구(ADMST_ZONE_NM)를 직접 제공.

출력: data/raw/market_info.json  { "시도|시군구": {tuition_median, academy_cnt, percentile, level} }
"""
import os, re, json, pathlib
import numpy as np
import requests
from dotenv import load_dotenv

ROOT = pathlib.Path(__file__).parent.parent
load_dotenv(ROOT / ".env")
KEY   = os.getenv("NEIS_KEY", "").strip()
CACHE = ROOT / "data" / "raw" / "neis_art_cache.json"
OUT   = ROOT / "data" / "raw" / "market_info.json"

OFFICES = {"B10": "서울특별시", "E10": "인천광역시", "J10": "경기도"}  # 수도권 교육청
SIDO_NM = {"서울특별시교육청": "서울특별시", "인천광역시교육청": "인천광역시", "경기도교육청": "경기도"}


def collect_neis() -> list:
    if CACHE.exists():
        return json.load(open(CACHE, encoding="utf-8"))
    url = "https://open.neis.go.kr/hub/acaInsTiInfo"
    rows = []
    for off in OFFICES:
        page = 1
        while True:
            j = requests.get(url, params={"KEY": KEY, "Type": "json", "pIndex": page,
                "pSize": 1000, "ATPT_OFCDC_SC_CODE": off, "LE_CRSE_NM": "미술"}, timeout=30).json()
            if "acaInsTiInfo" not in j:
                break
            r = j["acaInsTiInfo"][1]["row"]; rows += r
            if len(r) < 1000:
                break
            page += 1
        print(f"  {OFFICES[off]}: 누적 {len(rows)}")
    json.dump(rows, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)
    return rows


def _fee(s):
    nums = [int(n) for n in re.findall(r"(\d{4,7})", str(s))]
    nums = [n for n in nums if 20000 <= n <= 1000000]   # 월 수강료 합리 범위
    return float(np.median(nums)) if nums else np.nan


def build():
    rows = collect_neis()
    by = {}
    inst = {}   # (sido,sgg) → [교습소수, 학원수]  (ACA_INSTI_SC_NM, 100% 채움)
    for x in rows:
        sido = SIDO_NM.get(x.get("ATPT_OFCDC_SC_NM"))
        sgg  = x.get("ADMST_ZONE_NM")
        fee  = _fee(x.get("PSNBY_THCC_CNTNT"))
        if not sido or not sgg:
            continue
        by.setdefault((sido, sgg), []).append(fee)
        c = inst.setdefault((sido, sgg), [0, 0])
        if x.get("ACA_INSTI_SC_NM") == "교습소":
            c[0] += 1
        elif x.get("ACA_INSTI_SC_NM") == "학원":
            c[1] += 1

    stats = []
    for (sido, sgg), fees in by.items():
        valid = [f for f in fees if not np.isnan(f)]
        gyo, hak = inst.get((sido, sgg), [0, 0])
        tot_inst = gyo + hak
        stats.append({"sido": sido, "sgg": sgg, "academy_cnt": len(fees),
                      "tuition_median": float(np.median(valid)) if valid else None,
                      "gyoseupso_cnt": gyo, "hagwon_cnt": hak,
                      "gyoseupso_ratio": round(gyo / tot_inst, 2) if tot_inst else None})

    # 수강료 백분위 (수도권 시군구 기준)
    priced = [s for s in stats if s["tuition_median"] is not None]
    vals = sorted(s["tuition_median"] for s in priced)
    out = {}
    for s in stats:
        t = s["tuition_median"]
        if t is None:
            pct, level = None, None
        else:
            pct = round(sum(1 for v in vals if v <= t) / len(vals) * 100)
            level = "높음" if pct >= 70 else ("낮음" if pct <= 30 else "중간")
        out[f"{s['sido']}|{s['sgg']}"] = {
            "tuition_median": int(t) if t else None,
            "academy_cnt": s["academy_cnt"],
            "percentile": pct, "level": level,
            "gyoseupso_cnt": s["gyoseupso_cnt"], "hagwon_cnt": s["hagwon_cnt"],
            "gyoseupso_ratio": s["gyoseupso_ratio"],
        }
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n시군구 {len(out)}개 시장정보 저장: {OUT}")


if __name__ == "__main__":
    build()
