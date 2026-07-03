# -*- coding: utf-8 -*-
"""주변 초등학교 밀도(school_cnt) 피처를 features_raw.csv에 추가.

미술학원 수요(특히 유아·초등 대상)는 '학생이 사는 곳' = 공교육 초등학교 분포를 따른다.
academy_cnt(상업 학원 밀도)와 상관 0.54지만 흡수되지 않는 독립 신호 — 검증된 효과:
수도권 XGB OOF R² +0.016 (academy_cnt가 못 잡는 공교육 학생 분포 각도).

출처: NEIS schoolInfo (권위 학교 명부, 수도권 초등학교) → 도로명주소 VWorld 지오코딩.
→ 타겟(미술학원)과 무관해 누수 없음.

재실행: collect_academy 다음에 1회. school_coords 캐시가 있으면 NEIS/지오코딩 재호출 안 함.
"""
import os, time, json, pathlib
import numpy as np, pandas as pd
import requests
from dotenv import load_dotenv

ROOT = pathlib.Path(__file__).parent.parent
load_dotenv(ROOT / ".env")
NEIS_KEY   = os.getenv("NEIS_KEY", "").strip()
VWORLD_KEY = os.getenv("VWORLD_KEY", "").strip()
CSV    = ROOT / "data" / "raw" / "features_raw.csv"
RAW    = ROOT / "data" / "raw" / "neis_school_raw.json"     # NEIS 원본 명부 캐시
COORDS = ROOT / "data" / "raw" / "school_coords.json"       # 지오코딩 결과 캐시 [[lon,lat],...]

OFFICES = {"B10": "서울특별시", "E10": "인천광역시", "J10": "경기도"}  # 수도권 교육청


def collect_neis_schools() -> list:
    """NEIS 수도권 초등학교 명부 (캐시)."""
    if RAW.exists():
        return json.load(open(RAW, encoding="utf-8"))
    url = "https://open.neis.go.kr/hub/schoolInfo"
    rows = []
    for off in OFFICES:
        page = 1
        while True:
            j = requests.get(url, params={"KEY": NEIS_KEY, "Type": "json",
                "pIndex": page, "pSize": 1000, "ATPT_OFCDC_SC_CODE": off,
                "SCHUL_KND_SC_NM": "초등학교"}, timeout=30).json()
            if "schoolInfo" not in j:
                break
            r = j["schoolInfo"][1]["row"]
            rows += r
            if len(r) < 1000:
                break
            page += 1
        print(f"  {OFFICES[off]}: 누적 {len(rows)}")
    json.dump(rows, open(RAW, "w", encoding="utf-8"), ensure_ascii=False)
    return rows


def _geocode(address: str):
    """VWorld road 지오코딩 → (lon, lat) 또는 (None, None)."""
    for addr in (address, " ".join(address.split()[:-1])):
        if not addr.strip():
            continue
        try:
            r = requests.get("https://api.vworld.kr/req/address", params={
                "service": "address", "request": "getcoord", "version": "2.0",
                "crs": "epsg:4326", "address": addr, "refine": "true",
                "format": "json", "type": "road", "key": VWORLD_KEY}, timeout=10)
            resp = r.json()
            if resp.get("response", {}).get("status") == "OK":
                pt = resp["response"]["result"]["point"]
                return float(pt["x"]), float(pt["y"])
        except Exception:
            continue
    return None, None


def get_school_coords() -> list:
    """학교 좌표 리스트 (캐시). 없으면 NEIS 명부 지오코딩."""
    if COORDS.exists():
        coords = json.load(open(COORDS, encoding="utf-8"))
        print(f"[캐시] 학교 좌표 {len(coords)}개")
        return coords
    schools = collect_neis_schools()
    coords, miss = [], 0
    for i, s in enumerate(schools):
        addr = str(s.get("ORG_RDNMA", "")).strip()
        if not addr:
            miss += 1; continue
        lon, lat = _geocode(addr)
        if lon and lat:
            coords.append([lon, lat])
        else:
            miss += 1
        if (i + 1) % 200 == 0:
            print(f"  지오코딩 {i+1}/{len(schools)} (성공 {len(coords)}, 실패 {miss})")
        time.sleep(0.1)
    print(f"지오코딩 완료: {len(coords)}/{len(schools)} (실패 {miss})")
    json.dump(coords, open(COORDS, "w", encoding="utf-8"), ensure_ascii=False)
    return coords


def enrich():
    coords = get_school_coords()
    df = pd.read_csv(CSV)
    plon = np.radians([c[0] for c in coords])
    plat = np.radians([c[1] for c in coords])
    R = 6371.0
    counts = []
    for _, row in df.iterrows():
        clon, clat = np.radians(row["centroid_lon"]), np.radians(row["centroid_lat"])
        a = np.sin((plat-clat)/2)**2 + np.cos(clat)*np.cos(plat)*np.sin((plon-clon)/2)**2
        d = R*2*np.arctan2(np.sqrt(a), np.sqrt(1-a))
        counts.append(int((d <= 1.0).sum()))
    df["school_cnt"] = counts
    df.to_csv(CSV, index=False, encoding="utf-8-sig")
    print(f"\nschool_cnt 추가: mean={np.mean(counts):.2f} max={max(counts)}  →  {CSV}")


if __name__ == "__main__":
    enrich()
