"""
VWorld POI API → 행정동별 최근접 지하철역/대학교 거리(km) 계산
"""
import time, math, pathlib, requests, pandas as pd
from dotenv import load_dotenv
import os

ROOT = pathlib.Path(__file__).parent.parent
load_dotenv(ROOT / ".env")
VWORLD_KEY = os.getenv("VWORLD_KEY", "").strip()
SEARCH_URL = "https://api.vworld.kr/req/search"


def _vworld_poi_all(query: str) -> list:
    """VWorld 키워드 검색 전국 페이지네이션 → (lon, lat) 리스트"""
    coords, page = [], 1
    while True:
        try:
            r = requests.get(SEARCH_URL, params={
                "service": "search", "request": "search", "version": "2.0",
                "crs": "EPSG:4326", "query": query, "type": "PLACE",
                "format": "json", "errorformat": "json",
                "size": 1000, "page": page, "key": VWORLD_KEY,
            }, timeout=15)
            data = r.json()
            if data.get("response", {}).get("status") != "OK":
                print(f"  [{query}] 응답 비정상: {data.get('response',{}).get('status')}")
                break
            items = data["response"].get("result", {}).get("items", [])
            if not items:
                break
            for item in items:
                try:
                    pt = item.get("point", {})
                    lon, lat = float(pt.get("x", 0)), float(pt.get("y", 0))
                    if lon and lat:
                        coords.append((lon, lat))
                except Exception:
                    pass
            total = int(data["response"]["record"].get("total", 0))
            print(f"  [{query}] p{page}: 누적 {len(coords)}/{total}")
            if len(coords) >= total:
                break
            page += 1
            time.sleep(0.2)
        except Exception as e:
            print(f"  [{query}] 오류: {e}")
            break
    return coords


def _min_dist_km(base_lon, base_lat, points: list) -> float:
    if not points:
        return 999.0
    R = 6371.0
    clat, clon = math.radians(base_lat), math.radians(base_lon)
    min_d = float("inf")
    for lon, lat in points:
        dlat = math.radians(lat) - clat
        dlon = math.radians(lon) - clon
        a = math.sin(dlat/2)**2 + math.cos(clat) * math.cos(math.radians(lat)) * math.sin(dlon/2)**2
        d = R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        if d < min_d:
            min_d = d
    return round(min_d, 3)


def enrich_poi_distances(csv_path: pathlib.Path):
    df = pd.read_csv(csv_path)
    print(f"기존 데이터: {len(df)}행, 컬럼: {list(df.columns)}")

    need_subway = "subway_dist_km" not in df.columns
    need_univ   = "univ_dist_km"   not in df.columns

    if not need_subway and not need_univ:
        print("subway_dist_km, univ_dist_km 이미 존재. 스킵.")
        return

    subway_pts, univ_pts = [], []

    if need_subway:
        print("\n[1] 지하철역 POI 수집 중...")
        subway_pts = _vworld_poi_all("지하철역")
        print(f"  → {len(subway_pts)}개 좌표 수집")

    if need_univ:
        print("\n[2] 대학교 POI 수집 중...")
        univ_pts = _vworld_poi_all("대학교")
        print(f"  → {len(univ_pts)}개 좌표 수집")

    if need_subway and subway_pts:
        print("\n[3] 지하철역 거리 계산 중...")
        dists = []
        for i, row in df.iterrows():
            dists.append(_min_dist_km(row["centroid_lon"], row["centroid_lat"], subway_pts))
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(df)}")
        df["subway_dist_km"] = dists
        print(f"  subway_dist_km: mean={df['subway_dist_km'].mean():.2f}km, max={df['subway_dist_km'].max():.2f}km")

    if need_univ and univ_pts:
        print("\n[4] 대학교 거리 계산 중...")
        dists = []
        for i, row in df.iterrows():
            dists.append(_min_dist_km(row["centroid_lon"], row["centroid_lat"], univ_pts))
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(df)}")
        df["univ_dist_km"] = dists
        print(f"  univ_dist_km: mean={df['univ_dist_km'].mean():.2f}km, max={df['univ_dist_km'].max():.2f}km")

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n저장 완료: {csv_path}")


if __name__ == "__main__":
    enrich_poi_distances(ROOT / "data" / "raw" / "features_raw.csv")
