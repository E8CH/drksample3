"""SGIS boundary/hadmarea.geojson → 전국 행정동 폴리곤 수집.

features_raw.csv의 sigungu_cd 목록을 돌며 행정동 경계 폴리곤(geometry)을
adm_cd7 키로 data/raw/dong_boundaries.json 에 저장한다.

좌표는 SGIS TM(UTM-K) 그대로 저장 — 인접성(touches/intersects)은 위상
불변이라 WGS84 변환 없이 그대로 사용 가능.
"""
import os, json, time, pathlib, requests
import pandas as pd
from dotenv import load_dotenv

ROOT = pathlib.Path(__file__).parent.parent
load_dotenv(ROOT / ".env")
SID = os.getenv("SGIS_SERVICE_ID", "").strip()
SEC = os.getenv("SGIS_SECRET_KEY", "").strip()
OUT = ROOT / "data" / "raw" / "dong_boundaries.json"


def get_token() -> str:
    r = requests.get(
        "https://sgisapi.kostat.go.kr/OpenAPI3/auth/authentication.json",
        params={"consumer_key": SID, "consumer_secret": SEC}, timeout=10)
    return r.json()["result"]["accessToken"]


def collect():
    df = pd.read_csv(ROOT / "data" / "raw" / "features_raw.csv")
    sgg_codes = sorted({str(s) for s in df["sigungu_cd"].dropna().unique()})
    print(f"시군구 {len(sgg_codes)}개 경계 수집 시작")

    token = get_token()
    polys = {}   # adm_cd7 -> geojson geometry dict
    for i, sgg in enumerate(sgg_codes):
        try:
            r = requests.get(
                "https://sgisapi.kostat.go.kr/OpenAPI3/boundary/hadmarea.geojson",
                params={"accessToken": token, "year": "2020", "adm_cd": sgg},
                timeout=25)
            feats = r.json().get("features", [])
            for f in feats:
                props = f.get("properties", {})
                adm = str(props.get("adm_cd", ""))
                geom = f.get("geometry")
                if len(adm) == 7 and geom:
                    polys[adm] = geom
        except Exception as e:
            print(f"  [경고] {sgg}: {str(e)[:120]}")
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(sgg_codes)} 시군구  누적 동 {len(polys)}")
        time.sleep(0.1)

    with open(OUT, "w", encoding="utf-8") as fp:
        json.dump(polys, fp)
    print(f"저장 완료: {OUT}  (행정동 폴리곤 {len(polys)}개)")
    # CSV 매칭률 점검
    csv_codes = {str(c) for c in df["adm_cd7"].astype(str)}
    matched = csv_codes & set(polys.keys())
    print(f"CSV adm_cd7 {len(csv_codes)}개 중 폴리곤 매칭 {len(matched)}개 "
          f"({len(matched)/max(len(csv_codes),1)*100:.1f}%)")


if __name__ == "__main__":
    collect()
