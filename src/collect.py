import time
import requests
import pandas as pd
import numpy as np
from pyproj import Transformer

_TM_TO_WGS84 = Transformer.from_crs("EPSG:5179", "EPSG:4326", always_xy=True)

# 시도 코드 (SGIS 기준)
SUDOGWON_SIDO = ["11", "23", "31"]   # 수도권: 서울, 인천, 경기 (구버전 호환)
ALL_SIDO = [                          # 전국 17개 시도 (SGIS 내부 코드)
    "11",  # 서울
    "21",  # 부산
    "22",  # 대구
    "23",  # 인천
    "24",  # 광주
    "25",  # 대전
    "26",  # 울산
    "29",  # 세종
    "31",  # 경기
    "32",  # 강원
    "33",  # 충북 (SGIS코드: 33, 행안부: 43)
    "34",  # 충남 (SGIS코드: 34, 행안부: 44)
    "35",  # 전북 (SGIS코드: 35, 행안부: 45)
    "36",  # 전남 (SGIS코드: 36, 행안부: 46)
    "37",  # 경북 (SGIS코드: 37, 행안부: 47)
    "38",  # 경남 (SGIS코드: 38, 행안부: 48)
    "39",  # 제주 (SGIS코드: 39, 행안부: 50)
]
# 분석 대상 업종 (소상공인 업종 소분류 코드)
#   P10611 = 미술학원 (교육 > 기타 교육)   ← 현재 타겟
#   S20902 = 셀프 빨래방                     (이전 타겟, 복귀하려면 이 값으로)
SELFLAUNDRY_SCD = "P10611"           # 소상공인 업종 소분류: 미술학원
# 소상공인 P10611엔 KSIC상 교과/음악학원이 ~37% 혼입 → 순수 미술학원(KSIC P85622)만 타겟
TARGET_KSIC     = "P85622"           # 한국표준산업분류: 미술학원 (정제 타겟)
# 컨셉: 입시 제외 종합 미술학원(유아·초등·성인 취미). 상호명에 입시 키워드 있으면 제외.
IPSI_KEYWORDS   = ["입시", "미대", "예고", "예중", "실기", "디자인학원",
                   "미술대학", "정시", "수시", "수능"]


def get_sgis_token(service_id: str, secret_key: str) -> str:
    r = requests.get(
        "https://sgisapi.kostat.go.kr/OpenAPI3/auth/authentication.json",
        params={"consumer_key": service_id, "consumer_secret": secret_key},
        timeout=10,
    )
    return r.json()["result"]["accessToken"]


def _tm_to_wgs84(x, y):
    lon, lat = _TM_TO_WGS84.transform(float(x), float(y))
    return lon, lat


def haversine_km(lon1, lat1, lon2, lat2) -> float:
    from math import radians, sin, cos, sqrt, atan2
    R = 6371.0
    d_lat = radians(lat2 - lat1)
    d_lon = radians(lon2 - lon1)
    a = sin(d_lat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(d_lon / 2) ** 2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))


def get_sigungu_codes(token: str, year: str = "2020", sido_list: list = None) -> list:
    """시군구 코드 목록을 SGIS API에서 동적으로 조회 (sido_list 미지정 시 ALL_SIDO)"""
    codes = []
    for sido_cd in (sido_list or ALL_SIDO):
        r = requests.get(
            "https://sgisapi.kostat.go.kr/OpenAPI3/stats/population.json",
            params={"accessToken": token, "year": year, "adm_cd": sido_cd, "low_search": "1"},
            timeout=15,
        )
        result = r.json().get("result", [])
        for item in result:
            cd = str(item.get("adm_cd", ""))
            if len(cd) == 5:
                codes.append(cd)
        time.sleep(0.1)
    return codes


def get_dong_centroids(token: str, sigungu_codes: list, year: str = "2020") -> pd.DataFrame:
    """시군구별 SGIS boundary API → 행정동 centroid WGS84 (7자리 adm_cd)"""
    rows = []
    for i, sigungu_cd in enumerate(sigungu_codes):
        try:
            r = requests.get(
                "https://sgisapi.kostat.go.kr/OpenAPI3/boundary/hadmarea.json",
                params={"accessToken": token, "year": year, "adm_cd": sigungu_cd},
                timeout=15,
            )
            result = r.json().get("result", [])
            for item in result:
                adm_cd = str(item.get("adm_cd", ""))
                if len(adm_cd) != 7:
                    continue
                x, y = item.get("x"), item.get("y")
                if x is None or y is None:
                    continue
                lon, lat = _tm_to_wgs84(x, y)
                rows.append({
                    "adm_cd7":     adm_cd,
                    "adm_nm_full": item.get("adm_nm", ""),
                    "sigungu_cd":  sigungu_cd,
                    "centroid_lon": round(lon, 6),
                    "centroid_lat": round(lat, 6),
                })
        except Exception as e:
            print(f"  [경고] boundary {sigungu_cd}: {e}")
        if (i + 1) % 10 == 0:
            print(f"  centroid 수집: {i+1}/{len(sigungu_codes)} 시군구")
        time.sleep(0.1)
    return pd.DataFrame(rows)


def get_dong_population(token: str, sigungu_codes: list, year: str = "2020") -> pd.DataFrame:
    """시군구별 SGIS population API → 행정동 인구 피처 (8자리 adm_cd)"""
    rows = []
    for i, sigungu_cd in enumerate(sigungu_codes):
        try:
            r = requests.get(
                "https://sgisapi.kostat.go.kr/OpenAPI3/stats/population.json",
                params={"accessToken": token, "year": year,
                        "adm_cd": sigungu_cd, "low_search": "1"},
                timeout=15,
            )
            result = r.json().get("result", [])
            for item in result:
                adm_cd = str(item.get("adm_cd", ""))
                if len(adm_cd) != 8:
                    continue
                rows.append({
                    "adm_cd":      adm_cd,
                    "adm_cd7":     adm_cd[:7],
                    "adm_nm":      item.get("adm_nm", ""),
                    "tot_ppltn":   float(item.get("tot_ppltn", 0) or 0),
                    "ppltn_dnsty": float(item.get("ppltn_dnsty", 0) or 0),
                    "avg_fmember": float(item.get("avg_fmember_cnt", 0) or 0),
                    "households":  float(item.get("tot_family", 0) or 0),
                })
        except Exception as e:
            print(f"  [경고] population {sigungu_cd}: {e}")
        if (i + 1) % 10 == 0:
            print(f"  인구 수집: {i+1}/{len(sigungu_codes)} 시군구")
        time.sleep(0.1)
    return pd.DataFrame(rows)


def get_all_selflaundry(data_go_kr_key: str) -> pd.DataFrame:
    """소상공인 API: 전국 셀프빨래방 전체 목록 (indsSclsCd=S20902)"""
    rows = []
    page = 1
    total = None
    while True:
        try:
            r = requests.get(
                "https://apis.data.go.kr/B553077/api/open/sdsc2/storeListInUpjong",
                params={
                    "serviceKey": data_go_kr_key,
                    "pageNo": page, "numOfRows": 1000,
                    "divId": "indsSclsCd", "key": SELFLAUNDRY_SCD,
                    "type": "json",
                },
                timeout=30,
            )
            body = r.json().get("body", {})
            if total is None:
                total = body.get("totalCount", 0)
            items = body.get("items", [])
            if not items:
                break
            rows.extend(items)
            print(f"  셀프빨래방 수집: {len(rows)}/{total}")
            if len(rows) >= total:
                break
            page += 1
            time.sleep(0.3)
        except Exception as e:
            print(f"  [경고] storeListInUpjong page {page}: {e}")
            break
    df = pd.DataFrame(rows)
    if TARGET_KSIC and len(df) > 0 and "ksicCd" in df.columns:
        n0 = len(df)
        df = df[df["ksicCd"] == TARGET_KSIC]
        print(f"  KSIC {TARGET_KSIC}(순수 미술학원) 필터: {n0} → {len(df)}")
    if len(df) > 0 and "bizesNm" in df.columns:        # 입시 미술학원 제외
        n0 = len(df)
        df = df[~df["bizesNm"].astype(str).str.contains("|".join(IPSI_KEYWORDS), na=False)]
        print(f"  입시 제외: {n0} → {len(df)}")
    if len(df) > 0 and "lon" in df.columns and "lat" in df.columns:
        df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
        df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
        df = df.dropna(subset=["lon", "lat"])
    return df


def count_laundry_in_radius(
    dong_df: pd.DataFrame,
    laundry_df: pd.DataFrame,
    radius_km: float = 1.0,
) -> pd.Series:
    """각 행정동 centroid 기준 radius_km 내 셀프빨래방 수 집계 (numpy 벡터화)"""
    R = 6371.0
    llon = np.radians(laundry_df["lon"].values)
    llat = np.radians(laundry_df["lat"].values)
    counts = []
    for _, row in dong_df.iterrows():
        clon = np.radians(row["centroid_lon"])
        clat = np.radians(row["centroid_lat"])
        d_lat = llat - clat
        d_lon = llon - clon
        a = np.sin(d_lat / 2) ** 2 + np.cos(clat) * np.cos(llat) * np.sin(d_lon / 2) ** 2
        dists = R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        counts.append(int((dists <= radius_km).sum()))
    return pd.Series(counts, index=dong_df.index)
