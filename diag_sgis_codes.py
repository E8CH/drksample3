import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import requests, os
from dotenv import load_dotenv
load_dotenv()
sid = os.getenv('SGIS_SERVICE_ID','').strip()
sec = os.getenv('SGIS_SECRET_KEY','').strip()
tok = requests.get(
    'https://sgisapi.kostat.go.kr/OpenAPI3/auth/authentication.json',
    params={'consumer_key':sid,'consumer_secret':sec},timeout=10
).json()['result']['accessToken']

# SGIS geocode가 반환한 sgg_cd='33041'을 인구 API에 사용해보기
print("=== SGIS 인구 API sgg_cd=33041 (SGIS geocode 반환값) ===")
r = requests.get(
    'https://sgisapi.kostat.go.kr/OpenAPI3/stats/population.json',
    params={'accessToken': tok, 'year': '2020', 'adm_cd': '33041', 'low_search': '1'},
    timeout=15)
result = r.json().get('result', [])
print(f"결과: {len(result)}개")
if result:
    for item in result[:5]:
        print(f"  {item.get('adm_cd')} {item.get('adm_nm'):15s} dnsty={item.get('ppltn_dnsty')}")
print()

# 충북 시도 레벨 조회 (43 대신 다른 코드?)
print("=== 충북 시도 코드 탐색 ===")
for sido in ['33', '34', '43']:
    r = requests.get(
        'https://sgisapi.kostat.go.kr/OpenAPI3/stats/population.json',
        params={'accessToken': tok, 'year': '2020', 'adm_cd': sido, 'low_search': '1'},
        timeout=15)
    res = r.json().get('result', [])
    if res:
        print(f"시도코드 {sido}: {len(res)}개 시군구 -> 첫번째: {res[0].get('adm_cd')} {res[0].get('adm_nm')}")
    else:
        print(f"시도코드 {sido}: 결과 없음")
print()

# SGIS boundary API로 청주 행정동 조회
print("=== SGIS boundary API (충북 33 사용) ===")
r = requests.get(
    'https://sgisapi.kostat.go.kr/OpenAPI3/boundary/hadmarea.json',
    params={'accessToken': tok, 'year': '2020', 'adm_cd': '33041'},
    timeout=15)
res = r.json().get('result', [])
print(f"33041 boundary 결과: {len(res)}개")
if res:
    for item in res[:3]:
        print(f"  adm_cd={item.get('adm_cd')} {item.get('adm_nm')}")
