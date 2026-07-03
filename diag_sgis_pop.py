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

# VWorld reverse geocoding 결과에서 얻은 정보:
# level4AC=4311172000 (행정동 코드 10자리)
# adm_cd7 = 4311172 (7자리)
# level2 = 청주시 상당구
# leg_cd = 4311112400

# 가능한 시군구 코드들 시도
test_codes = ['43111', '43110', '43113']
for cd in test_codes:
    r = requests.get(
        'https://sgisapi.kostat.go.kr/OpenAPI3/stats/population.json',
        params={'accessToken': tok, 'year': '2020', 'adm_cd': cd, 'low_search': '1'},
        timeout=15)
    result = r.json().get('result', [])
    print(f"sigungu_cd={cd}: 결과 {len(result)}개")
    if result:
        for item in result[:3]:
            print(f"  {item.get('adm_cd')} {item.get('adm_nm'):15s} dnsty={item.get('ppltn_dnsty')}")
        # 용암1동 찾기 (adm_cd7=4311172)
        for item in result:
            if str(item.get('adm_cd',''))[:7] == '4311172':
                print(f"  *** 용암1동 찾음: {item}")
        break
print()

# 행정동 코드 앞 7자리로 직접 조회 시도
print("=== 행정동 코드 4311172 직접 조회 ===")
r = requests.get(
    'https://sgisapi.kostat.go.kr/OpenAPI3/stats/population.json',
    params={'accessToken': tok, 'year': '2020', 'adm_cd': '4311172', 'low_search': '0'},
    timeout=15)
print(r.json())
