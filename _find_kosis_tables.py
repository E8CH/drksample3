import requests, os, json
from dotenv import load_dotenv
load_dotenv('.env')
SGIS_ID  = os.getenv('SGIS_SERVICE_ID','').strip()
SGIS_SEC = os.getenv('SGIS_SECRET_KEY','').strip()

# SGIS 토큰
r = requests.get('https://sgisapi.kostat.go.kr/OpenAPI3/auth/authentication.json',
    params={'consumer_key': SGIS_ID, 'consumer_secret': SGIS_SEC}, timeout=10)
token = r.json()['result']['accessToken']

# 서울 종로구(11010) population API 전체 응답
r2 = requests.get('https://sgisapi.kostat.go.kr/OpenAPI3/stats/population.json',
    params={'accessToken': token, 'year': '2020', 'adm_cd': '11010', 'low_search': '1'}, timeout=15)
result = r2.json().get('result', [])
print(f'총 {len(result)}개 행정동')
if result:
    first = result[0]
    print(f'전체 필드 ({len(first)}개):')
    for k, v in sorted(first.items()):
        print(f'  {k}: {v}')
