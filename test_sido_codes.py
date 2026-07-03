import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, '.')
import requests
from dotenv import load_dotenv
import os

load_dotenv()
token = requests.get(
    'https://sgisapi.kostat.go.kr/OpenAPI3/auth/authentication.json',
    params={'consumer_key': os.getenv('SGIS_SERVICE_ID','').strip(),
            'consumer_secret': os.getenv('SGIS_SECRET_KEY','').strip()}
).json()['result']['accessToken']

# 전국 시도 조회 (low_search=1 on 최상위)
test_codes = ['11', '23', '28', '31', '41', '2', '3', '4']
for cd in test_codes:
    r = requests.get(
        'https://sgisapi.kostat.go.kr/OpenAPI3/stats/population.json',
        params={'accessToken': token, 'year': '2020', 'adm_cd': cd, 'low_search': '0'}
    )
    result = r.json()
    if result.get('errCd') == 0 and result.get('result'):
        items = result['result']
        print(f'adm_cd={cd}: {len(items)}개 -> {items[0].get("adm_nm","")}')
    else:
        print(f'adm_cd={cd}: errCd={result.get("errCd")} / {result.get("errMsg","")}')
