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

for sido_cd, sido_nm in [('11', '서울'), ('28', '인천'), ('41', '경기')]:
    r = requests.get(
        'https://sgisapi.kostat.go.kr/OpenAPI3/stats/population.json',
        params={'accessToken': token, 'year': '2020', 'adm_cd': sido_cd, 'low_search': '1'}
    )
    result = r.json().get('result', [])
    codes = [str(item['adm_cd']) for item in result]
    print(f'{sido_nm} 시군구 수: {len(codes)}')
    for c in codes[:6]:
        nm = next(item['adm_nm'] for item in result if str(item['adm_cd']) == c)
        print(f'  {c} (len={len(c)}) {nm}')
    print('  ...')
    print(f'  전체 코드: {codes}')
    print()
