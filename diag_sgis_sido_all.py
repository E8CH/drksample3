import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import requests, os, time
from dotenv import load_dotenv
load_dotenv()
sid = os.getenv('SGIS_SERVICE_ID','').strip()
sec = os.getenv('SGIS_SECRET_KEY','').strip()
tok = requests.get(
    'https://sgisapi.kostat.go.kr/OpenAPI3/auth/authentication.json',
    params={'consumer_key':sid,'consumer_secret':sec},timeout=10
).json()['result']['accessToken']

print("=== SGIS 전국 시도 코드 탐색 ===")
found = {}
for code in range(11, 60):
    cd = str(code)
    r = requests.get(
        'https://sgisapi.kostat.go.kr/OpenAPI3/stats/population.json',
        params={'accessToken': tok, 'year': '2020', 'adm_cd': cd, 'low_search': '1'},
        timeout=10)
    result = r.json().get('result', [])
    if result:
        # 첫 시군구명으로 시도 파악
        first = result[0]
        adm_nm = first.get('adm_nm', '')
        # 시도명은 adm_nm이 아닌 상위에 있음 - 시군구 adm_cd 앞 2자리로 시도 구분
        found[cd] = {'count': len(result), 'sample': adm_nm}
        print(f"시도코드 {cd}: {len(result)}개 시군구, 샘플={adm_nm}")
    time.sleep(0.15)

print()
print("=== 발견된 시도코드 요약 ===")
for cd, info in found.items():
    print(f"  {cd}: {info['count']}개 시군구, 샘플={info['sample']}")
