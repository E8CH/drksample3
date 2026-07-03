import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import requests, os
from dotenv import load_dotenv
load_dotenv()
sid = os.getenv('SGIS_SERVICE_ID','').strip()
sec = os.getenv('SGIS_SECRET_KEY','').strip()
vkey = os.getenv('VWORLD_KEY','').strip()

tok = requests.get(
    'https://sgisapi.kostat.go.kr/OpenAPI3/auth/authentication.json',
    params={'consumer_key':sid,'consumer_secret':sec},timeout=10
).json()['result']['accessToken']

addr = "충북 청주시 상당구 호미로 14"
lon, lat = 127.51950, 36.61432

print("=== 방법 1: SGIS 순방향 지오코딩 (주소→adm_cd) ===")
r = requests.get(
    'https://sgisapi.kostat.go.kr/OpenAPI3/addr/geocodewgs84.json',
    params={'accessToken': tok, 'address': addr, 'pagenum': 0, 'resultcount': 3},
    timeout=10)
print(r.json())

print()
print("=== 방법 2: VWorld 역지오코딩 (좌표→주소) ===")
r2 = requests.get(
    'https://api.vworld.kr/req/address',
    params={'service':'address','request':'getAddress','version':'2.0',
            'crs':'epsg:4326','point':f'{lon},{lat}','type':'parcel',
            'key':vkey,'format':'json'},
    timeout=10)
print(r2.json())

print()
print("=== 방법 3: SGIS boundary API로 직접 시군구 조회 후 인구 피처 ===")
# 청주시 상당구 = 43110 (충북 43, 청주 시코드)
r3 = requests.get(
    'https://sgisapi.kostat.go.kr/OpenAPI3/stats/population.json',
    params={'accessToken': tok, 'year': '2020', 'adm_cd': '43110', 'low_search': '1'},
    timeout=15)
data = r3.json().get('result', [])
print(f"43110(상당구) 결과 수: {len(data)}")
if data:
    print("첫 5개 행정동:")
    for item in data[:5]:
        print(f"  {item.get('adm_cd')} {item.get('adm_nm'):15s} ppltn={item.get('tot_ppltn')} dnsty={item.get('ppltn_dnsty')}")
