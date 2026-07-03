import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import requests, os, json
from dotenv import load_dotenv
load_dotenv()
sid = os.getenv('SGIS_SERVICE_ID','').strip()
sec = os.getenv('SGIS_SECRET_KEY','').strip()
tok = requests.get(
    'https://sgisapi.kostat.go.kr/OpenAPI3/auth/authentication.json',
    params={'consumer_key':sid,'consumer_secret':sec},timeout=10
).json()['result']['accessToken']
print('token OK')

lon, lat = 127.51950, 36.61432   # 청주 상당구

# addr_type 없이 시도
tests = [
    {},
    {"addr_type": "0"},
    {"addr_type": "1"},
    {"addr_type": "3"},
]
for extra in tests:
    params = {"accessToken": tok, "x_coor": lon, "y_coor": lat}
    params.update(extra)
    r = requests.get(
        'https://sgisapi.kostat.go.kr/OpenAPI3/addr/rgeocodewgs84.json',
        params=params, timeout=10)
    print(f"addr_type={extra.get('addr_type','없음'):5s} -> {r.json()}")
