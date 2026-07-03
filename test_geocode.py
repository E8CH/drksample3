import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import requests
from dotenv import load_dotenv
import os
load_dotenv()
KEY = os.getenv('VWORLD_KEY','').strip()

def try_geocode(address, addr_type):
    r = requests.get('https://api.vworld.kr/req/address', params={
        'service': 'address', 'request': 'getcoord', 'version': '2.0',
        'crs': 'epsg:4326', 'address': address, 'refine': 'true',
        'format': 'json', 'type': addr_type, 'key': KEY,
    }, timeout=10)
    resp = r.json()
    status = resp['response']['status']
    if status == 'OK':
        pt = resp['response']['result']['point']
        return status, float(pt['x']), float(pt['y'])
    return status, None, None

tests = [
    ('서울특별시 마포구 합정동 1', 'parcel'),
    ('서울특별시 마포구 합정동 476', 'parcel'),
    ('서울특별시 마포구 합정동', 'parcel'),
    ('서울특별시 마포구 합정동', 'road'),
    ('서울 마포구 합정동', 'parcel'),
]
for addr, t in tests:
    st, lon, lat = try_geocode(addr, t)
    print(f'[{t}] {addr} -> {st} {f"lon={lon:.5f} lat={lat:.5f}" if lon else ""}')
