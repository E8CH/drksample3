import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, '.')

import pandas as pd
import numpy as np
import pickle
import requests
from urllib.parse import unquote
from dotenv import load_dotenv
import os

load_dotenv()
VWORLD_KEY     = os.getenv('VWORLD_KEY', '').strip()
DATA_GO_KR_KEY = unquote(os.getenv('DATA_GO_KR_KEY', '').strip())

from src.train import FEATURE_COLS, ensemble_predict

# 모델 로드
models = {}
for name in ('xgb', 'lgbm', 'rf'):
    with open(f'models/{name}_oof_models.pkl', 'rb') as f:
        models[name] = pickle.load(f)
print(f'모델 로드: {list(models.keys())}')

# 행정동 데이터 로드
dong_df = pd.read_csv('data/raw/features_raw.csv')
print(f'행정동 데이터: {len(dong_df)}행, 컬럼: {dong_df.columns.tolist()}')

# VWorld geocode
address = '서울특별시 마포구 합정동 1'
r = requests.get('https://api.vworld.kr/req/address', params={
    'service': 'address', 'request': 'getcoord', 'version': '2.0',
    'crs': 'epsg:4326', 'address': address, 'refine': 'true',
    'format': 'json', 'type': 'parcel', 'key': VWORLD_KEY,
}, timeout=10)
resp = r.json()
print('VWorld 응답:', resp['response']['status'])
pt = resp['response']['result']['point']
lon, lat = float(pt['x']), float(pt['y'])
print(f'좌표: lon={lon}, lat={lat}')

# 가장 가까운 행정동 찾기
R = 6371.0
lons = np.radians(dong_df['centroid_lon'].values)
lats = np.radians(dong_df['centroid_lat'].values)
clon, clat = np.radians(lon), np.radians(lat)
d_lat = lats - clat
d_lon = lons - clon
a = np.sin(d_lat / 2) ** 2 + np.cos(clat) * np.cos(lats) * np.sin(d_lon / 2) ** 2
dists = R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
idx = int(np.argmin(dists))
row = dong_df.iloc[idx]
print(f'가장 가까운 행정동: {row.get("adm_nm", "?")} (거리 {dists[idx]:.3f}km)')

# 피처 준비
X = pd.DataFrame([{k: float(row.get(k, 0)) for k in FEATURE_COLS}])
print('피처:', X.iloc[0].to_dict())

# 예측
pred = int(ensemble_predict(models, X)[0])
print(f'AI 예측: {pred}개')

# 실제 소상공인 조회
r2 = requests.get('https://apis.data.go.kr/B553077/api/open/sdsc2/storeListInRadius',
    params={'serviceKey': DATA_GO_KR_KEY, 'pageNo': 1, 'numOfRows': 1000,
            'radius': 1000, 'cx': lon, 'cy': lat, 'type': 'json'}, timeout=30)
items = r2.json().get('body', {}).get('items', [])
df_stores = pd.DataFrame(items)
actual = int((df_stores['indsSclsNm'] == '셀프 빨래방').sum()) if len(df_stores) > 0 else 0
print(f'실제 셀프빨래방: {actual}개')
