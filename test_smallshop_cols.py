import requests
from urllib.parse import unquote
import pandas as pd

DATA_GO_KR_KEY = unquote('6ijub2NAGxT7zqxx%2Bz3K3OG9KkePacetBnVulr5M0Vs0N2UNcuMsu3OCPr7Z9GdUqIL4Fe1VUeT8fSAzbTmXdA%3D%3D')
LAT, LON = 37.5796, 127.0106

r = requests.get(
    'https://apis.data.go.kr/B553077/api/open/sdsc2/storeListInRadius',
    params={
        'serviceKey': DATA_GO_KR_KEY,
        'pageNo': 1, 'numOfRows': 20,
        'radius': 1000, 'cx': LON, 'cy': LAT,
        'type': 'json',
    }
)
body = r.json().get('body', {})
items = body.get('items', [])
df = pd.DataFrame(items)

print('=== 컬럼 목록 ===')
print(df.columns.tolist())
print()
print('=== 첫 번째 행 (전체 필드) ===')
if len(df) > 0:
    for k, v in df.iloc[0].items():
        print(f'  {k}: {v}')
print()
print('=== uptaeNm 유니크 값 ===')
if 'uptaeNm' in df.columns:
    print(df['uptaeNm'].value_counts().to_string())
print()
print('=== indsMclsNm 유니크 값 ===')
if 'indsMclsNm' in df.columns:
    print(df['indsMclsNm'].value_counts().to_string())
print()
print('=== indsSclsNm 유니크 값 ===')
if 'indsSclsNm' in df.columns:
    print(df['indsSclsNm'].value_counts().to_string())
