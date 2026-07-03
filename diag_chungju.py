import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import pandas as pd, numpy as np

df = pd.read_csv('data/raw/features_raw.csv')
lat, lon = 36.614323, 127.51950

lats = np.radians(df['centroid_lat'].values)
lons = np.radians(df['centroid_lon'].values)
clat, clon = np.radians(lat), np.radians(lon)
a = np.sin((lats-clat)/2)**2 + np.cos(clat)*np.cos(lats)*np.sin((lons-clon)/2)**2
d = 6371*2*np.arctan2(np.sqrt(a), np.sqrt(1-a))

# top 5 nearest
top5 = np.argsort(d)[:5]
print("=== 청주시 상당구 호미로 14 기준 수도권 행정동 거리 ===")
for i in top5:
    row = df.iloc[i]
    print(f"  {row['adm_nm']:15s}  거리={d[i]:.1f}km  ppltn_dnsty={row['ppltn_dnsty']:.0f}  laundry={row['laundry_cnt']}")

print()
idx = int(np.argmin(d))
row = df.iloc[idx]
print(f"선택된 행정동: {row['adm_nm']}  ({row['adm_cd7']})")
print(f"거리: {d[idx]:.1f} km  <- 이 거리의 행정동 피처를 사용하는게 문제!")
print(f"ppltn_dnsty={row['ppltn_dnsty']} (청주는 도심인데 이 동네 밀도 값을 씀)")
print()
print("=== 수도권 학습 데이터 위도 범위 ===")
print(f"위도: {df['centroid_lat'].min():.2f} ~ {df['centroid_lat'].max():.2f}")
print(f"청주 위도: {lat:.2f}  <- 수도권 최남단보다 {df['centroid_lat'].min()-lat:.2f}도 아래!")
print()
print("=== 청주 실제 특성 추정 (도심 지역) ===")
print("청주 상당구 금천동 인구밀도: 약 5,000~15,000명/km^2 (도심)")
print(f"현재 사용된 피처 ppltn_dnsty: {row['ppltn_dnsty']} <- 농촌 수준 -> 예측 0")
