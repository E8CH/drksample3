import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import pandas as pd

df = pd.read_csv('data/raw/features_raw.csv')
print('Shape:', df.shape)
print('adm_cd7 dtype:', df['adm_cd7'].dtype)
print('adm_cd7 샘플 (첫 5):', df['adm_cd7'].head().tolist())

# string으로 변환
df['adm_cd7'] = df['adm_cd7'].astype(str).str.strip()

# 청주 상당구 (sgg_cd=33041)
chungju = df[df['adm_cd7'].str.startswith('33041')]
print(f'\n청주 상당구 행정동 수: {len(chungju)}')
print(chungju[['adm_nm', 'adm_cd7', 'ppltn_dnsty', 'laundry_cnt']].to_string())

# 용암1동 직접 찾기
yongam = df[df['adm_nm'] == '용암1동']
print(f'\n용암1동: {len(yongam)}개')
if len(yongam):
    print(yongam[['adm_nm', 'adm_cd7', 'ppltn_dnsty', 'laundry_cnt']].to_string())

# adm_cd7=3304157 확인
target = df[df['adm_cd7'] == '3304157']
print(f'\nadm_cd7=3304157: {len(target)}개')
if len(target):
    print(target.to_string())
else:
    # 비슷한 코드 찾기
    similar = df[df['adm_cd7'].str.startswith('33041')]
    print('  33041로 시작하는 모든 adm_cd7:', similar['adm_cd7'].tolist())
