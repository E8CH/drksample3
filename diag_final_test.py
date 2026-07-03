import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import requests

tests = [
    ("충북 청주시 상당구 호미로 14",   "청주 (원래 문제 케이스)"),
    ("서울특별시 마포구 합정동",        "서울 마포구 합정동"),
    ("부산광역시 해운대구 우동",        "부산 해운대구"),
    ("경기도 수원시 팔달구 인계동",     "수원 인계동"),
    ("대구광역시 중구 동성로",          "대구 동성로"),
]

print("=" * 75)
print(f"{'주소':<30} {'행정동':<12} {'예측':>4} {'실제':>4} {'밀도':>8} {'결과'}")
print("=" * 75)

for addr, label in tests:
    try:
        r = requests.get('http://localhost:8000/predict',
                         params={'address': addr}, timeout=30)
        d = r.json()
        if r.status_code != 200:
            print(f"{label:<30} ERROR: {d.get('detail','?')}")
            continue
        pred = d['predicted']
        actual = d['actual']
        dens = d['features'].get('ppltn_dnsty', 0)
        adm = d['adm_nm']
        match = "✓" if abs(pred - actual) <= 1 else ("△" if abs(pred-actual) <= 3 else "✗")
        ood = f" [OOD {d['ood_warning'].split('까지')[0].split('최근접')[1].strip()}]" if 'ood_warning' in d else ""
        print(f"{label:<30} {adm:<12} {pred:>4} {actual:>4} {dens:>8.0f} {match}{ood}")
    except Exception as e:
        print(f"{label:<30} EXCEPTION: {e}")

print("=" * 75)
print("판정 기준: ✓=오차1이하  △=오차3이하  ✗=오차4이상")
