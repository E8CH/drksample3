import os, requests
from dotenv import load_dotenv
from urllib.parse import unquote, quote
import pathlib

load_dotenv(pathlib.Path(__file__).parent / ".env")
raw_key = os.getenv("DATA_GO_KR_KEY", "").strip()
decoded_key = unquote(raw_key)

print("Raw key 앞20:", raw_key[:20])
print("Decoded key 앞20:", decoded_key[:20])

tests = [
    ("base", "https://apis.data.go.kr/1613000/RTMSDataSvcAptRent"),
    ("method", "https://apis.data.go.kr/1613000/RTMSDataSvcAptRent/getRTMSDataSvcAptRent"),
]
for label, url in tests:
    for key in [decoded_key, raw_key]:
        key_lbl = "decoded" if key == decoded_key else "raw"
        params = {
            "serviceKey": key,
            "LAWD_CD": "11650",
            "DEAL_YMD": "202312",
            "numOfRows": "3",
            "pageNo": "1",
            "_type": "json",
        }
        r = requests.get(url, params=params, timeout=15)
        print(f"[{label}/{key_lbl}] HTTP {r.status_code}: {r.text[:200]}")
        print()
