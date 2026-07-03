# drksample3 — 미술학원 상권 분석 AI

수도권(서울·경기·인천) 행정동별 **입시 제외 종합 미술학원 점포수를 예측**하고, 입지·경쟁·기회를 지도로 분석하는 FastAPI + ML 웹앱입니다.

- **타겟**: 반경 1km 내 미술학원 수 (소상공인 P10611 ∩ KSIC P85622, 입시 제외)
- **모델**: XGBoost · LightGBM · RandomForest · ExtraTrees · Hurdle 앙상블 (5-Fold OOF)
- **성능**: 앙상블 OOF R² ≈ **0.762**, MAE ≈ 2.05 (17개 입력 피처)

## 주요 기능

- **지도 분석**: 주소 입력 → AI 예측 + 실제 미술학원 위치, 진입 기회 신호등, 유사 지점 비교
- **타겟 연령층별 시설 마커**: 유아(유치원·어린이집)·초등·중등·고등 학교를 반경/전국으로 표시
- **주변 아파트 단지 · 주택유형(빌라) 밀집** 오버레이
- **밀집·공백 지도(LISA 핫스팟)** · **전국 분포 보기**
- **데이터 현황**: 수집 파이프라인·스키마·분포 통계, 실제 학습 데이터 테이블
- **추론 마법사**: 주소/직접입력/시나리오 예측 + SHAP 근거 분석 + 피처 제거 영향

## 기술 스택

FastAPI · Uvicorn · scikit-learn · XGBoost · LightGBM · SHAP · pandas/numpy · Leaflet(지도)

데이터 출처: SGIS · KOSIS · 공공데이터포털(소상공인) · VWorld · NEIS

## 실행 방법

### 1) 환경 준비 (Python 3.10 권장)

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) API 키 설정

라이브 주소 조회(지오코딩·아파트·실시간 카운트)에는 API 키가 필요합니다.
지도의 정적 오버레이·데이터/학습 탭은 키 없이도 동작합니다.

```bash
cp .env.example .env   # 그리고 .env 에 각 키 값을 채워 넣으세요
```

### 3) (선택) 모델 재학습

학습된 모델은 Git LFS로 포함되어 있어 바로 실행 가능합니다.
직접 재학습하려면 (API 키 불필요, `data/raw/features_raw.csv` 사용):

```bash
python run_train.py     # models/ 에 5개 모델 + metrics.json 재생성
```

### 4) 서버 실행

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload --reload-dir app
# 또는 Windows: run_server.bat
```

브라우저에서 **http://localhost:8001** 접속.

## 저장소 구성

```
app/            FastAPI 앱 (main.py) + 프론트엔드 SPA (static/index.html)
src/            수집·피처엔지니어링·학습·설명(SHAP)·유사도·핫스팟·세그먼트 등
data/raw/       features_raw.csv(학습 데이터) + 경계/좌표/시장정보 캐시
models/         학습된 앙상블 모델(.pkl) + metrics.json  (Git LFS)
run_train.py    학습 실행 스크립트
run_server.bat  서버 실행 (Windows)
```

> ⚠️ Git LFS로 관리되는 대용량 파일(`*.pkl`, `data/raw/academy_poi.json`)을 받으려면
> `git lfs install` 후 `git clone` 하세요. (LFS 미설치 시 해당 파일은 포인터로만 받아집니다.)

## 라이선스 / 주의

- 개인 학습·연구용 프로젝트입니다. 공공데이터 각 출처의 이용약관을 따르세요.
- `.env`(API 키)는 저장소에 포함되지 않습니다. 각자 발급받아 설정하세요.
