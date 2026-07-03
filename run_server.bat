@echo off
rem app/ 폴더만 감시 — src/ 수정해도 서버 재시작 안 됨
rem drksample3 (v3) — 원본 drksample2(:8000)와 동시 실행 위해 8001 사용
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload --reload-dir app
