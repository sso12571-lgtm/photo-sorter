#!/bin/bash
# 맥에서 개발/테스트용 실행 (더블클릭)
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "처음 실행: 필요한 것 설치 중 (몇 분 걸려요)"
  python3 -m venv .venv && ./.venv/bin/pip install -q --upgrade pip && ./.venv/bin/pip install -q -r requirements.txt
fi
./.venv/bin/python app.py
