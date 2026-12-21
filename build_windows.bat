@echo off
chcp 65001 >nul
REM 윈도우에서 설치 파일 폴더 만들기 (Python 3.11 필요: https://www.python.org)
cd /d %~dp0
py -3.11 -m venv .venv || python -m venv .venv
call .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt pyinstaller
pyinstaller --noconfirm --windowed --name PhotoSorter ^
  --add-data "ui;ui" --add-data "models;models" ^
  --collect-all mediapipe --collect-all webview ^
  app.py
echo.
echo 완료! dist\PhotoSorter 폴더를 통째로 압축해서 나눠주면 돼요. 안의 PhotoSorter.exe 를 실행.
pause
