@echo off
cd /d "%~dp0"
start "" http://localhost:8003/
py -3.12 -m http.server 8003 --bind 127.0.0.1
pause
