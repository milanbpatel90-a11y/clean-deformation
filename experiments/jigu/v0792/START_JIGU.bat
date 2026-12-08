@echo off
cd /d "%~dp0"
echo Open http://localhost:8000/ in Chrome. Keep this window open.
py -3.12 -m http.server 8000 --bind 127.0.0.1
pause
