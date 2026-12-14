@echo off
cd /d "%~dp0"
echo Open http://localhost:8004/ in your browser
py -3.12 -m http.server 8004 --bind 127.0.0.1
pause
