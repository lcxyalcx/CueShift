@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not defined UV_PROJECT_ENVIRONMENT set "UV_PROJECT_ENVIRONMENT=%USERPROFILE%\.venvs\cueshift"
uv run --locked python pair.py %*
exit /b %errorlevel%
