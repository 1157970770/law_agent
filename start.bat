@echo off
title 刑法问答 Law Agent
cd /d "%~dp0"

echo ========================================
echo   刑法问答 Law Agent
echo ========================================
echo.
echo Redis 将在首次查询时自动启动
echo Streamlit 启动中...
echo.
echo 浏览器打开 http://localhost:8501
echo 按 Ctrl+C 退出
echo ========================================
echo.

D:\anaconda\envs\new01\Scripts\streamlit.exe run app.py --server.headless true

pause
