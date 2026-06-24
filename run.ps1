# 中国刑法问答助手 - PowerShell 启动脚本
# Usage: .\run.ps1

$env:PYTHONUNBUFFERED = 1

# 自动检测 Python 环境（优先使用当前激活的 conda env）
$python = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $python) {
    $python = "D:\anaconda\envs\new01\python.exe"
}
Write-Host "Python: $python" -ForegroundColor DarkGray

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  中国刑法 Agentic RAG 问答系统" -ForegroundColor Yellow
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if data exists
if (-not (Test-Path "data\chroma_db")) {
    Write-Host "[!] 向量库不存在，开始摄入数据..." -ForegroundColor Red
    & $python scripts/ingest.py
    if ($LASTEXITCODE -ne 0) {
        Write-Host "摄入失败，请检查错误信息" -ForegroundColor Red
        exit 1
    }
}

Write-Host "启动 Web 界面..." -ForegroundColor Green
Write-Host "浏览器将自动打开，如未打开请访问 http://localhost:8501" -ForegroundColor Gray
Write-Host "按 Ctrl+C 停止" -ForegroundColor Gray
Write-Host ""

& $python -m streamlit run app.py --server.port 8501
