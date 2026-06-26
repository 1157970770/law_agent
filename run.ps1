# 中国刑法问答助手 - PowerShell 启动脚本
# Usage: .\run.ps1

$env:PYTHONUNBUFFERED = 1

# 自动检测 Python 环境（优先使用当前激活的 conda env）
$python = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $python) {
    $python = "D:\anaconda\envs\base_python\python.exe"
}
Write-Host "Python: $python" -ForegroundColor DarkGray

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  中国刑法 Agentic RAG 问答系统" -ForegroundColor Yellow
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if knowledge base exists (manifest or chroma_db)
$kb_ready = (Test-Path "data\kb_manifest.json") -or (Test-Path "data\chroma_db")
if (-not $kb_ready) {
    Write-Host "[!] 知识库未初始化，开始摄入数据..." -ForegroundColor Red
    & $python scripts/ingest.py --full
    if ($LASTEXITCODE -ne 0) {
        Write-Host "摄入失败，请检查错误信息" -ForegroundColor Red
        exit 1
    }
} elseif (-not (Test-Path "data\kb_manifest.json") -and (Test-Path "data\chroma_db")) {
    # Old KB without manifest — run incremental to create manifest
    Write-Host "[i] 检测到旧版知识库，创建清单文件..." -ForegroundColor Yellow
    & $python scripts/ingest.py --incremental
}

Write-Host "启动 Web 界面..." -ForegroundColor Green
Write-Host "浏览器将自动打开，如未打开请访问 http://localhost:8501" -ForegroundColor Gray
Write-Host "按 Ctrl+C 停止" -ForegroundColor Gray
Write-Host ""

& $python -m streamlit run app.py --server.port 8501
