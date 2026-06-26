# law_agent — 中文刑法 Agentic RAG 问答系统

## 项目简介

基于 LangGraph + ChromaDB + DeepSeek 的中国刑法智能问答系统。
- **Stack:** Python 3.12, Streamlit, LangChain 1.3+, LangGraph, ChromaDB, sentence-transformers, PyTorch CPU
- **架构:** Agentic RAG — 输入守卫 → 领域分类 → 问题路由 → 混合检索 (Dense + BM25) → Cross-Encoder 重排序 → 自省生成
- **数据:** 178 部中国法律文本 + CAIL2018 刑事案件判例数据库

## 环境

```bash
# 固定环境
Python:   D:/anaconda/envs/base_python/python.exe    (Python 3.12.13)
pip:      D:/anaconda/envs/base_python/Scripts/pip.exe
Streamlit: D:/anaconda/envs/base_python/Scripts/streamlit.exe

# 禁止使用的环境
# ❌ py310env (Python 3.10 — 太旧，依赖不全)
# ❌ new01 (Python 3.14 — 太新，PyTorch OpenMP 崩溃)
```

安装依赖：
```bash
D:/anaconda/envs/base_python/Scripts/pip.exe install -r requirements.txt
```

## 编码规范

### 必须遵守
- **类型注解:** 所有函数参数和返回值必须有 type hint
- **文档字符串:** 公开函数用 Google style docstring (Args/Returns/Raises)
- **日志:** 用 `logging` 模块，禁止 `print()` 调试
- **错误处理:** 不使用裸 `except:`，至少捕获 `Exception`
- **命名:** 类 PascalCase，函数/变量 snake_case，私有前缀 `_`

### 禁止
- 不自动 `git commit` 或 `git push`，除非明确要求
- 不修改 `.env`、密钥、token、CI/CD 配置，除非先询问
- 不执行 `git push --force`、`git rebase`、`git reset --hard`
- 不使用 `py310env` 或 `new01` 环境
- 写完代码只靠 `curl` 或 `import` 验证 — 必须用 Playwright E2E 测试

## 自动化流程（Superpowers 方式）

本项目遵循 **Process over Prompt** 原则，通过 Hooks + Skills 实现自动化三层：

### 第一层：自动化编码
- **保存即检查:** 每次 Write/Edit Python 文件后，Hook 自动运行 `py_compile` 语法检查
- **提交前测试:** `git commit` 前自动跑 `pytest tests/unit/`
- **代码审查:** 功能完成后运行 `/code-review` 检查正确性
- **代码优化:** 运行 `/simplify` 自动重构重复/复杂代码

### 第二层：自动化测试
- **TDD 先行:** 写实现代码前先写测试（红 → 绿 → 重构）
- **集成验证:** 修改管道逻辑后运行 `/verify` 启动应用验证
- **E2E 完整验证:** 用 Playwright + Edge 执行 15 项 UI 检查清单

### 第三层：自动化调优
- `/code-review` 发现正确性问题
- `/simplify` 消除重复代码和性能瓶颈
- `/security-review` 检查安全漏洞
- 定期 `pip list --outdated` 检查依赖更新

## Skills 速查

| Skill | 触发场景 | 命令 |
|-------|----------|------|
| 代码审查 | 功能完成后 | `/code-review` |
| 代码简化 | 发现重复/复杂代码 | `/simplify` |
| 验证改动 | 修改核心逻辑后 | `/verify` |
| 安全审查 | 大版本发布前 | `/security-review` |
| Git 提交 | 准备提交时 | `/git-commit` |
| 启动应用 | 需要看效果 | `/run` |
| E2E 测试 | 改 UI 后 | Playwright 手动执行 |
| 定时检查 | 后台持续监控 | `/loop 30m /run` |

## 测试规范

```
tests/
├── unit/           # pytest 单元测试（修改核心逻辑后必跑）
├── integration/    # 集成测试（改管道/DB 后跑）
└── e2e/            # Playwright E2E（改 UI/流程后跑）
```

### 运行测试
```bash
# 单元测试
D:/anaconda/envs/base_python/python.exe -m pytest tests/unit/ -x --tb=short

# E2E 测试（需要先启动 Streamlit）
D:/anaconda/envs/base_python/python.exe tests/e2e_test.py "正当防卫怎么认定"
```

### E2E 15 项验证清单
参考 Memory: [[e2e-testing]]

## 常用命令

```bash
# 启动 Web 界面
D:/anaconda/envs/base_python/Scripts/streamlit.exe run app.py --server.port 8501

# 知识库摄入
D:/anaconda/envs/base_python/python.exe scripts/ingest.py --full

# 增量更新
D:/anaconda/envs/base_python/python.exe scripts/ingest.py --incremental

# 导入判例数据
D:/anaconda/envs/base_python/python.exe scripts/import_cases.py --size 5000

# CLI 问答
D:/anaconda/envs/base_python/python.exe ask.py "盗窃罪一般怎么判"
```
