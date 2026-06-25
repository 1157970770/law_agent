"""E2E test for law_agent Streamlit app using Playwright + Edge.

Usage:
    D:/anaconda/envs/new01/python.exe tests/e2e_test.py

Requires: playwright (pip install playwright), no Chromium download needed.
Prerequisite: Streamlit must be running on localhost:8501.
"""

import sys, io, time, os
from pathlib import Path
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from playwright.sync_api import sync_playwright

SCREENSHOT_DIR = Path(__file__).resolve().parent / "screenshots"


def run_e2e(question="什么是正当防卫？", timeout=180):
    PASS = []
    FAIL = []

    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

    def ss(name):
        """Save screenshot to tests/screenshots/"""
        path = str(SCREENSHOT_DIR / f"{name}.png")
        page.screenshot(path=path, full_page=True)
        print(f"  [ss] {name}")

    def check(name, ok, detail=""):
        (PASS if ok else FAIL).append(name)
        mark = "[OK]" if ok else "[!!]"
        extra = f" -- {detail}" if detail else ""
        print(f"  {mark} {name}{extra}")

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 900})

        # 1. Load
        print("1. Loading page...")
        page.goto("http://localhost:8501")
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(10000)

        body = page.inner_text("body")
        fatals = ["ImportError", "ModuleNotFoundError", "SyntaxError", "AttributeError:"]
        has_fatal = any(kw in body for kw in fatals)
        for kw in fatals:
            if kw in body:
                idx = body.find(kw)
                print(f"  FATAL '{kw}': ...{body[max(0,idx-40):idx+200]}...")
        check("No Python traceback", not has_fatal)
        check("No Streamlit error banner", page.locator('[data-testid="stError"]').count() == 0)
        if has_fatal:
            browser.close()
            return False, PASS, FAIL

        # 2. UI
        print("2. Checking UI elements...")
        check("Header", page.locator(".app-header").count() > 0)
        check("Sidebar", page.locator('[data-testid="stSidebar"]').count() > 0)
        check("Chat input", page.locator('[data-testid="stChatInput"]').count() > 0)
        check("New Chat button", page.locator('button:has-text("新对话")').count() > 0)
        ss("01_page_loaded")

        # 3. Ask
        print("3. Asking question...")
        textarea = page.locator('[data-testid="stChatInput"] textarea')
        textarea.fill(question)
        page.wait_for_timeout(300)
        textarea.press("Enter")
        ss("02_question_submitted")

        # 4. Wait
        print("4. Waiting for streaming answer...")
        start = time.time()
        answered = False
        while time.time() - start < timeout:
            page.wait_for_timeout(3000)
            body = page.inner_text("body")
            if "查询失败" in body or "出错了" in body:
                idx = body.find("查询失败") if "查询失败" in body else body.find("出错了")
                print(f"  ERROR: {body[idx:idx+500]}")
                break
            if "参考来源" in body:
                page.wait_for_timeout(3000)
                if body == page.inner_text("body"):
                    answered = True
                    print(f"  Done in {time.time()-start:.0f}s")
                    break
            elapsed = time.time() - start
            if elapsed % 20 < 3:
                print(f"  ... {elapsed:.0f}s ...")
        check("Answer completed", answered, f"{time.time()-start:.0f}s")

        # 5. Content
        print("5. Verifying answer content...")
        body = page.inner_text("body")
        check("Answer not empty", len(body) > 200)
        check("Has timing label", "s" in body)
        # Check for article citation pattern
        has_article = "第" in body and "条" in body
        check("Article citation (第X条)", has_article)

        # 6. Features
        print("6. Verifying features...")
        check("Sources expander", "参考来源" in body)
        check("Feedback widget", page.locator('[data-testid="stFeedback"]').count() > 0)

        # Copy button (inside iframes from components.html)
        copy_found = False
        for frame in page.frames:
            try:
                if frame.locator("button:has-text('复制')").count() > 0:
                    copy_found = True
                    break
            except Exception:
                pass
        check("Copy button", copy_found)

        # Suggestion chips
        page.wait_for_timeout(5000)
        body = page.inner_text("body")
        has_suggestions = "可能感兴趣" in body
        check("Suggestion chips", has_suggestions)
        ss("03_answer_complete")

        browser.close()

    total = len(PASS) + len(FAIL)
    all_pass = len(FAIL) == 0
    print(f"\n{'='*60}")
    print(f"Result: {len(PASS)}/{total} passed")
    if FAIL:
        print(f"Failed: {FAIL}")
    else:
        print("ALL CHECKS PASSED")
    return all_pass, PASS, FAIL


if __name__ == "__main__":
    import sys
    question = sys.argv[1] if len(sys.argv) > 1 else "什么是正当防卫？"
    ok, _, _ = run_e2e(question)
    sys.exit(0 if ok else 1)
