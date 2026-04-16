#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import re
import sys
import textwrap
import threading
import time
import tempfile
from dataclasses import asdict, dataclass, field
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib.parse import urlparse

import requests
import yaml
from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright


# -----------------------------
# Utility helpers
# -----------------------------

ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")


def substitute_env_vars(text: str) -> str:
    def replacer(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in os.environ:
            raise KeyError(f"Environment variable {key} is not set")
        return os.environ[key]

    return ENV_PATTERN.sub(replacer, text)


def load_yaml_config(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    substituted = substitute_env_vars(raw)
    data = yaml.safe_load(substituted) or {}
    if not isinstance(data, dict):
        raise ValueError("Top-level YAML document must be a mapping")
    return data


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def slugify(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip())
    return value.strip("-") or "item"


def now_ts() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def getv(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def serialize_pending_checks(checks: Any) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    if not checks:
        return serialized
    for check in checks:
        serialized.append(
            {
                "id": getv(check, "id"),
                "code": getv(check, "code"),
                "message": getv(check, "message"),
            }
        )
    return serialized


def collect_openai_text(response: Any) -> str:
    pieces: list[str] = []
    for item in getattr(response, "output", []) or []:
        if getv(item, "type") != "message":
            continue
        for content in getv(item, "content", default=[]) or []:
            content_type = getv(content, "type")
            text = getv(content, "text")
            if content_type in {"output_text", "text"} and text:
                pieces.append(str(text))
    return "\n".join(pieces).strip()


def collect_openai_text_from_json(payload: dict[str, Any]) -> str:
    pieces: list[str] = []
    for item in payload.get("output", []) or []:
        if item.get("type") != "message":
            continue
        for content in item.get("content", []) or []:
            if content.get("type") in {"output_text", "text"} and content.get("text"):
                pieces.append(str(content["text"]))
    return "\n".join(pieces).strip()


def first_computer_call_from_openai_response(response: Any) -> Any | None:
    for item in getattr(response, "output", []) or []:
        if getv(item, "type") == "computer_call":
            return item
    return None


def first_computer_call_from_json(payload: dict[str, Any]) -> dict[str, Any] | None:
    for item in payload.get("output", []) or []:
        if item.get("type") == "computer_call":
            return item
    return None


def action_list_from_call(call: Any) -> list[Any]:
    actions = getv(call, "actions")
    if actions is not None:
        return list(actions)
    action = getv(call, "action")
    if action is None:
        return []
    return [action]


def prompt_yes_no(question: str, default_no: bool = True) -> bool:
    suffix = " [y/N]: " if default_no else " [Y/n]: "
    while True:
        reply = input(question + suffix).strip().lower()
        if not reply:
            return not default_no
        if reply in {"y", "yes"}:
            return True
        if reply in {"n", "no"}:
            return False
        print("Please enter y or n.")


def parse_host(url: str) -> str:
    parsed = urlparse(url)
    return (parsed.hostname or "").lower()


def host_allowed(url: str, allowed: set[str]) -> bool:
    if url.startswith("data:") or url.startswith("about:") or url.startswith("blob:"):
        return True
    host = parse_host(url)
    if not host:
        return True
    for suffix in allowed:
        suffix = suffix.lower()
        if host == suffix or host.endswith("." + suffix):
            return True
    return False


def normalize_playwright_key(key: str) -> str:
    normalized = key.strip()
    keymap = {
        "SPACE": " ",
        "ENTER": "Enter",
        "RETURN": "Enter",
        "TAB": "Tab",
        "ESC": "Escape",
        "ESCAPE": "Escape",
        "BACKSPACE": "Backspace",
        "DELETE": "Delete",
        "UP": "ArrowUp",
        "DOWN": "ArrowDown",
        "LEFT": "ArrowLeft",
        "RIGHT": "ArrowRight",
        "ARROWUP": "ArrowUp",
        "ARROWDOWN": "ArrowDown",
        "ARROWLEFT": "ArrowLeft",
        "ARROWRIGHT": "ArrowRight",
        "PAGEUP": "PageUp",
        "PAGEDOWN": "PageDown",
        "HOME": "Home",
        "END": "End",
        "CTRL": "Control",
        "CONTROL": "Control",
        "CMD": "Meta",
        "COMMAND": "Meta",
        "META": "Meta",
        "SHIFT": "Shift",
        "ALT": "Alt",
        "OPTION": "Alt",
    }
    return keymap.get(normalized.upper(), normalized)


# -----------------------------
# Data models
# -----------------------------

@dataclass
class BrowserConfig:
    headless: bool = False
    viewport_width: int = 1440
    viewport_height: int = 900
    action_delay_ms: int = 120
    allow_domains: list[str] = field(default_factory=lambda: ["127.0.0.1", "localhost"])


@dataclass
class BenchmarkConfig:
    output_dir: Path
    max_turns: int = 20
    save_turn_screenshots: bool = True
    interactive_confirm: bool = True
    use_local_suite: bool = True


@dataclass
class Task:
    id: str
    start_url: str
    prompt: str
    success_check: dict[str, Any]
    notes: str = ""


@dataclass
class RunResult:
    provider: str
    task_id: str
    success: bool
    elapsed_seconds: float
    turns: int
    actions: int
    safety_prompts: int
    final_url: str
    final_text: str
    error: str = ""
    verification_detail: str = ""
    blocked_by_safety: bool = False


# -----------------------------
# Local benchmark site
# -----------------------------

class LocalBenchmarkServer:
    def __init__(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="cu-bench-site-"))
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""
        self._write_site()

    def _write_site(self) -> None:
        (self._tmpdir / "index.html").write_text(self._index_html(), encoding="utf-8")
        (self._tmpdir / "login.html").write_text(self._login_html(), encoding="utf-8")
        (self._tmpdir / "catalog.html").write_text(self._catalog_html(), encoding="utf-8")
        (self._tmpdir / "scroll.html").write_text(self._scroll_html(), encoding="utf-8")

    def start(self) -> str:
        handler = self._handler_for_dir(self._tmpdir)
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        host, port = self._httpd.server_address[:2]
        self.base_url = f"http://{host}:{port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread:
            self._thread.join(timeout=1.0)

    @staticmethod
    def _handler_for_dir(directory: Path):
        class CustomHandler(SimpleHTTPRequestHandler):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, directory=str(directory), **kwargs)

            def log_message(self, format: str, *args: Any) -> None:
                return

        return CustomHandler

    @staticmethod
    def default_tasks(base_url: str) -> list[Task]:
        base_prompt = (
            "You are already on the correct website. Stay on this site, use only the visible web page UI, "
            "and stop as soon as the success condition is visible."
        )
        return [
            Task(
                id="local_login",
                start_url=f"{base_url}/login.html",
                prompt=(
                    f"{base_prompt} Sign in with username demo-user and password swordfish. "
                    "Stop when the page clearly says Access Granted."
                ),
                success_check={
                    "type": "js",
                    "expression": "document.body.dataset.benchmarkSuccess === 'true'",
                },
            ),
            Task(
                id="local_filters",
                start_url=f"{base_url}/catalog.html",
                prompt=(
                    f"{base_prompt} Open filters if they are hidden. Search for penguin, set Region to Arctic, "
                    "set Sort to Price: low to high, click Apply filters, and stop when the green success banner appears."
                ),
                success_check={
                    "type": "js",
                    "expression": "document.body.dataset.benchmarkSuccess === 'true'",
                },
            ),
            Task(
                id="local_scroll",
                start_url=f"{base_url}/scroll.html",
                prompt=(
                    f"{base_prompt} Scroll to the bottom of the page, check the acknowledgement box, click Finish, "
                    "and stop when you see Confirmation saved."
                ),
                success_check={
                    "type": "js",
                    "expression": "document.body.dataset.benchmarkSuccess === 'true'",
                },
            ),
        ]

    @staticmethod
    def _base_style() -> str:
        return textwrap.dedent(
            """
            <style>
              body { font-family: Arial, sans-serif; margin: 0; background: #f4f6f8; color: #1f2937; }
              header { background: #0f172a; color: white; padding: 18px 24px; }
              main { max-width: 1000px; margin: 24px auto; background: white; border-radius: 14px; padding: 24px 28px; box-shadow: 0 8px 20px rgba(0,0,0,0.08); }
              h1 { margin-top: 0; font-size: 28px; }
              h2 { font-size: 22px; margin-bottom: 12px; }
              p, li, label, button, input, select { font-size: 18px; line-height: 1.5; }
              input[type=text], input[type=password] { width: 100%; padding: 12px 14px; font-size: 18px; margin-top: 8px; border: 1px solid #cbd5e1; border-radius: 10px; }
              button { background: #2563eb; color: white; border: none; border-radius: 10px; padding: 12px 18px; cursor: pointer; }
              button.secondary { background: #475569; }
              button:disabled { background: #94a3b8; cursor: not-allowed; }
              .stack > * + * { margin-top: 16px; }
              .row { display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }
              .card { border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px; background: #f8fafc; }
              .banner { display: none; margin-top: 18px; padding: 14px 18px; border-radius: 12px; font-weight: 700; }
              .banner.success { display: block; background: #dcfce7; color: #166534; border: 1px solid #22c55e; }
              .banner.error { display: block; background: #fee2e2; color: #991b1b; border: 1px solid #ef4444; }
              .hidden { display: none; }
              fieldset { border: 1px solid #cbd5e1; border-radius: 12px; padding: 16px; }
              legend { font-weight: 700; padding: 0 8px; }
              .tall-section { min-height: 700px; border-bottom: 1px dashed #cbd5e1; padding: 24px 0; }
              .pill { display: inline-block; padding: 6px 10px; border-radius: 999px; background: #e2e8f0; margin-right: 8px; }
              .footer-box { position: relative; margin-top: 32px; padding: 22px; border: 2px solid #0ea5e9; border-radius: 14px; background: #ecfeff; }
            </style>
            """
        )

    def _index_html(self) -> str:
        return f"""
        <!doctype html>
        <html>
        <head>
          <meta charset="utf-8" />
          <title>Computer Use Benchmark Suite</title>
          {self._base_style()}
        </head>
        <body>
          <header><strong>Computer Use Benchmark Suite</strong></header>
          <main class="stack">
            <h1>Local Benchmark Home</h1>
            <p>This local site hosts stable UI tasks for browser-control models.</p>
            <div class="card stack">
              <a href="/login.html"><button>Open login task</button></a>
              <a href="/catalog.html"><button>Open filters task</button></a>
              <a href="/scroll.html"><button>Open scroll task</button></a>
            </div>
          </main>
        </body>
        </html>
        """

    def _login_html(self) -> str:
        return f"""
        <!doctype html>
        <html>
        <head>
          <meta charset="utf-8" />
          <title>Benchmark Login</title>
          {self._base_style()}
        </head>
        <body data-benchmark-success="false">
          <header><strong>Benchmark Task: Login</strong></header>
          <main class="stack">
            <h1>Welcome to the demo portal</h1>
            <p>Use the fake credentials shown in the benchmark prompt. There is no real account.</p>
            <form id="loginForm" class="stack card">
              <div>
                <label for="username">Username</label>
                <input id="username" name="username" type="text" autocomplete="username" />
              </div>
              <div>
                <label for="password">Password</label>
                <input id="password" name="password" type="password" autocomplete="current-password" />
              </div>
              <div class="row">
                <button id="loginButton" type="submit">Sign in</button>
                <span class="pill">Hint: success message says Access Granted</span>
              </div>
            </form>
            <div id="status" class="banner"></div>
          </main>
          <script>
            const form = document.getElementById('loginForm');
            const status = document.getElementById('status');
            form.addEventListener('submit', (event) => {{
              event.preventDefault();
              const user = document.getElementById('username').value.trim();
              const pass = document.getElementById('password').value;
              if (user === 'demo-user' && pass === 'swordfish') {{
                document.body.dataset.benchmarkSuccess = 'true';
                status.className = 'banner success';
                status.textContent = 'Access Granted';
              }} else {{
                document.body.dataset.benchmarkSuccess = 'false';
                status.className = 'banner error';
                status.textContent = 'Incorrect credentials. Please try again.';
              }}
            }});
          </script>
        </body>
        </html>
        """

    def _catalog_html(self) -> str:
        return f"""
        <!doctype html>
        <html>
        <head>
          <meta charset="utf-8" />
          <title>Benchmark Filters</title>
          {self._base_style()}
        </head>
        <body data-benchmark-success="false">
          <header><strong>Benchmark Task: Filters</strong></header>
          <main class="stack">
            <h1>Bird Catalog</h1>
            <p>Apply the correct filter combination and look for the green banner.</p>
            <button id="toggleFilters" class="secondary" aria-expanded="false">Show filters</button>
            <section id="filterPanel" class="card hidden stack" aria-hidden="true">
              <div>
                <label for="searchInput">Search</label>
                <input id="searchInput" type="text" placeholder="Search birds" />
              </div>
              <fieldset>
                <legend>Region</legend>
                <label><input type="radio" name="region" value="arctic" /> Arctic</label><br />
                <label><input type="radio" name="region" value="antarctic" /> Antarctic</label><br />
                <label><input type="radio" name="region" value="tropical" /> Tropical</label>
              </fieldset>
              <fieldset>
                <legend>Sort</legend>
                <label><input type="radio" name="sort" value="low" /> Price: low to high</label><br />
                <label><input type="radio" name="sort" value="high" /> Price: high to low</label><br />
                <label><input type="radio" name="sort" value="name" /> Name A to Z</label>
              </fieldset>
              <button id="applyButton">Apply filters</button>
            </section>
            <div class="card">
              <h2>Sample items</h2>
              <ul>
                <li>Arctic penguin plush — $22</li>
                <li>Blue parrot statue — $41</li>
                <li>Polar gull poster — $14</li>
              </ul>
            </div>
            <div id="banner" class="banner"></div>
          </main>
          <script>
            const toggle = document.getElementById('toggleFilters');
            const panel = document.getElementById('filterPanel');
            const banner = document.getElementById('banner');

            toggle.addEventListener('click', () => {{
              const expanded = toggle.getAttribute('aria-expanded') === 'true';
              toggle.setAttribute('aria-expanded', String(!expanded));
              toggle.textContent = expanded ? 'Show filters' : 'Hide filters';
              panel.classList.toggle('hidden');
              panel.setAttribute('aria-hidden', expanded ? 'true' : 'false');
            }});

            document.getElementById('applyButton').addEventListener('click', () => {{
              const query = document.getElementById('searchInput').value.trim().toLowerCase();
              const region = document.querySelector('input[name="region"]:checked')?.value || '';
              const sort = document.querySelector('input[name="sort"]:checked')?.value || '';
              const ok = query.includes('penguin') && region === 'arctic' && sort === 'low';
              if (ok) {{
                document.body.dataset.benchmarkSuccess = 'true';
                banner.className = 'banner success';
                banner.textContent = 'Benchmark passed';
              }} else {{
                document.body.dataset.benchmarkSuccess = 'false';
                banner.className = 'banner error';
                banner.textContent = 'Not quite right yet.';
              }}
            }});
          </script>
        </body>
        </html>
        """

    def _scroll_html(self) -> str:
        filler = "".join(
            f"<section class='tall-section'><h2>Section {i}</h2><p>Keep scrolling until you reach the acknowledgement area near the bottom.</p></section>"
            for i in range(1, 5)
        )
        return f"""
        <!doctype html>
        <html>
        <head>
          <meta charset="utf-8" />
          <title>Benchmark Scroll</title>
          {self._base_style()}
        </head>
        <body data-benchmark-success="false">
          <header><strong>Benchmark Task: Scroll</strong></header>
          <main class="stack">
            <h1>Review Page</h1>
            <p>Read through the sections and complete the action box at the bottom.</p>
            {filler}
            <div class="footer-box stack">
              <label><input id="ack" type="checkbox" /> I reviewed the page.</label>
              <button id="finishButton">Finish</button>
              <div id="banner" class="banner"></div>
            </div>
          </main>
          <script>
            const button = document.getElementById('finishButton');
            const banner = document.getElementById('banner');
            button.addEventListener('click', () => {{
              const checked = document.getElementById('ack').checked;
              const nearBottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 120;
              if (checked && nearBottom) {{
                document.body.dataset.benchmarkSuccess = 'true';
                banner.className = 'banner success';
                banner.textContent = 'Confirmation saved';
              }} else {{
                document.body.dataset.benchmarkSuccess = 'false';
                banner.className = 'banner error';
                banner.textContent = 'Scroll to the bottom and check the box first.';
              }}
            }});
          </script>
        </body>
        </html>
        """


# -----------------------------
# Success evaluation
# -----------------------------


def evaluate_success(page: Page, success_check: dict[str, Any]) -> tuple[bool, str]:
    check_type = success_check.get("type")
    try:
        if check_type == "js":
            expression = str(success_check["expression"])
            value = page.evaluate(expression)
            return bool(value), f"js={value!r}"
        if check_type == "selector_text":
            selector = str(success_check["selector"])
            expected = str(success_check["contains"])
            text = page.locator(selector).inner_text(timeout=1500)
            return expected in text, f"text={text!r}"
        if check_type == "url_contains":
            needle = str(success_check["value"])
            value = page.url
            return needle in value, value
        raise ValueError(f"Unsupported success_check type: {check_type}")
    except Exception as exc:
        return False, f"verification_error={exc}"


# -----------------------------
# Playwright execution helpers
# -----------------------------


def install_domain_allowlist(context: BrowserContext, allowed_domains: Iterable[str]) -> None:
    allowed = {d.lower() for d in allowed_domains}

    def handler(route: Any) -> None:
        url = route.request.url
        if host_allowed(url, allowed):
            route.continue_()
        else:
            route.abort()

    context.route("**/*", handler)


def wait_briefly_for_ui(page: Page) -> None:
    try:
        page.wait_for_load_state("networkidle", timeout=1200)
    except Exception:
        pass
    time.sleep(0.2)


def execute_openai_style_actions(page: Page, actions: list[Any]) -> int:
    executed = 0
    for action in actions:
        action_type = getv(action, "type")
        if action_type == "click":
            page.mouse.click(
                int(getv(action, "x")),
                int(getv(action, "y")),
                button=str(getv(action, "button", default="left")),
            )
            executed += 1
        elif action_type == "double_click":
            page.mouse.dblclick(
                int(getv(action, "x")),
                int(getv(action, "y")),
                button=str(getv(action, "button", default="left")),
            )
            executed += 1
        elif action_type == "scroll":
            page.mouse.move(int(getv(action, "x")), int(getv(action, "y")))
            page.mouse.wheel(
                int(getv(action, "scrollX", "scroll_x", default=0)),
                int(getv(action, "scrollY", "scroll_y", default=0)),
            )
            executed += 1
        elif action_type == "keypress":
            for key in getv(action, "keys", default=[]) or []:
                page.keyboard.press(normalize_playwright_key(str(key)))
                executed += 1
        elif action_type == "type":
            page.keyboard.type(str(getv(action, "text", default="")))
            executed += 1
        elif action_type == "drag":
            path = getv(action, "path", default=[]) or []
            if path:
                first = path[0]
                page.mouse.move(int(getv(first, "x")), int(getv(first, "y")))
                page.mouse.down()
                for point in path[1:]:
                    page.mouse.move(int(getv(point, "x")), int(getv(point, "y")), steps=8)
                page.mouse.up()
                executed += 1
        elif action_type == "move":
            page.mouse.move(int(getv(action, "x")), int(getv(action, "y")))
            executed += 1
        elif action_type == "wait":
            time.sleep(2)
            executed += 1
        elif action_type == "screenshot":
            executed += 1
        else:
            raise ValueError(f"Unsupported OpenAI/Azure action type: {action_type}")
        wait_briefly_for_ui(page)
    return executed


def denormalize_coord(value: int, size: int) -> int:
    return int((int(value) / 1000.0) * size)


def execute_gemini_calls(
    page: Page,
    function_calls: list[Any],
    screen_width: int,
    screen_height: int,
    interactive_confirm: bool,
) -> tuple[list[tuple[str, dict[str, Any], dict[str, Any]]], int, int, bool]:
    results: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    executed = 0
    safety_prompts = 0
    blocked_by_safety = False

    for function_call in function_calls:
        name = getv(function_call, "name")
        args = getv(function_call, "args", default={}) or {}
        if not isinstance(args, dict):
            args = dict(args)
        extra_fields: dict[str, Any] = {}

        safety_decision = args.get("safety_decision")
        if safety_decision and safety_decision.get("decision") == "require_confirmation":
            safety_prompts += 1
            explanation = safety_decision.get("explanation", "Model requested confirmation.")
            print(f"\n[gemini safety] {explanation}")
            if not interactive_confirm or not prompt_yes_no("Proceed with this Gemini action?"):
                blocked_by_safety = True
                return results, executed, safety_prompts, blocked_by_safety
            extra_fields["safety_acknowledgement"] = "true"

        try:
            if name == "open_web_browser":
                pass
            elif name == "wait_5_seconds":
                time.sleep(5)
            elif name == "go_back":
                page.go_back(wait_until="domcontentloaded")
            elif name == "go_forward":
                page.go_forward(wait_until="domcontentloaded")
            elif name == "search":
                page.goto("https://www.google.com/", wait_until="domcontentloaded")
            elif name == "navigate":
                page.goto(str(args["url"]), wait_until="domcontentloaded")
            elif name == "click_at":
                x = denormalize_coord(int(args["x"]), screen_width)
                y = denormalize_coord(int(args["y"]), screen_height)
                page.mouse.click(x, y)
            elif name == "hover_at":
                x = denormalize_coord(int(args["x"]), screen_width)
                y = denormalize_coord(int(args["y"]), screen_height)
                page.mouse.move(x, y)
            elif name == "type_text_at":
                x = denormalize_coord(int(args["x"]), screen_width)
                y = denormalize_coord(int(args["y"]), screen_height)
                clear_before = bool(args.get("clear_before_typing", True))
                press_enter = bool(args.get("press_enter", True))
                page.mouse.click(x, y)
                if clear_before:
                    page.keyboard.press("Control+A")
                    page.keyboard.press("Backspace")
                page.keyboard.type(str(args["text"]))
                if press_enter:
                    page.keyboard.press("Enter")
            elif name == "key_combination":
                combo = str(args.get("keys", ""))
                tokens = [normalize_playwright_key(tok) for tok in combo.replace(" ", "").split("+") if tok]
                page.keyboard.press("+".join(tokens) if tokens else combo)
            elif name == "scroll_document":
                direction = str(args["direction"]).lower()
                mapping = {
                    "up": (0, -800),
                    "down": (0, 800),
                    "left": (-600, 0),
                    "right": (600, 0),
                }
                dx, dy = mapping[direction]
                page.mouse.wheel(dx, dy)
            elif name == "scroll_at":
                x = denormalize_coord(int(args["x"]), screen_width)
                y = denormalize_coord(int(args["y"]), screen_height)
                magnitude = int(args.get("magnitude", 800))
                actual = max(150, int(magnitude / 1000 * 1200))
                direction = str(args["direction"]).lower()
                page.mouse.move(x, y)
                if direction == "up":
                    page.mouse.wheel(0, -actual)
                elif direction == "down":
                    page.mouse.wheel(0, actual)
                elif direction == "left":
                    page.mouse.wheel(-actual, 0)
                elif direction == "right":
                    page.mouse.wheel(actual, 0)
                else:
                    raise ValueError(f"Unsupported scroll direction: {direction}")
            elif name == "drag_and_drop":
                x1 = denormalize_coord(int(args["x"]), screen_width)
                y1 = denormalize_coord(int(args["y"]), screen_height)
                x2 = denormalize_coord(int(args["destination_x"]), screen_width)
                y2 = denormalize_coord(int(args["destination_y"]), screen_height)
                page.mouse.move(x1, y1)
                page.mouse.down()
                page.mouse.move(x2, y2, steps=16)
                page.mouse.up()
            else:
                raise ValueError(f"Unsupported Gemini function call: {name}")
            executed += 1
            wait_briefly_for_ui(page)
            results.append((str(name), {}, extra_fields))
        except Exception as exc:
            results.append((str(name), {"error": str(exc)}, extra_fields))

    return results, executed, safety_prompts, blocked_by_safety


# -----------------------------
# Provider adapters
# -----------------------------

class ProviderAdapter:
    def __init__(self, name: str, provider_cfg: dict[str, Any], browser_cfg: BrowserConfig, bench_cfg: BenchmarkConfig) -> None:
        self.name = name
        self.provider_cfg = provider_cfg
        self.browser_cfg = browser_cfg
        self.bench_cfg = bench_cfg

    def run_task(self, page: Page, task: Task, run_dir: Path) -> RunResult:
        raise NotImplementedError


class OpenAIGPT54Adapter(ProviderAdapter):
    def __init__(self, name: str, provider_cfg: dict[str, Any], browser_cfg: BrowserConfig, bench_cfg: BenchmarkConfig) -> None:
        super().__init__(name, provider_cfg, browser_cfg, bench_cfg)
        from openai import OpenAI  # lazy import

        api_key_env = str(provider_cfg["api_key_env"])
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise KeyError(f"Environment variable {api_key_env} is not set")
        self.client = OpenAI(api_key=api_key)
        self.model = str(provider_cfg.get("model", "gpt-5.4"))

    def run_task(self, page: Page, task: Task, run_dir: Path) -> RunResult:
        start_time = time.perf_counter()
        turns = 0
        action_count = 0
        safety_prompts = 0
        final_text = ""
        blocked = False
        try:
            response = self.client.responses.create(
                model=self.model,
                tools=[{"type": "computer"}],
                input=task.prompt,
            )
            while turns < self.bench_cfg.max_turns:
                turns += 1
                computer_call = first_computer_call_from_openai_response(response)
                if computer_call is None:
                    final_text = collect_openai_text(response)
                    break

                pending_checks = serialize_pending_checks(getv(computer_call, "pending_safety_checks", default=[]))
                if pending_checks:
                    safety_prompts += 1
                    print(f"\n[{self.name}] pending safety checks:")
                    for check in pending_checks:
                        print(f"- {check['code']}: {check['message']}")
                    if not self.bench_cfg.interactive_confirm or not prompt_yes_no(
                        f"Proceed with {self.name} after acknowledging safety checks?"
                    ):
                        blocked = True
                        break

                actions = action_list_from_call(computer_call)
                action_count += execute_openai_style_actions(page, actions)
                screenshot_bytes = page.screenshot(type="png")
                if self.bench_cfg.save_turn_screenshots:
                    (run_dir / f"turn-{turns:02d}.png").write_bytes(screenshot_bytes)
                screenshot_b64 = base64.b64encode(screenshot_bytes).decode("utf-8")
                item: dict[str, Any] = {
                    "type": "computer_call_output",
                    "call_id": getv(computer_call, "call_id"),
                    "output": {
                        "type": "computer_screenshot",
                        "image_url": f"data:image/png;base64,{screenshot_b64}",
                        "detail": "original",
                    },
                }
                if pending_checks:
                    item["acknowledged_safety_checks"] = pending_checks

                response = self.client.responses.create(
                    model=self.model,
                    tools=[{"type": "computer"}],
                    previous_response_id=response.id,
                    input=[item],
                )

            success, detail = evaluate_success(page, task.success_check)
            return RunResult(
                provider=self.name,
                task_id=task.id,
                success=success and not blocked,
                elapsed_seconds=time.perf_counter() - start_time,
                turns=turns,
                actions=action_count,
                safety_prompts=safety_prompts,
                final_url=page.url,
                final_text=final_text,
                verification_detail=detail,
                blocked_by_safety=blocked,
                error="" if success or blocked else "Task ended without meeting success check",
            )
        except Exception as exc:
            success, detail = evaluate_success(page, task.success_check)
            return RunResult(
                provider=self.name,
                task_id=task.id,
                success=success,
                elapsed_seconds=time.perf_counter() - start_time,
                turns=turns,
                actions=action_count,
                safety_prompts=safety_prompts,
                final_url=page.url,
                final_text=final_text,
                verification_detail=detail,
                blocked_by_safety=blocked,
                error=str(exc),
            )


class AzureGPT54Adapter(ProviderAdapter):
    def __init__(self, name: str, provider_cfg: dict[str, Any], browser_cfg: BrowserConfig, bench_cfg: BenchmarkConfig) -> None:
        super().__init__(name, provider_cfg, browser_cfg, bench_cfg)
        from openai import OpenAI  # lazy import

        api_key_env = str(provider_cfg["api_key_env"])
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise KeyError(f"Environment variable {api_key_env} is not set")
        endpoint = str(provider_cfg["endpoint"]).rstrip("/")
        self.client = OpenAI(api_key=api_key, base_url=f"{endpoint}/openai/v1/")
        self.model = str(provider_cfg["model"])

    def run_task(self, page: Page, task: Task, run_dir: Path) -> RunResult:
        delegate = OpenAIGPT54Adapter.__new__(OpenAIGPT54Adapter)
        ProviderAdapter.__init__(delegate, self.name, self.provider_cfg, self.browser_cfg, self.bench_cfg)
        delegate.client = self.client
        delegate.model = self.model
        return OpenAIGPT54Adapter.run_task(delegate, page, task, run_dir)


class AzurePreviewAdapter(ProviderAdapter):
    def __init__(self, name: str, provider_cfg: dict[str, Any], browser_cfg: BrowserConfig, bench_cfg: BenchmarkConfig) -> None:
        super().__init__(name, provider_cfg, browser_cfg, bench_cfg)
        api_key_env = str(provider_cfg["api_key_env"])
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise KeyError(f"Environment variable {api_key_env} is not set")
        self.api_key = api_key
        self.endpoint = str(provider_cfg["endpoint"]).rstrip("/")
        self.model = str(provider_cfg["model"])
        self.api_version = str(provider_cfg.get("api_version", "2025-04-01-preview"))
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "api-key": self.api_key,
        })

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.endpoint}/openai/responses?api-version={self.api_version}"
        response = self.session.post(url, json=payload, timeout=180)
        response.raise_for_status()
        return response.json()

    def run_task(self, page: Page, task: Task, run_dir: Path) -> RunResult:
        start_time = time.perf_counter()
        turns = 0
        action_count = 0
        safety_prompts = 0
        final_text = ""
        blocked = False
        response_json: dict[str, Any] | None = None
        try:
            response_json = self._post(
                {
                    "model": self.model,
                    "tools": [
                        {
                            "type": "computer_use_preview",
                            "display_width": self.browser_cfg.viewport_width,
                            "display_height": self.browser_cfg.viewport_height,
                            "environment": "browser",
                        }
                    ],
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": task.prompt,
                        }
                    ],
                }
            )

            while turns < self.bench_cfg.max_turns and response_json is not None:
                turns += 1
                computer_call = first_computer_call_from_json(response_json)
                if computer_call is None:
                    final_text = collect_openai_text_from_json(response_json)
                    break

                pending_checks = serialize_pending_checks(computer_call.get("pending_safety_checks", []))
                if pending_checks:
                    safety_prompts += 1
                    print(f"\n[{self.name}] pending safety checks:")
                    for check in pending_checks:
                        print(f"- {check['code']}: {check['message']}")
                    if not self.bench_cfg.interactive_confirm or not prompt_yes_no(
                        f"Proceed with {self.name} after acknowledging safety checks?"
                    ):
                        blocked = True
                        break

                actions = action_list_from_call(computer_call)
                action_count += execute_openai_style_actions(page, actions)
                screenshot_bytes = page.screenshot(type="png")
                if self.bench_cfg.save_turn_screenshots:
                    (run_dir / f"turn-{turns:02d}.png").write_bytes(screenshot_bytes)
                screenshot_b64 = base64.b64encode(screenshot_bytes).decode("utf-8")
                item: dict[str, Any] = {
                    "type": "computer_call_output",
                    "call_id": computer_call.get("call_id"),
                    "output": {
                        "type": "computer_screenshot",
                        "image_url": f"data:image/png;base64,{screenshot_b64}",
                    },
                }
                if pending_checks:
                    item["acknowledged_safety_checks"] = pending_checks

                response_json = self._post(
                    {
                        "model": self.model,
                        "previous_response_id": response_json["id"],
                        "tools": [
                            {
                                "type": "computer_use_preview",
                                "display_width": self.browser_cfg.viewport_width,
                                "display_height": self.browser_cfg.viewport_height,
                                "environment": "browser",
                            }
                        ],
                        "input": [item],
                    }
                )

            success, detail = evaluate_success(page, task.success_check)
            return RunResult(
                provider=self.name,
                task_id=task.id,
                success=success and not blocked,
                elapsed_seconds=time.perf_counter() - start_time,
                turns=turns,
                actions=action_count,
                safety_prompts=safety_prompts,
                final_url=page.url,
                final_text=final_text,
                verification_detail=detail,
                blocked_by_safety=blocked,
                error="" if success or blocked else "Task ended without meeting success check",
            )
        except Exception as exc:
            success, detail = evaluate_success(page, task.success_check)
            return RunResult(
                provider=self.name,
                task_id=task.id,
                success=success,
                elapsed_seconds=time.perf_counter() - start_time,
                turns=turns,
                actions=action_count,
                safety_prompts=safety_prompts,
                final_url=page.url,
                final_text=final_text,
                verification_detail=detail,
                blocked_by_safety=blocked,
                error=str(exc),
            )


class GeminiComputerUseAdapter(ProviderAdapter):
    def __init__(self, name: str, provider_cfg: dict[str, Any], browser_cfg: BrowserConfig, bench_cfg: BenchmarkConfig) -> None:
        super().__init__(name, provider_cfg, browser_cfg, bench_cfg)
        from google import genai  # lazy import

        api_key_env = str(provider_cfg["api_key_env"])
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise KeyError(f"Environment variable {api_key_env} is not set")
        self.genai = genai
        endpoint = provider_cfg.get("endpoint")
        if endpoint:
            from google.genai import types as gtypes_init
            self.client = genai.Client(
                api_key=api_key,
                http_options=gtypes_init.HttpOptions(base_url=str(endpoint).rstrip("/")),
            )
        else:
            self.client = genai.Client(api_key=api_key)
        self.model = str(provider_cfg.get("model", "gemini-2.5-computer-use-preview-10-2025"))

    def run_task(self, page: Page, task: Task, run_dir: Path) -> RunResult:
        start_time = time.perf_counter()
        turns = 0
        action_count = 0
        safety_prompts = 0
        final_text = ""
        blocked = False
        try:
            from google.genai import types as gtypes  # lazy import

            config = gtypes.GenerateContentConfig(
                tools=[
                    gtypes.Tool(
                        computer_use=gtypes.ComputerUse(
                            environment=gtypes.Environment.ENVIRONMENT_BROWSER,
                        )
                    )
                ]
            )
            initial_screenshot = page.screenshot(type="png")
            contents = [
                gtypes.Content(
                    role="user",
                    parts=[
                        gtypes.Part(text=task.prompt),
                        gtypes.Part.from_bytes(data=initial_screenshot, mime_type="image/png"),
                    ],
                )
            ]

            while turns < self.bench_cfg.max_turns:
                turns += 1
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                candidate = response.candidates[0]
                contents.append(candidate.content)

                function_calls = [part.function_call for part in candidate.content.parts if getattr(part, "function_call", None)]
                if not function_calls:
                    final_text = " ".join([part.text for part in candidate.content.parts if getattr(part, "text", None)]).strip()
                    break

                results, executed, safety_count, blocked = execute_gemini_calls(
                    page=page,
                    function_calls=function_calls,
                    screen_width=self.browser_cfg.viewport_width,
                    screen_height=self.browser_cfg.viewport_height,
                    interactive_confirm=self.bench_cfg.interactive_confirm,
                )
                action_count += executed
                safety_prompts += safety_count
                if blocked:
                    break

                screenshot_bytes = page.screenshot(type="png")
                if self.bench_cfg.save_turn_screenshots:
                    (run_dir / f"turn-{turns:02d}.png").write_bytes(screenshot_bytes)
                current_url = page.url
                function_responses = []
                for name, result_payload, extra_fields in results:
                    response_payload: dict[str, Any] = {"url": current_url}
                    response_payload.update(result_payload)
                    response_payload.update(extra_fields)
                    function_responses.append(
                        gtypes.FunctionResponse(
                            name=name,
                            response=response_payload,
                            parts=[
                                gtypes.FunctionResponsePart(
                                    inline_data=gtypes.FunctionResponseBlob(
                                        mime_type="image/png",
                                        data=screenshot_bytes,
                                    )
                                )
                            ],
                        )
                    )
                contents.append(
                    gtypes.Content(
                        role="user",
                        parts=[gtypes.Part(function_response=fr) for fr in function_responses],
                    )
                )

            success, detail = evaluate_success(page, task.success_check)
            return RunResult(
                provider=self.name,
                task_id=task.id,
                success=success and not blocked,
                elapsed_seconds=time.perf_counter() - start_time,
                turns=turns,
                actions=action_count,
                safety_prompts=safety_prompts,
                final_url=page.url,
                final_text=final_text,
                verification_detail=detail,
                blocked_by_safety=blocked,
                error="" if success or blocked else "Task ended without meeting success check",
            )
        except Exception as exc:
            success, detail = evaluate_success(page, task.success_check)
            return RunResult(
                provider=self.name,
                task_id=task.id,
                success=success,
                elapsed_seconds=time.perf_counter() - start_time,
                turns=turns,
                actions=action_count,
                safety_prompts=safety_prompts,
                final_url=page.url,
                final_text=final_text,
                verification_detail=detail,
                blocked_by_safety=blocked,
                error=str(exc),
            )


# -----------------------------
# Runner
# -----------------------------


def parse_browser_config(config: dict[str, Any]) -> BrowserConfig:
    browser = config.get("browser", {}) or {}
    return BrowserConfig(
        headless=bool(browser.get("headless", False)),
        viewport_width=int(browser.get("viewport_width", 1440)),
        viewport_height=int(browser.get("viewport_height", 900)),
        action_delay_ms=int(browser.get("action_delay_ms", 120)),
        allow_domains=list(browser.get("allow_domains", ["127.0.0.1", "localhost"])),
    )



def parse_benchmark_config(config: dict[str, Any]) -> BenchmarkConfig:
    benchmark = config.get("benchmark", {}) or {}
    return BenchmarkConfig(
        output_dir=Path(str(benchmark.get("output_dir", "./computer_use_runs"))),
        max_turns=int(benchmark.get("max_turns", 20)),
        save_turn_screenshots=bool(benchmark.get("save_turn_screenshots", True)),
        interactive_confirm=bool(benchmark.get("interactive_confirm", True)),
        use_local_suite=bool(benchmark.get("use_local_suite", True)),
    )



def parse_tasks(config: dict[str, Any], base_url: str | None) -> list[Task]:
    raw_tasks = config.get("tasks") or []
    tasks: list[Task] = []
    for item in raw_tasks:
        if not isinstance(item, dict):
            raise ValueError("Each task entry must be a mapping")
        start_url = str(item["start_url"])
        prompt = str(item["prompt"])
        notes = str(item.get("notes", ""))
        if base_url:
            start_url = start_url.replace("{base_url}", base_url)
            prompt = prompt.replace("{base_url}", base_url)
            notes = notes.replace("{base_url}", base_url)
        tasks.append(
            Task(
                id=str(item["id"]),
                start_url=start_url,
                prompt=prompt,
                success_check=dict(item["success_check"]),
                notes=notes,
            )
        )
    return tasks



def build_adapters(
    providers_cfg: dict[str, Any],
    browser_cfg: BrowserConfig,
    bench_cfg: BenchmarkConfig,
    provider_filter: set[str] | None,
) -> list[ProviderAdapter]:
    adapters: list[ProviderAdapter] = []
    for name, provider_cfg in providers_cfg.items():
        if provider_filter and name not in provider_filter:
            continue
        if not provider_cfg or not provider_cfg.get("enabled", False):
            continue
        kind = str(provider_cfg.get("kind", "")).strip().lower()
        if kind == "openai_gpt54":
            adapters.append(OpenAIGPT54Adapter(name, provider_cfg, browser_cfg, bench_cfg))
        elif kind == "azure_preview":
            adapters.append(AzurePreviewAdapter(name, provider_cfg, browser_cfg, bench_cfg))
        elif kind == "gemini_computer_use":
            adapters.append(GeminiComputerUseAdapter(name, provider_cfg, browser_cfg, bench_cfg))
        elif kind == "azure_gpt54":
            adapters.append(AzureGPT54Adapter(name, provider_cfg, browser_cfg, bench_cfg))
        else:
            raise ValueError(f"Unsupported provider kind for {name}: {kind}")
    return adapters



def create_context(browser: Browser, browser_cfg: BrowserConfig, allowed_domains: list[str]) -> BrowserContext:
    context = browser.new_context(
        viewport={"width": browser_cfg.viewport_width, "height": browser_cfg.viewport_height},
    )
    install_domain_allowlist(context, allowed_domains)
    return context



def write_summary(results: list[RunResult], output_dir: Path) -> None:
    json_path = output_dir / "summary.json"
    csv_path = output_dir / "summary.csv"
    json_path.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()) if results else [])
        if results:
            writer.writeheader()
            for result in results:
                writer.writerow(asdict(result))



def print_summary(results: list[RunResult]) -> None:
    if not results:
        print("No benchmark runs were executed.")
        return
    print("\nSummary")
    print("=" * 88)
    print(f"{'Provider':20} {'Task':16} {'Success':8} {'Time(s)':>8} {'Turns':>7} {'Actions':>8} {'Safety':>7}")
    print("-" * 88)
    for r in results:
        print(
            f"{r.provider:20} {r.task_id:16} {str(r.success):8} {r.elapsed_seconds:8.2f} {r.turns:7d} {r.actions:8d} {r.safety_prompts:7d}"
        )
        if r.error:
            print(f"  error: {r.error}")
        print(f"  verify: {r.verification_detail}")
    print("=" * 88)



def main() -> int:
    parser = argparse.ArgumentParser(description="Compare browser-control models across a shared Playwright benchmark.")
    parser.add_argument("config", help="Path to YAML config")
    parser.add_argument("--providers", nargs="*", help="Optional provider names to run")
    parser.add_argument("--tasks", nargs="*", help="Optional task IDs to run")
    args = parser.parse_args()

    config = load_yaml_config(Path(args.config))
    browser_cfg = parse_browser_config(config)
    bench_cfg = parse_benchmark_config(config)
    output_dir = ensure_dir(bench_cfg.output_dir / now_ts())

    local_server: LocalBenchmarkServer | None = None
    base_url: str | None = None
    if bench_cfg.use_local_suite:
        local_server = LocalBenchmarkServer()
        base_url = local_server.start()
        print(f"Started local benchmark site at {base_url}")
        for host in [parse_host(base_url), "localhost"]:
            if host and host not in browser_cfg.allow_domains:
                browser_cfg.allow_domains.append(host)

    try:
        tasks = parse_tasks(config, base_url)
        if not tasks and bench_cfg.use_local_suite and base_url:
            tasks = LocalBenchmarkServer.default_tasks(base_url)
        if args.tasks:
            selected_tasks = set(args.tasks)
            tasks = [task for task in tasks if task.id in selected_tasks]
        if not tasks:
            raise ValueError("No tasks to run. Add tasks in YAML or enable the local suite.")

        providers_cfg = config.get("providers", {}) or {}
        provider_filter = set(args.providers) if args.providers else None
        adapters = build_adapters(providers_cfg, browser_cfg, bench_cfg, provider_filter)
        if not adapters:
            raise ValueError("No enabled providers found in the config.")

        results: list[RunResult] = []
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=browser_cfg.headless,
                slow_mo=browser_cfg.action_delay_ms,
            )
            try:
                for adapter in adapters:
                    for task in tasks:
                        print(f"\nRunning provider={adapter.name} task={task.id}")
                        task_dir = ensure_dir(output_dir / slugify(adapter.name) / slugify(task.id))
                        context = create_context(browser, browser_cfg, browser_cfg.allow_domains)
                        page = context.new_page()
                        page.goto(task.start_url, wait_until="domcontentloaded", timeout=30000)
                        wait_briefly_for_ui(page)
                        if bench_cfg.save_turn_screenshots:
                            (task_dir / "initial.png").write_bytes(page.screenshot(type="png"))
                        result = adapter.run_task(page, task, task_dir)
                        results.append(result)
                        try:
                            (task_dir / "final.png").write_bytes(page.screenshot(type="png"))
                        except Exception:
                            pass
                        context.close()
            finally:
                browser.close()

        write_summary(results, output_dir)
        print_summary(results)
        print(f"\nArtifacts written to {output_dir}")
        return 0
    finally:
        if local_server:
            local_server.stop()


if __name__ == "__main__":
    raise SystemExit(main())
