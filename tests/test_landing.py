"""GET / is a static page that talks only to its own origin; GET /api is the JSON (D-061)."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.api.landing import EXAMPLE_QUESTION, PAGE, page
from src.config import Settings
from tests.api_harness import running
from tests.fakes import FakeRetrievalService
from tests.test_api import api_settings  # noqa: F401  (fixture)

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


class TestRoutes:
    async def test_root_is_the_page(self, api_settings: Settings) -> None:  # noqa: F811
        async with running(api_settings, FakeRetrievalService()) as (_, client):
            r = await client.get("/")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/html")
        assert EXAMPLE_QUESTION in r.text
        assert "__EXAMPLE_QUESTION__" not in r.text
        csp = r.headers["content-security-policy"]
        assert "default-src 'none'" in csp and "connect-src 'self'" in csp

    async def test_api_is_the_json_description(self, api_settings: Settings) -> None:  # noqa: F811
        async with running(api_settings, FakeRetrievalService()) as (_, client):
            r = await client.get("/api")
        body = r.json()
        assert r.status_code == 200
        assert "POST /query" in body["endpoints"] and "GET /" in body["endpoints"]
        assert EXAMPLE_QUESTION in body["example"]
        assert "LoRA" not in body["example"]


class TestThePageTalksOnlyToItsOwnOrigin:
    """Checked in the file, and enforced in the browser by the CSP the route sends."""

    def html(self) -> str:
        return page()[0]

    def test_every_fetch_is_a_same_origin_path(self) -> None:
        targets = re.findall(r"fetch\(\s*([^,)]+)", self.html())
        assert targets, "the page must call the API"
        for target in targets:
            literal = target.strip()
            assert re.fullmatch(r"""["']/[^/"'][^"']*["']""", literal), literal

    def test_nothing_is_loaded_from_anywhere(self) -> None:
        html = self.html()
        assert not re.search(r"<script[^>]*\ssrc=", html)
        assert not re.search(r"<link\b", html)
        assert not re.search(r"<(img|iframe|video|audio|source|object|embed)\b", html)
        assert "@import" not in html and "url(" not in html
        assert not re.search(r"\b(XMLHttpRequest|WebSocket|EventSource|sendBeacon|import\()", html)

    def test_the_csp_admits_exactly_the_page_s_own_inline_code(self) -> None:
        import base64
        import hashlib

        html, csp = page()
        for kind, body in re.findall(r"<(script|style)>(.*?)</\1>", html, re.DOTALL):
            digest = base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
            assert f"'sha256-{digest}'" in csp, f"{kind} would be blocked by its own CSP"
        assert "unsafe-inline" not in csp and "unsafe-eval" not in csp

    def test_server_text_is_never_parsed_as_html(self) -> None:
        html = self.html()
        assert "innerHTML" not in html and "insertAdjacentHTML" not in html
        assert "document.write" not in html


class TestOneExampleQuestion:
    """The page, /api, the README's curl (which `make smoke-live` runs) and the Space card
    carry the same question — the one verified to cite a source (D-061)."""

    def test_the_readme_curl_asks_it(self) -> None:
        from scripts.smoke_live import readme_question

        assert readme_question() == EXAMPLE_QUESTION

    def test_the_space_card_asks_it(self) -> None:
        from scripts.deploy_space import SPACE_CARD

        assert EXAMPLE_QUESTION in SPACE_CARD

    def test_the_page_file_carries_only_the_placeholder(self) -> None:
        """One copy of the question, in src/api/landing.py; the file carries a placeholder."""
        raw = PAGE.read_text(encoding="utf-8")
        assert '"__EXAMPLE_QUESTION__"' in raw and EXAMPLE_QUESTION not in raw


class TestSmokeLiveChecksTheLandingPage:
    def fake(self, monkeypatch: pytest.MonkeyPatch, page_text: str, api_example: str) -> None:
        import scripts.smoke_live as smoke

        html, csp = page()

        def get(url: str, **_: Any) -> httpx.Response:
            request = httpx.Request("GET", url)
            if url.endswith("/api"):
                return httpx.Response(200, json={"example": api_example}, request=request)
            return httpx.Response(
                200,
                text=page_text or html,
                headers={"content-type": "text/html", "content-security-policy": csp},
                request=request,
            )

        monkeypatch.setattr(smoke.httpx, "get", get)

    def test_it_passes_on_the_real_page(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import scripts.smoke_live as smoke

        self.fake(monkeypatch, "", EXAMPLE_QUESTION)
        smoke.check_landing("https://example.invalid")

    def test_it_fails_when_the_page_lacks_the_example(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import scripts.smoke_live as smoke

        self.fake(monkeypatch, "<html>What is LoRA?</html>", EXAMPLE_QUESTION)
        with pytest.raises(smoke.SmokeFailureError, match="landing-example"):
            smoke.check_landing("https://example.invalid")


class TestTheAnswerRendering:
    """**bold** and line breaks are rendered as DOM nodes and nothing is parsed as HTML. Runs the
    page's own `el` and `renderAnswer` under Node against a recording fake DOM: what a browser
    would build, with no browser."""

    FAKE_DOM = """
const document = {
  createElement: (tag) => ({tag, children: [], textContent: "", className: "",
                            append(...n) { this.children.push(...n); }}),
  createTextNode: (text) => ({text}),
};
const show = (n) => n.text !== undefined ? ["text", n.text]
  : n.tag === "br" ? ["br"] : [n.tag, n.textContent, ...n.children.map(show)];
"""

    def run(self, answer: str) -> list[object]:
        import json
        import shutil
        import subprocess

        node = shutil.which("node")
        # Not a skip: CI's runners ship Node, and a check that skips when it cannot run is one
        # that disappears exactly when something is wrong (D-023).
        assert node, "this test needs Node to run the page's own JavaScript"
        html = page()[0]
        functions = re.findall(r"^function (?:el|renderAnswer)\(.*?^\}$", html, re.M | re.S)
        assert len(functions) == 2, "el and renderAnswer must both be top-level functions"
        script = (
            self.FAKE_DOM
            + "\n".join(functions)
            + f"\nconsole.log(JSON.stringify(show(renderAnswer({json.dumps(answer)}))));"
        )
        out = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        tree = json.loads(out.stdout)
        assert tree[:2] == ["div", ""]
        return tree[2:]  # type: ignore[no-any-return]

    def test_bold_becomes_strong_and_the_citation_stays_text(self) -> None:
        assert self.run("LPA reaches **21.92%** [2605.29525_0010].") == [
            ["text", "LPA reaches "],
            ["strong", "21.92%"],
            ["text", " [2605.29525_0010]."],
        ]

    def test_line_breaks_become_br(self) -> None:
        assert self.run("first\nsecond") == [["text", "first"], ["br"], ["text", "second"]]

    def test_markup_in_an_answer_is_text_never_html(self) -> None:
        assert self.run('<img src=x onerror="alert(1)"> **<b>x</b>**') == [
            ["text", '<img src=x onerror="alert(1)"> '],
            ["strong", "<b>x</b>"],
        ]

    def test_an_unpaired_marker_stays_literal(self) -> None:
        assert self.run("about **21.92% here") == [["text", "about **21.92% here"]]

    def test_the_page_says_what_it_is_good_for(self) -> None:
        html = page()[0]
        assert "<title>Scholium</title>" in html and "<h1>Scholium</h1>" in html
        assert "specific factual questions about a paper in the corpus" in html
        assert "not for surveys, recommendations, or anything outside that day's papers" in html
