"""Web search: look things up on the internet and read web pages.

Where results come from:
  * Ollama web search (main). An official search service from the makers of
    Ollama. Needs a free Ollama account and an API key, put in the settings
    as `ollama_api_key` (or the OLLAMA_API_KEY environment variable).
  * Wikipedia (backup). Free, no account. Used when there is no key, or when
    Ollama's service can't be reached. Good for "who is / what is" questions,
    not for news, weather or prices.

Both are official services meant for programs. Achoose never scrapes search
engines and never tries to get around CAPTCHAs or anti-bot checks.

Safety: both tools only read (Risk.READ), so they run without asking. Only
your search words (or the page address) leave the laptop.
"""

from __future__ import annotations

import html
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any, Callable

from ..config import Config
from .base import Tool, ToolError

OLLAMA_SEARCH_URL = "https://ollama.com/api/web_search"
OLLAMA_FETCH_URL = "https://ollama.com/api/web_fetch"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "Achoose/0.1 (private desktop assistant)"
TIMEOUT_SECONDS = 15
SNIPPET_CHARS = 300  # per search result; the brain must read all of them (slow on a laptop)
PAGE_CHARS = 2500  # longest piece of a web page handed to the brain

# Does an HTTP request: (url, json body or None for GET, headers) -> decoded JSON or text.
# Tests swap this for a fake, so they never touch the internet.
Fetch = Callable[[str, "dict[str, Any] | None", "dict[str, str]"], Any]


def http_fetch(url: str, body: dict[str, Any] | None, headers: dict[str, str]) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    request.add_header("User-Agent", USER_AGENT)
    if data:
        request.add_header("Content-Type", "application/json")
    for key, value in headers.items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            raw = response.read(2_000_000)
            kind = response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as err:
        if err.code in (401, 403):
            raise ToolError(f"The web service refused the request (error {err.code}). Check the API key.") from err
        if err.code == 429:
            raise ToolError("The web service says too many searches for now. Try again later.") from err
        raise ToolError(f"The web service answered with error {err.code}.") from err
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        raise ToolError("Could not reach the internet. Is the laptop online?") from err
    text = raw.decode("utf-8", errors="replace")
    if "json" in kind or text.lstrip().startswith(("{", "[")):
        try:
            return json.loads(text)
        except ValueError:
            pass
    return text


def _clean(text: str, limit: int) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", text or ""))
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


def site_name(url: str) -> str:
    """'https://www.bbc.co.uk/news/x' -> 'bbc.co.uk'."""
    host = urllib.parse.urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


class _TextOnly(HTMLParser):
    """Keeps the readable text of a web page (drops scripts, menus, styles)."""

    SKIP = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "template"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skipping = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skipping += 1
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skipping:
            self._skipping -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skipping and data.strip():
            self.parts.append(data.strip())


def page_text(page: str) -> tuple[str, str]:
    """(title, readable text) of an HTML page."""
    parser = _TextOnly()
    parser.feed(page)
    return " ".join(parser.title.split()), " ".join(" ".join(parser.parts).split())


def web_tools(config: Config, fetch: Fetch = http_fetch) -> list[Tool]:
    key = (config.ollama_api_key or "").strip()
    auth = {"Authorization": f"Bearer {key}"} if key else {}
    last: list[dict[str, str]] = []  # results of the last search, so "read number 2" works

    def ollama_search(query: str) -> list[dict[str, str]]:
        data = fetch(OLLAMA_SEARCH_URL, {"query": query, "max_results": config.web_results}, auth)
        if not isinstance(data, dict):
            raise ToolError("The search service sent an answer Achoose doesn't understand.")
        return [
            {"title": r.get("title", ""), "url": r.get("url", ""), "text": r.get("content", "")}
            for r in data.get("results") or []
        ]

    def wikipedia_search(query: str) -> list[dict[str, str]]:
        params = {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": str(min(config.web_results, 3)),
            "prop": "extracts|info",
            "exintro": "1",
            "explaintext": "1",
            "exsentences": "3",
            "exlimit": "3",
            "inprop": "url",
        }
        data = fetch(f"{WIKIPEDIA_API}?{urllib.parse.urlencode(params)}", None, {})
        pages = (data.get("query") or {}).get("pages") or [] if isinstance(data, dict) else []
        pages = sorted(pages, key=lambda p: p.get("index", 99))
        return [
            {"title": p.get("title", ""), "url": p.get("fullurl", ""), "text": p.get("extract", "")}
            for p in pages
        ]

    def web_search(query: str) -> str:
        query = " ".join((query or "").split())
        if not query:
            raise ToolError("No search words given.")
        source, note = "the web", ""
        results: list[dict[str, str]] = []
        if key:
            try:
                results = ollama_search(query)
            except ToolError as err:
                note = f"(Web search failed: {err} These results are from Wikipedia instead.)\n"
        if not key or note:
            results = wikipedia_search(query)
            source = "Wikipedia"
            if not key:
                note = "(No web search key is set, so these results are from Wikipedia only: no news, weather or prices.)\n"
        results = [r for r in results if r["url"] or r["text"]]
        last[:] = results
        if not results:
            return f"{note}Nothing was found on {source} for '{query}'."
        parts = [f"{note}Search results for '{query}':"]
        for n, r in enumerate(results, 1):
            parts.append(f"[{n}] {_clean(r['title'], 120)} ({site_name(r['url'])})\n{r['url']}\n{_clean(r['text'], SNIPPET_CHARS)}")
        return "\n\n".join(parts)

    def read_web_page(page: str) -> str:
        target = (page or "").strip().strip("[]#")
        if target.isdigit():
            n = int(target)
            if not last:
                raise ToolError("There are no search results yet. Search first.")
            if not 1 <= n <= len(last):
                raise ToolError(f"There is no result number {n}; the last search had {len(last)}.")
            target = last[n - 1]["url"]
        if not re.match(r"^https?://", target, re.IGNORECASE):
            if re.match(r"^[\w.-]+\.[a-z]{2,}(/\S*)?$", target, re.IGNORECASE):
                target = "https://" + target
            else:
                raise ToolError("Give a web address (https://...) or the number of a search result.")
        title, text = "", ""
        if key:
            try:
                data = fetch(OLLAMA_FETCH_URL, {"url": target}, auth)
                if isinstance(data, dict):
                    title, text = data.get("title", ""), data.get("content", "")
            except ToolError:
                text = ""
        if not text:
            data = fetch(target, None, {"Accept": "text/html,text/plain"})
            if not isinstance(data, str):
                data = json.dumps(data)[:PAGE_CHARS]
            title, text = page_text(data) if "<" in data else ("", data)
        text = _clean(text, PAGE_CHARS)
        if not text:
            raise ToolError("That page has no readable text (it may need a browser or a login).")
        return f"Page: {title or site_name(target)} ({site_name(target)})\n{target}\n{text}"

    return [
        Tool(
            name="web_search",
            description=(
                "Search the internet. Use for news, weather, prices, sports, recent events, anything that "
                "changes over time, facts you are not sure of, or when the user says search, look up or google."
            ),
            run=web_search,
            parameters={"query": {"type": "string", "description": "What to search for, in a few words"}},
            required=["query"],
        ),
        Tool(
            name="read_web_page",
            description=(
                "Read one web page to give more detail. Give the number of a result from the last "
                "web_search (e.g. 1) or a web address."
            ),
            run=read_web_page,
            parameters={"page": {"type": "string", "description": "Result number like 1, or a web address"}},
            required=["page"],
        ),
    ]
