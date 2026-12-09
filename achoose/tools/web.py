"""Web search: look things up on the internet and read web pages.

Where results come from (setting `search_service`):
  * "tavily" (default): Tavily, a search service made for AI assistants. Free:
    1,000 searches a month with a free key (`tavily_api_key`, no credit card),
    or a slower, rate-limited mode with no account at all. It also sends a
    short ready-made answer, which Achoose speaks directly (fast). Turn that
    off with `web_ready_answers = false` to have the local brain write every answer.
  * "ollama": Ollama web search (`ollama_api_key`). Needs paid Ollama credits
    since August 2026 (a free account gets "error 402").
  * Wikipedia (backup, and "wikipedia" to use only it). Free, no account.
    Good for "who is / what is", not for news, weather or prices.

"President of Tajikistan, Tanzania and Pakistan" is split into one search
per country, so each part gets its own results.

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
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from typing import Any, Callable

from ..config import Config
from .base import Tool, ToolError

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
TAVILY_EXTRACT_URL = "https://api.tavily.com/extract"
OLLAMA_SEARCH_URL = "https://ollama.com/api/web_search"
OLLAMA_FETCH_URL = "https://ollama.com/api/web_fetch"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "Achoose/0.1 (private desktop assistant)"
TIMEOUT_SECONDS = 15
SNIPPET_CHARS = 300  # per search result; the brain must read all of them (slow on a laptop)
PAGE_CHARS = 2500  # longest piece of a web page handed to the brain
ANSWER_CHARS = 400  # longest ready answer spoken (about 3 sentences)
MAX_PARTS = 4  # "A, B, C and D" at most; longer lists are searched as one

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
        reason = _error_reason(err)
        if err.code in (401, 403):
            raise ToolError(f"The web service refused the request (error {err.code}{reason}). Check the API key.") from err
        if err.code == 402:
            raise ToolError(f"The web service wants payment (error 402{reason}): the account has no search credits left.") from err
        if err.code in (429, 432, 433):
            raise ToolError(f"The web service's free limit is used up for now (error {err.code}{reason}).") from err
        raise ToolError(f"The web service answered with error {err.code}{reason}.") from err
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        raise ToolError("Could not reach the internet. Is the laptop online?") from err
    text = raw.decode("utf-8", errors="replace")
    if "json" in kind or text.lstrip().startswith(("{", "[")):
        try:
            return json.loads(text)
        except ValueError:
            pass
    return text


def _error_reason(err: urllib.error.HTTPError) -> str:
    """The service's own explanation of an error, shortened: ': no credits left'."""
    try:
        body = err.read(2000).decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return ""
    try:
        data = json.loads(body)
        if isinstance(data, dict):
            body = data.get("detail") or data.get("error") or data.get("message") or body
            if isinstance(body, dict):
                body = body.get("error") or body.get("message") or json.dumps(body)
    except ValueError:
        pass
    body = " ".join(str(body).split())
    return f": {body[:160]}" if body else ""


# "who are the current presidents of Tajikistan, Tanzania and Pakistan and since when ..."
#  -> head "who is the current president of", items Tajikistan / Tanzania / Pakistan,
#     tail "and since when ..."
_ITEM = r"[\w'-]+(?:\s+[\w'-]+)?"  # an item is one or two words ("New Zealand")
_LIST_QUESTION = re.compile(
    rf"^(?P<head>.*?\b(?:of|in|for|at)\s+(?:the\s+)?)"
    rf"(?P<items>{_ITEM}(?:\s*,\s*{_ITEM})*\s*,?\s+(?:and|&)\s+{_ITEM}?)"
    r"(?P<tail>(?:\s+(?:and|since|from|who|when|what|how|which|where|today|tomorrow|now|right now|this|in|as)\b.*)?)"
    r"\s*[?.!]*$",
    re.IGNORECASE,
)
# Words that are never an item of the list (they start the next part of the sentence).
_NOT_ITEMS = {"and", "since", "when", "who", "what", "how", "which", "where", "did", "do", "does", "is", "are",
              "was", "were", "the", "they", "them", "their", "today", "tomorrow", "now", "this", "in", "as"}


def _singular(head: str) -> str:
    """'who are the current presidents of' -> 'who is the current president of'."""
    head = re.sub(r"\b(who|what|which) are\b", r"\1 is", head, flags=re.IGNORECASE)
    return re.sub(r"\b(\w{4,}[^s])s(\s+(?:of|in|for|at)\s+(?:the\s+)?)$", r"\1\2", head, flags=re.IGNORECASE)


def split_question(query: str) -> list[str]:
    """One search per item of a list ("A, B and C"); otherwise the query itself."""
    q = query.strip()
    for m in _LIST_QUESTION.finditer(q):
        items = [i.strip() for i in re.split(r"\s*,\s*(?:and\s+|&\s+)?|\s+(?:and|&)\s+", m.group("items")) if i.strip()]
        if not 2 <= len(items) <= MAX_PARTS or any(set(i.lower().split()) & _NOT_ITEMS for i in items):
            break
        head = _singular(m.group("head"))
        tail = (m.group("tail") or "").rstrip(" ?.!")
        return [f"{head}{item}{tail}".strip() for item in items]
    return [query]


def _sentences(text: str, limit: int) -> str:
    """Whole sentences up to `limit` characters (at least the first one)."""
    text = _clean(text, 5000)
    out = ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if out and len(out) + len(sentence) + 1 > limit:
            break
        out = f"{out} {sentence}".strip()
    return out if len(out) <= limit + 200 else _clean(out, limit)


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
    service = (config.search_service or "tavily").strip().lower()
    tavily_key = (config.tavily_api_key or "").strip()
    ollama_key = (config.ollama_api_key or "").strip()
    if service == "ollama" and not ollama_key:
        service = "wikipedia"
    tavily_auth = {"Authorization": f"Bearer {tavily_key}"} if tavily_key else {"X-Tavily-Access-Mode": "keyless"}
    ollama_auth = {"Authorization": f"Bearer {ollama_key}"} if ollama_key else {}
    last: list[dict[str, str]] = []  # results of the last search, so "read number 2" works

    def tavily_search(query: str) -> tuple[list[dict[str, str]], str]:
        body = {
            "query": query,
            "max_results": config.web_results,
            "search_depth": "basic",
            "include_answer": "basic" if config.web_ready_answers else False,
        }
        data = fetch(TAVILY_SEARCH_URL, body, tavily_auth)
        if not isinstance(data, dict):
            raise ToolError("The search service sent an answer Achoose doesn't understand.")
        results = [
            {"title": r.get("title", ""), "url": r.get("url", ""), "text": r.get("content", "")}
            for r in data.get("results") or []
        ]
        return results, (data.get("answer") or "") if config.web_ready_answers else ""

    def ollama_search(query: str) -> tuple[list[dict[str, str]], str]:
        data = fetch(OLLAMA_SEARCH_URL, {"query": query, "max_results": config.web_results}, ollama_auth)
        if not isinstance(data, dict):
            raise ToolError("The search service sent an answer Achoose doesn't understand.")
        return [
            {"title": r.get("title", ""), "url": r.get("url", ""), "text": r.get("content", "")}
            for r in data.get("results") or []
        ], ""

    def wikipedia_search(query: str) -> tuple[list[dict[str, str]], str]:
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
        ], ""

    main_search = {"tavily": tavily_search, "ollama": ollama_search}.get(service)

    def search_one(query: str) -> tuple[list[dict[str, str]], str, str]:
        """(results, ready answer, note) for one query, falling back to Wikipedia."""
        if main_search is not None:
            try:
                results, answer = main_search(query)
                return results, answer, ""
            except ToolError as err:
                results, _ = wikipedia_search(query)
                return results, "", f"(Web search failed: {err} These results are from Wikipedia instead.)"
        results, _ = wikipedia_search(query)
        return results, "", "(Searching Wikipedia only: no news, weather or prices.)"

    def web_search(query: str) -> str:
        query = " ".join((query or "").split()).strip(" ?")
        if not query:
            raise ToolError("No search words given.")
        parts = split_question(query)
        if len(parts) > 1:
            with ThreadPoolExecutor(max_workers=len(parts)) as pool:
                found = list(pool.map(search_one, parts))
        else:
            found = [search_one(query)]
        last.clear()
        sections = []
        notes = sorted({note for _, _, note in found if note})
        for part, (results, answer, _) in zip(parts, found):
            results = [r for r in results if r["url"] or r["text"]]
            lines = [f"Search results for '{part}':"]
            if answer:
                site = site_name(results[0]["url"]) if results else ""
                lines.append(f"Ready answer: {_sentences(answer, ANSWER_CHARS)}" + (f" [{site}]" if site else ""))
            if not results:
                lines.append("Nothing was found.")
            for r in results:
                last.append(r)
                lines.append(
                    f"[{len(last)}] {_clean(r['title'], 120)} ({site_name(r['url'])})\n{r['url']}\n"
                    f"{_clean(r['text'], SNIPPET_CHARS)}"
                )
            sections.append("\n".join(lines))
        return "\n\n".join([*notes, *sections])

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
        try:
            if service == "tavily":
                data = fetch(TAVILY_EXTRACT_URL, {"urls": [target]}, tavily_auth)
                found = (data.get("results") or []) if isinstance(data, dict) else []
                text = (found[0].get("raw_content") or "") if found else ""
            elif service == "ollama":
                data = fetch(OLLAMA_FETCH_URL, {"url": target}, ollama_auth)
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
