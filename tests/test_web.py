"""Web search tools, tested with a fake internet (nothing is really fetched)."""

from __future__ import annotations

import unittest

from achoose.agent import Agent, build_system_prompt, search_command
from achoose.brain import BrainReply
from achoose.config import Config
from achoose.tools import Risk, ToolError, ToolRegistry, web_tools
from achoose.tools.web import OLLAMA_FETCH_URL, OLLAMA_SEARCH_URL, WIKIPEDIA_API, page_text

from .test_agent import ScriptedBrain, call

OLLAMA_RESULTS = {
    "results": [
        {"title": "Dushanbe weather", "url": "https://www.weather.com/dushanbe", "content": "Sunny, 12 °C tomorrow."},
        {"title": "Forecast <b>Tajikistan</b>", "url": "https://meteo.tj/x", "content": "Clear skies &amp; light wind."},
    ]
}
WIKI_RESULTS = {
    "query": {
        "pages": [
            {"index": 2, "title": "Tajikistan", "fullurl": "https://en.wikipedia.org/wiki/Tajikistan", "extract": "A country."},
            {"index": 1, "title": "Dushanbe", "fullurl": "https://en.wikipedia.org/wiki/Dushanbe", "extract": "Capital of Tajikistan."},
        ]
    }
}


class FakeInternet:
    def __init__(self, ollama=OLLAMA_RESULTS, ollama_error: str = "", pages: dict | None = None) -> None:
        self.calls: list[tuple[str, dict | None, dict]] = []
        self.ollama = ollama
        self.ollama_error = ollama_error
        self.pages = pages or {}

    def __call__(self, url, body, headers):
        self.calls.append((url, body, headers))
        if url.startswith("https://ollama.com/"):
            if self.ollama_error:
                raise ToolError(self.ollama_error)
            if url == OLLAMA_FETCH_URL:
                return {"title": "Weather page", "content": "Tomorrow: sunny and 12 degrees.", "links": []}
            return self.ollama
        if url.startswith(WIKIPEDIA_API):
            return WIKI_RESULTS
        if url in self.pages:
            return self.pages[url]
        raise ToolError("Could not reach the internet. Is the laptop online?")


def tools(key: str = "", net: FakeInternet | None = None):
    net = net or FakeInternet()
    found = {t.name: t for t in web_tools(Config(ollama_api_key=key), fetch=net)}
    return found, net


class WebToolTests(unittest.TestCase):
    def test_tools_only_read(self):
        found, _ = tools()
        self.assertEqual({t.risk for t in found.values()}, {Risk.READ})

    def test_search_with_key_uses_ollama(self):
        found, net = tools("abc")
        result = found["web_search"].run(query="weather  dushanbe tomorrow")
        url, body, headers = net.calls[0]
        self.assertEqual(url, OLLAMA_SEARCH_URL)
        self.assertEqual(body, {"query": "weather dushanbe tomorrow", "max_results": 4})
        self.assertEqual(headers, {"Authorization": "Bearer abc"})
        self.assertIn("[1] Dushanbe weather (weather.com)", result)
        self.assertIn("Sunny, 12 °C tomorrow.", result)
        self.assertIn("[2] Forecast Tajikistan (meteo.tj)", result)  # tags removed
        self.assertIn("Clear skies & light wind.", result)
        self.assertNotIn("Wikipedia", result)

    def test_no_key_uses_wikipedia(self):
        found, net = tools("")
        result = found["web_search"].run(query="Dushanbe")
        self.assertTrue(net.calls[0][0].startswith(WIKIPEDIA_API))
        self.assertIn("gsrsearch=Dushanbe", net.calls[0][0])
        self.assertIn("No web search key", result)
        self.assertLess(result.index("Dushanbe (en.wikipedia.org)"), result.index("Tajikistan (en.wikipedia.org)"))

    def test_ollama_failure_falls_back_to_wikipedia(self):
        found, _ = tools("abc", FakeInternet(ollama_error="refused (error 401). Check the API key."))
        result = found["web_search"].run(query="Dushanbe")
        self.assertIn("Web search failed", result)
        self.assertIn("Check the API key", result)
        self.assertIn("Capital of Tajikistan.", result)

    def test_nothing_found(self):
        found, _ = tools("abc", FakeInternet(ollama={"results": []}))
        self.assertIn("Nothing was found", found["web_search"].run(query="zzqqxx"))

    def test_long_snippets_are_cut(self):
        long = {"results": [{"title": "t", "url": "https://a.com", "content": "word " * 500}]}
        found, _ = tools("abc", FakeInternet(ollama=long))
        self.assertLess(len(found["web_search"].run(query="x")), 500)

    def test_empty_query_refused(self):
        found, _ = tools("abc")
        with self.assertRaises(ToolError):
            found["web_search"].run(query="  ")

    def test_read_result_by_number_with_key(self):
        found, net = tools("abc")
        found["web_search"].run(query="weather")
        result = found["read_web_page"].run(page="1")
        self.assertEqual(net.calls[-1], (OLLAMA_FETCH_URL, {"url": "https://www.weather.com/dushanbe"}, {"Authorization": "Bearer abc"}))
        self.assertIn("Tomorrow: sunny and 12 degrees.", result)

    def test_read_bad_number(self):
        found, _ = tools("abc")
        with self.assertRaises(ToolError):
            found["read_web_page"].run(page="1")  # no search yet
        found["web_search"].run(query="weather")
        with self.assertRaises(ToolError):
            found["read_web_page"].run(page="9")

    def test_read_page_without_key_reads_html(self):
        page = (
            "<html><head><title>My  Page</title><script>var x=1;</script></head>"
            "<body><nav>Menu Home</nav><p>Hello &amp; welcome.</p><p>Second part.</p></body></html>"
        )
        found, net = tools("", FakeInternet(pages={"https://example.com": page}))
        result = found["read_web_page"].run(page="example.com")
        self.assertEqual(net.calls[-1][0], "https://example.com")
        self.assertIn("Page: My Page (example.com)", result)
        self.assertIn("Hello & welcome. Second part.", result)
        self.assertNotIn("var x", result)
        self.assertNotIn("Menu", result)

    def test_read_page_refuses_non_web(self):
        found, _ = tools("abc")
        for bad in ("file:///etc/passwd", "hello there", "ftp://x.com"):
            with self.assertRaises(ToolError, msg=bad):
                found["read_web_page"].run(page=bad)

    def test_page_text(self):
        self.assertEqual(page_text("<title>T</title><style>p{}</style><p>a</p> <div>b</div>"), ("T", "a b"))


class SearchCommandTests(unittest.TestCase):
    def test_commands(self):
        cases = {
            "Search the web for weather in Dushanbe tomorrow": "weather in Dushanbe tomorrow",
            "hey achoose, search the internet for Real Madrid score": "Real Madrid score",
            "Achoose search online for cheap flights to Istanbul please": "cheap flights to Istanbul",
            "google price of iPhone 17": "price of iPhone 17",
            "look up the dollar rate online": "the dollar rate",
            "can you search for python 3.15 news on the web?": "python 3.15 news",
            "search on google for who won the match": "who won the match",
        }
        for text, query in cases.items():
            self.assertEqual(search_command(text), query, text)

    def test_not_commands(self):
        for text in ("search my files for lab 5", "what is the capital of France", "open google chrome", "look up my notes"):
            self.assertIsNone(search_command(text), text)

    def test_prompt_mentions_web_only_when_available(self):
        self.assertIn("web_search", build_system_prompt(web=True, call_user="sir"))
        self.assertIn("Shall I read more, sir?", build_system_prompt(web=True, call_user="sir"))
        self.assertNotIn("web_search", build_system_prompt(web=False))


class AgentWebTests(unittest.TestCase):
    def test_search_command_searches_before_the_brain(self):
        found, net = tools("abc")
        brain = ScriptedBrain([BrainReply("Sunny and 12 degrees tomorrow, according to weather.com. Shall I read more, sir?")])
        agent = Agent(brain, ToolRegistry(list(found.values())), call_user="sir")
        answer = agent.ask("search the web for weather in Dushanbe tomorrow")
        self.assertIn("weather.com", answer)
        self.assertEqual(net.calls[0][1]["query"], "weather in Dushanbe tomorrow")
        tool_msgs = [m for m in brain.seen[0] if m.role == "tool"]
        self.assertIn("Sunny, 12 °C", tool_msgs[0].content)
        self.assertIn("Shall I read more, sir?", brain.seen[0][0].content)

    def test_yes_reads_more(self):
        found, net = tools("abc")
        brain = ScriptedBrain([
            call("web_search", query="weather Dushanbe"),
            BrainReply("Sunny tomorrow, sir. Shall I read more, sir?"),
            call("read_web_page", page="1"),
            BrainReply("Tomorrow will be sunny and 12 degrees."),
        ])
        agent = Agent(brain, ToolRegistry(list(found.values())), call_user="sir")
        agent.ask("what's the weather in Dushanbe tomorrow?")
        self.assertEqual(agent.ask("yes"), "Tomorrow will be sunny and 12 degrees.")
        self.assertEqual(net.calls[-1][0], OLLAMA_FETCH_URL)


if __name__ == "__main__":
    unittest.main()
