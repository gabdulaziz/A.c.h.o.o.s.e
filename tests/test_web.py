"""Web search tools, tested with a fake internet (nothing is really fetched)."""

from __future__ import annotations

import unittest

from achoose.agent import Agent, build_system_prompt, current_fact_question, ready_answer, search_command, unsupported_names
from achoose.brain import BrainReply
from achoose.config import Config
from achoose.tools import Risk, ToolError, ToolRegistry, web_tools
from achoose.tools.web import (
    OLLAMA_FETCH_URL,
    OLLAMA_SEARCH_URL,
    TAVILY_EXTRACT_URL,
    TAVILY_SEARCH_URL,
    WIKIPEDIA_API,
    page_text,
    split_question,
)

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


PRESIDENTS = {
    "Tajikistan": ("Emomali Rahmon is the President of Tajikistan.", "https://en.wikipedia.org/wiki/Emomali_Rahmon"),
    "Tanzania": ("Samia Suluhu Hassan is the President of Tanzania.", "https://www.state.go.tz/president"),
    "Pakistan": ("Asif Ali Zardari is the President of Pakistan.", "https://www.dawn.com/news/zardari"),
}


class FakeInternet:
    def __init__(self, ollama=OLLAMA_RESULTS, ollama_error: str = "", pages: dict | None = None,
                 tavily_answer: bool = True, tavily_error: str = "") -> None:
        self.calls: list[tuple[str, dict | None, dict]] = []
        self.ollama = ollama
        self.ollama_error = ollama_error
        self.pages = pages or {}
        self.tavily_answer = tavily_answer
        self.tavily_error = tavily_error

    def __call__(self, url, body, headers):
        self.calls.append((url, body, headers))
        if url == TAVILY_SEARCH_URL:
            if self.tavily_error:
                raise ToolError(self.tavily_error)
            for country, (answer, link) in PRESIDENTS.items():
                if country in body["query"]:
                    out = {"results": [{"title": f"President of {country}", "url": link, "content": answer}]}
                    break
            else:
                out = {"results": [{"title": r["title"], "url": r["url"], "content": r["content"]} for r in OLLAMA_RESULTS["results"]]}
                answer = "Tomorrow in Dushanbe will be sunny, around 12 °C. Light wind from the north."
            if self.tavily_answer and body.get("include_answer"):
                out["answer"] = answer
            return out
        if url == TAVILY_EXTRACT_URL:
            return {"results": [{"url": body["urls"][0], "raw_content": "Tomorrow: sunny and 12 degrees."}]}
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


def tools(key: str = "", net: FakeInternet | None = None, service: str = "ollama", **settings):
    """Web tools on a fake internet. The older tests use the Ollama service."""
    net = net or FakeInternet()
    config = Config(search_service=service, ollama_api_key=key, tavily_api_key=key if service == "tavily" else "", **settings)
    found = {t.name: t for t in web_tools(config, fetch=net)}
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
        self.assertIn("Wikipedia only", result)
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

    def test_split_list_questions(self):
        self.assertEqual(
            split_question("who is the current president of Tajikistan, Tanzania and Pakistan"),
            [f"who is the current president of {c}" for c in ("Tajikistan", "Tanzania", "Pakistan")],
        )
        self.assertEqual(
            split_question("who are the current presidents of tajikistan, tanzania and pakistan and since when did they got elected"),
            [f"who is the current president of {c} and since when did they got elected" for c in ("tajikistan", "tanzania", "pakistan")],
        )
        self.assertEqual(split_question("population of New Zealand and South Korea?"),
                         ["population of New Zealand", "population of South Korea"])
        self.assertEqual(split_question("weather in London and Paris tomorrow"),
                         ["weather in London tomorrow", "weather in Paris tomorrow"])
        for same in ("latest news", "who won the match between Real Madrid and Barcelona", "price of the House of Lords and Commons debate tickets today in the UK",
                     "what is the capital of France"):
            self.assertEqual(split_question(same), [same])

    def test_tavily_with_key(self):
        found, net = tools("tvly-1", service="tavily")
        result = found["web_search"].run(query="who is the current president of Tajikistan, Tanzania and Pakistan?")
        self.assertEqual(len(net.calls), 3)  # one search per country
        for url, body, headers in net.calls:
            self.assertEqual(url, TAVILY_SEARCH_URL)
            self.assertEqual(headers, {"Authorization": "Bearer tvly-1"})
            self.assertEqual(body["include_answer"], "basic")
        self.assertIn("Ready answer: Asif Ali Zardari is the President of Pakistan. [dawn.com]", result)
        self.assertIn("[3] President of Pakistan (dawn.com)", result)

    def test_tavily_without_key_is_keyless(self):
        found, net = tools("", service="tavily")
        found["web_search"].run(query="weather Dushanbe")
        self.assertEqual(net.calls[0][2], {"X-Tavily-Access-Mode": "keyless"})

    def test_tavily_ready_answers_can_be_turned_off(self):
        found, net = tools("k", service="tavily", web_ready_answers=False)
        result = found["web_search"].run(query="weather Dushanbe")
        self.assertFalse(net.calls[0][1]["include_answer"])
        self.assertNotIn("Ready answer", result)

    def test_tavily_limit_falls_back_to_wikipedia(self):
        found, _ = tools("k", FakeInternet(tavily_error="The web service's free limit is used up for now (error 432)."), service="tavily")
        result = found["web_search"].run(query="Dushanbe")
        self.assertIn("free limit is used up", result)
        self.assertIn("Capital of Tajikistan.", result)

    def test_tavily_read_more_uses_extract(self):
        found, net = tools("k", service="tavily")
        found["web_search"].run(query="weather Dushanbe")
        self.assertIn("sunny and 12 degrees", found["read_web_page"].run(page="1"))
        self.assertEqual(net.calls[-1][0], TAVILY_EXTRACT_URL)

    def test_http_error_shows_the_reason(self):
        import io
        import urllib.error
        from unittest import mock

        from achoose.tools.web import http_fetch

        err = urllib.error.HTTPError(OLLAMA_SEARCH_URL, 402, "Payment Required", {}, io.BytesIO(b'{"error": "no credits left"}'))
        with mock.patch("urllib.request.urlopen", side_effect=err):
            with self.assertRaises(ToolError) as caught:
                http_fetch(OLLAMA_SEARCH_URL, {"query": "x"}, {})
        self.assertIn("error 402: no credits left", str(caught.exception))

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


class CurrentFactTests(unittest.TestCase):
    def test_present_world_questions_search(self):
        cases = {
            "who is the current president of Tajikistan, Tanzania and Pakistan":
                "who is the current president of Tajikistan, Tanzania and Pakistan",
            "Hey Achoose, what's the latest news?": "what's the latest news",
            "what is the weather in Dushanbe tomorrow?": "what is the weather in Dushanbe tomorrow",
            "what's the dollar rate": "what's the dollar rate",
            "who won the match yesterday?": "who won the match yesterday",
            "tell me the price of bitcoin": "tell me the price of bitcoin",
        }
        for text, query in cases.items():
            self.assertEqual(current_fact_question(text), query, text)

    def test_other_questions_do_not(self):
        for text in (
            "what is the capital of France",
            "what is the latest file in my Downloads?",
            "open the news folder",
            "find my notes about the election",
            "write a poem about the weather",  # not a question
            "hello",
        ):
            self.assertIsNone(current_fact_question(text), text)


class FactCheckTests(unittest.TestCase):
    EVIDENCE = "\n".join(answer for answer, _ in PRESIDENTS.values())

    def test_made_up_names_are_caught(self):
        answer = ("As of the latest information from Wikipedia, the current president of Tajikistan is Emomali Rahmon, "
                  "of Tanzania is Yoweri Museveni, and of Pakistan is Arif Alvi. Shall I read more, sir?")
        self.assertEqual(unsupported_names(answer, self.EVIDENCE), ["Yoweri Museveni", "Arif Alvi"])

    def test_true_answer_passes(self):
        answer = ("According to dawn.com, Pakistan's president is Asif Ali Zardari, Tanzania's is Samia Suluhu Hassan "
                  "and Tajikistan's is Emomali Rahmon. Shall I read more, sir?")
        self.assertEqual(unsupported_names(answer, self.EVIDENCE), [])

    def test_sentence_starts_are_not_names(self):
        self.assertEqual(unsupported_names("Unfortunately, I could not find it. Sadly so.", "nothing"), [])

    def test_ready_answer(self):
        result = "Search results for 'x':\nReady answer: It will be sunny. [weather.com]\n[1] ..."
        self.assertEqual(ready_answer([result], "sir"), ("It will be sunny. (Source: weather.com.) Shall I read more, sir?", ""))
        long = ("Search results for 'x':\nReady answer: Emomali Rahmon has been President of Tajikistan since 16 Nov. 1994. "
                "He was born in Danghara. He is 73. [en.wikipedia.org]")
        short, rest = ready_answer([long], "sir", voice=True)
        self.assertEqual(short, "Emomali Rahmon has been President of Tajikistan since 16 Nov. 1994. Shall I read more, sir?")
        self.assertEqual(rest, "He was born in Danghara. He is 73.")
        self.assertIsNone(ready_answer(["Search results for 'x':\n[1] no answer here"], "sir"))


class AgentWebTests(unittest.TestCase):
    def test_ready_answers_skip_the_brain(self):
        found, net = tools("k", service="tavily")
        brain = ScriptedBrain([])  # any brain call would fail
        agent = Agent(brain, ToolRegistry(list(found.values())), call_user="sir")
        answer = agent.ask("who is the current president of Tajikistan, Tanzania and Pakistan")
        self.assertEqual(brain.seen, [])
        self.assertEqual(agent.last_source, "search")  # /stats explains there was no brain call
        self.assertIn("Emomali Rahmon", answer)
        self.assertIn("Samia Suluhu Hassan", answer)
        self.assertIn("Asif Ali Zardari", answer)
        self.assertTrue(answer.endswith("Shall I read more, sir?"))

    def test_yes_tells_the_rest_then_reads_the_page(self):
        net = FakeInternet()
        found, _ = tools("k", net, service="tavily")
        brain = ScriptedBrain([BrainReply("Tomorrow: sunny and 12 degrees, sir.")])
        agent = Agent(brain, ToolRegistry(list(found.values())), call_user="sir")
        agent.voice = True
        first = agent.ask("what's the weather in Dushanbe tomorrow?")
        self.assertEqual(first, "Tomorrow in Dushanbe will be sunny, around 12 °C. Shall I read more, sir?")  # no site list in voice
        more = agent.ask("yes")
        self.assertEqual(more, "Light wind from the north. Shall I read more from the website, sir?")
        self.assertEqual(brain.seen, [])
        self.assertEqual(agent.ask("yes please"), "Tomorrow: sunny and 12 degrees, sir.")
        self.assertEqual(net.calls[-1][0], TAVILY_EXTRACT_URL)

    def test_brain_answer_is_fact_checked(self):
        found, _ = tools("k", FakeInternet(tavily_answer=False), service="tavily")
        brain = ScriptedBrain([BrainReply("Pakistan's president is Arif Alvi, according to dawn.com.")])
        agent = Agent(brain, ToolRegistry(list(found.values())), call_user="sir")
        answer = agent.ask("who is the current president of Pakistan?")
        self.assertIn("I could not confirm Arif Alvi in the search results", answer)
        self.assertIn("Only facts written in these results".lower(), [m for m in brain.seen[0] if m.role == "tool"][0].content.lower())

    def test_brain_called_search_also_uses_ready_answer(self):
        found, _ = tools("k", service="tavily")
        brain = ScriptedBrain([call("web_search", query="weather Dushanbe tomorrow")])
        agent = Agent(brain, ToolRegistry(list(found.values())), call_user="sir")
        answer = agent.ask("will I need an umbrella in Dushanbe?")
        self.assertIn("sunny", answer)
        self.assertEqual(len(brain.seen), 1)
    def test_current_fact_searches_even_if_brain_would_not(self):
        found, net = tools("abc")
        brain = ScriptedBrain([BrainReply("Dushanbe will be sunny, according to weather.com. Shall I read more, sir?")])
        agent = Agent(brain, ToolRegistry(list(found.values())), call_user="sir")
        agent.ask("what's the weather in Dushanbe tomorrow?")
        self.assertEqual(net.calls[0][0], OLLAMA_SEARCH_URL)
        tool_msg = [m for m in brain.seen[0] if m.role == "tool"][0].content
        self.assertIn("ONLY facts written in these results", tool_msg)
        self.assertIn("knowledge stops in 2024", brain.seen[0][0].content)

    def test_yes_after_offer_reads_first_result_in_code(self):
        found, net = tools("abc")
        brain = ScriptedBrain([
            BrainReply("Sunny tomorrow, according to weather.com. Shall I read more, sir?"),
            BrainReply("Tomorrow: sunny and 12 degrees, sir."),
        ])
        agent = Agent(brain, ToolRegistry(list(found.values())), call_user="sir")
        agent.ask("search the web for weather in Dushanbe")
        self.assertEqual(agent.ask("yes please"), "Tomorrow: sunny and 12 degrees, sir.")
        self.assertEqual(net.calls[-1], (OLLAMA_FETCH_URL, {"url": "https://www.weather.com/dushanbe"}, {"Authorization": "Bearer abc"}))
        self.assertEqual(len(brain.seen), 2)  # one brain call per answer

    def test_yes_without_offer_is_left_to_the_brain(self):
        found, net = tools("abc")
        brain = ScriptedBrain([BrainReply("Hello, sir."), BrainReply("Very good, sir.")])
        agent = Agent(brain, ToolRegistry(list(found.values())), call_user="sir")
        agent.ask("hello")
        agent.ask("yes")
        self.assertEqual(net.calls, [])

    def test_warm_up_sends_the_same_instructions(self):
        class WarmBrain(ScriptedBrain):
            def warm_up(self, messages, tools):
                self.warmed = (messages, tools)

        found, _ = tools("abc")
        brain = WarmBrain([BrainReply("Hi.")])
        agent = Agent(brain, ToolRegistry(list(found.values())), call_user="sir")
        agent.warm_up().join()
        agent.ask("hi")
        warmed_messages, warmed_tools = brain.warmed
        self.assertEqual(warmed_messages[0].content, brain.seen[0][0].content)  # same system prompt = reused
        self.assertEqual(warmed_tools, agent.tools.schemas())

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
        agent.ask("will it rain at the weekend in Dushanbe")
        agent._offered_read_more = False  # brain-driven path
        self.assertEqual(agent.ask("go on then, read number one"), "Tomorrow will be sunny and 12 degrees.")
        self.assertEqual(net.calls[-1][0], OLLAMA_FETCH_URL)


if __name__ == "__main__":
    unittest.main()
