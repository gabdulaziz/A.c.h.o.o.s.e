"""The thinking loop: question -> brain -> tools -> brain -> answer.

The confirmation gate lives here. Every tool marked Risk.CHANGE goes through
`confirm` before it runs, and nothing else can skip that check. READ and ACT
(harmless, like opening an app) tools run on their own.
"""

from __future__ import annotations

import re
import threading
from datetime import datetime
from typing import Any, Callable

from .brain import Brain, BrainStats, Message, ToolCall
from .tools import Risk, Tool, ToolError, ToolRegistry, Unsure

# Asked before any CHANGE tool runs. Return True only if the user said yes.
ConfirmFn = Callable[[Tool, dict[str, Any]], bool]
# Asks the user a plain yes/no question ("Did you mean Terminal?").
AskFn = Callable[[str], bool]
# Told about every tool step, so the screen can show what is happening.
ToolEventFn = Callable[[str, dict[str, Any], str], None]

SYSTEM_PROMPT = """You are Achoose, a private assistant on the user's own computer. Be warm and brief. Reply in the user's language.
Use a tool when the request needs facts from this computer or the user's own files (the time, a folder, a file, their documents), or the user clearly asks to save a note.
For greetings, general knowledge, advice or writing text, answer directly with no tool.
Never announce a tool ("Let me check..."); just call it.
Keep answers to a few sentences unless the user asks for more. Never repeat lists or file contents the user can already see.
Never invent file contents or results. If a tool fails or the user declines, say so.
You do not know the current time: for any question about the time, call get_current_time.{memory}
Today is {today}."""

MEMORY_PROMPT = """
You CAN search the user's own documents and notes ({folders}) with search_my_files.
For any question about the user's own files, notes, school work, projects or past work, call search_my_files first.
To count or list ALL documents of some kind ("how many labs", "all my PDFs about X"), use find_my_files instead.
To see or count what is inside one folder (videos, pictures, anything), use list_folder with the folder's name.
Answer from what it finds in 2 to 3 plain sentences (no headings or lists) and name the file. Give details only if the user asks.
Never say you cannot access the user's files."""

# Small models sometimes forget they can search. This spots that kind of answer.
NO_ACCESS = re.compile(
    r"\b(don'?t|do not|can'?t|cannot|can not|unable to|no way to)\s+(have\s+)?(direct\s+)?"
    r"(access|see|view|read|browse|look)",
    re.IGNORECASE,
)


COMPUTER_PROMPT = """
You can also control this computer: open and close apps, open files, folders and websites, delete (move to the Trash), lock, sleep, shut down or restart.
When the user asks for one of these, call the tool at once. The user is asked to confirm risky steps automatically, so never ask "are you sure" yourself.
To open a folder or file, call open_file_or_website with its path or just its name (e.g. Downloads); never open the Files app for that.
To delete, call move_to_trash with the full path or just the name the user said. Only to close open folders, close the app "Files"."""


WEB_PROMPT = """
You can search the internet with web_search. Use it for news, weather, prices, sports, recent events, who holds an office now, or when the user says search, look up or google.
Your own knowledge stops in 2024 and is often out of date: never answer a question about the present (current, latest, now, today) from memory; search first.
Answer from the search results in 1 to 2 plain sentences and say which website it came from (e.g. "according to bbc.com"). Use only facts written in the results; if they do not answer the question, say you could not find it.
Then ask "Shall I read more{sir}?". If the user says yes, call read_web_page with the result number and give the main points in at most 3 sentences. Never read out web addresses."""

# "Search the web for X", "google X", "look up X online": searched straight away,
# so a small brain can't forget to search. The brain then answers from the results.
SEARCH_COMMAND = re.compile(
    r"^\W*(?:(?:hey|hi|ok|okay|so|please|achoose|jarvis|can you|could you|would you)\W+)*"
    r"(?:"
    r"(?:search|look)\s+(?:on\s+)?(?:the\s+)?(?:web|internet|online|google)\s+(?:for|about)\s+(?P<q1>.+?)"
    r"|google\s+(?:for\s+)?(?P<q2>.+?)"
    r"|(?:search|look)\s+(?:up\s+|for\s+)?(?P<q3>.+?)\s+(?:online|on\s+(?:the\s+)?(?:web|internet|google))"
    r")(?:\s+(?:please|for me|sir))*\W*$",
    re.IGNORECASE,
)


# Questions about the present ("who is the current president of ...", "latest news",
# "weather tomorrow", "dollar rate"): the small brain tends to answer these from
# its old memory, so Achoose searches first, in code.
CURRENT_FACT = re.compile(
    r"\b(?:current(?:ly)?|latest|recent(?:ly)?|right now|nowadays|these days|today's"
    r"|this (?:week|month|year|season)|news|headlines?|weather|forecast|temperature outside"
    r"|prices?|costs? of|exchange rate|(?:dollar|euro|rouble|ruble|somoni|bitcoin) rate|rate of the"
    r"|scores?|who won|match result|election|president|prime minister|ceo of|in (?:20[2-9]\d))\b",
    re.IGNORECASE,
)
# ...but not when it is about the user's own things (files, notes, folders).
PERSONAL = re.compile(
    r"\b(?:my|mine|our|file|files|folder|folders|note|notes|document|documents|downloads|lab|labs|pdf)\b",
    re.IGNORECASE,
)
QUESTIONISH = re.compile(
    r"\?\s*$|^\W*(?:(?:hey|hi|ok|okay|so|please|achoose|jarvis)\W+)*"
    r"(?:who|what|what's|whats|when|where|which|how|is|are|was|were|did|does|do|will|tell me|give me|any)\b",
    re.IGNORECASE,
)
FILLER_START = re.compile(r"^\W*(?:(?:hey|hi|ok|okay|so|please|achoose|jarvis|sir)\W+)+", re.IGNORECASE)


def current_fact_question(text: str) -> str | None:
    """Search words if the text asks about the present world (not the user's own files)."""
    t = text.strip()
    if not (CURRENT_FACT.search(t) and QUESTIONISH.search(t)) or PERSONAL.search(t):
        return None
    return FILLER_START.sub("", t).strip(" ?.!,") or None


# "Yes" (and similar) after "Shall I read more?"
YES_READ_MORE = re.compile(
    r"^\W*(?:yes|yeah|yep|sure|ok|okay|please|go on|go ahead|read (?:it|more|on)|tell me more|more)\b[\w\s,.!']*$",
    re.IGNORECASE,
)

# Added to search results, so the brain answers from them right away.
FROM_RESULTS = (
    "\n\n(Answer in 1 to 2 sentences using ONLY facts written in these results, and name the website. "
    "If a part of the question is not answered in them, say you could not find it. Do not search again.)"
)
WEB_TOOLS = ("web_search", "read_web_page")

# Fact check: names in an answer that appear nowhere in the search results.
_NAME = re.compile(r"\b[A-Z][\w'’.-]*(?:\s+(?:[A-Z][\w'’.-]*|bin|al|de|van|von))*")
_NOT_NAMES = set(
    """a an the as at by for from in into of on to with and or but if so it its it's this that these those
    i i'm i've me my we you your he she they his her their there here what who which when where why how
    is are was were be been has have had do does did will would shall should can could may might must not no yes
    sir madam please thank thanks sorry hello hi okay ok note source sources according currently current latest
    today tomorrow yesterday now also however although while after before since until then than about over
    president prime minister king queen chancellor leader head state government republic united kingdom
    monday tuesday wednesday thursday friday saturday sunday january february march april may june july
    august september october november december wikipedia achoose search results read more""".split()
)


def unsupported_names(answer: str, evidence: str) -> list[str]:
    """Names (capitalised words) in the answer that the search results never mention."""
    seen = evidence.lower()
    missing: list[str] = []
    for m in _NAME.finditer(answer):
        words = [re.sub(r"(?:'s|’s|[.'’-])$", "", w) for w in m.group().split()]
        words = [w for w in words if len(w) > 2 and w.lower() not in _NOT_NAMES]
        at_start = not answer[: m.start()].strip() or answer[: m.start()].rstrip()[-1] in ".!?:"
        if at_start and len(m.group().split()) == 1:
            continue  # "Unfortunately, ..." is just the first word of a sentence
        if words and not all(w.lower() in seen for w in words):
            name = " ".join(words)
            if name not in missing:
                missing.append(name)
    return missing


def first_sentence(text: str) -> str:
    """'Rahmon is president. He was born ...' -> 'Rahmon is president.' (dates like '5 Oct.' are kept whole)."""
    m = re.search(r"^.+?[.!?](?=\s+[A-Z\"“(]|\s*$)", text.strip())
    return m.group(0) if m else text.strip()


def ready_answer(results: list[str], call_user: str = "", voice: bool = False) -> tuple[str, str] | None:
    """(short answer, the rest) made from the search service's own answers, if every part has one.

    The short answer keeps the first sentence of each part; the rest is told
    when the user says yes to "Shall I read more?"."""
    answers, sites = [], []
    for result in results:
        for section in result.split("Search results for '")[1:]:
            m = re.search(r"^Ready answer: (.+?)(?: \[([^\]]+)\])?$", section, re.MULTILINE)
            if not m:
                return None
            answers.append(m.group(1).strip())
            if m.group(2) and m.group(2) not in sites:
                sites.append(m.group(2))
    if not answers:
        return None
    sir = f", {call_user}" if call_user else ""
    source = ""
    if sites and not voice:  # website names are shown on screen, not read aloud
        named = sites[0] if len(sites) == 1 else ", ".join(sites[:-1]) + " and " + sites[-1]
        source = f" (Sources: {named}.)" if len(sites) > 1 else f" (Source: {named}.)"
    short = [first_sentence(a) for a in answers]
    rest = " ".join(a[len(f):].strip() for a, f in zip(answers, short) if a[len(f):].strip())
    return f"{' '.join(short)}{source} Shall I read more{sir}?", rest


def search_command(text: str) -> str | None:
    """The search words if the text plainly asks for a web search."""
    m = SEARCH_COMMAND.search(text.strip())
    if not m:
        return None
    query = next(g for g in (m.group("q1"), m.group("q2"), m.group("q3")) if g)
    return query.strip(" .,?!") or None


VOICE_PROMPT = """
Your answers are SPOKEN aloud: use at most 3 short sentences, no lists, no markdown, no file paths."""


# Questions about the current time/date. Small models guess the time, or misread
# 22:45 when turning it into words, so a plain "what time is it" is answered
# straight from the clock (CLOCK_QUESTION), and any other question that mentions
# the time gets the clock reading handed to the brain first (TIME_QUESTION).
CLOCK_QUESTION = re.compile(
    r"^\W*(?:(?:hey|hi|ok|okay|so|and|jarvis|achoose|please|tell me|can you tell me|do you know)\W+)*"
    r"(?:what(?:'s| is)? the (?P<t1>time|date)(?: (?:now|right now|today))?"
    r"|what (?P<t2>time) (?:is it|it is)(?: now| right now)?"
    r"|(?:the )?(?P<t4>time|date)(?: now| right now| please)?"
    r"|what (?P<d1>day|date) is (?:it|today)(?: today)?"
    r"|what(?:'s| is) today'?s (?P<d2>date)"
    r"|(?:the )?current (?P<t3>time|date))"
    r"\W*(?:please|sir)?\W*$",
    re.IGNORECASE,
)
TIME_QUESTION = re.compile(
    r"\bwhat(?:'s| is)? the (?:time|date)\b|\bwhat time\b|\btime is it\b|\bcurrent (?:time|date)\b"
    r"|\bwhat day is (?:it|today)\b|\bwhat(?:'s| is) today'?s date\b",
    re.IGNORECASE,
)


# "Open my Downloads folder", "open the Alparslan folder": opened straight away,
# without the brain (it sometimes opened the Files app instead, and this is faster).
OPEN_FOLDER = re.compile(
    r"^\W*(?:(?:hey|hi|ok|okay|so|please|achoose|jarvis|can you|could you|would you)\W+)*"
    r"open\s+(?:up\s+)?(?:my\s+|the\s+|a\s+)?(?P<name>[\w .'-]+?)\s+(?:folder|directory)"
    r"(?:\s+(?:in|inside|from)\s+(?:my\s+|the\s+)?[\w .'-]+?\s+(?:folder|directory))?"
    r"(?:\s+(?:please|for me|sir))*\W*$",
    re.IGNORECASE,
)
# "How many videos are inside the Alparslan folder (inside the Downloads folder)?",
# "What's in my Downloads folder?": answered by looking in the folder, without the brain.
FOLDER_QUESTION = re.compile(
    r"^\W*(?:(?:hey|hi|ok|okay|so|please|achoose|jarvis|tell me|can you tell me|could you tell me|"
    r"can you|could you|show me)\W+)*"
    r"(?:(?P<count>how many)|what(?:'s| is| are)?|which|list|show(?: me)?|count)\s+"
    r"(?P<what>.*?)\s*(?:(?:are|is|do i have|there|have i got|i have)\s+)*"
    r"(?:(?:found|stored|saved|kept)\s+)?(?:in|inside|within)\s+(?:my\s+|the\s+)?(?P<name>[\w .'-]+?)\s+(?:folder|directory)"
    r"(?:\s+(?:(?:that|which)\s+is\s+|located\s+|that's\s+)?(?:in|inside|from|under)\s+(?:my\s+|the\s+)?[\w .'-]+?\s+(?:folder|directory))?"
    r"(?:\s+(?:please|sir))*\W*$",
    re.IGNORECASE,
)
KIND_WORDS = (
    "videos", "video", "movies", "films", "pictures", "picture", "photos", "images", "pics", "music", "songs",
    "audio", "documents", "docs", "pdfs", "pdf", "archives", "zips", "folders", "files",
)


def folder_question(text: str) -> dict | None:
    """Arguments for list_folder if the text asks what is inside a folder."""
    m = FOLDER_QUESTION.search(text.strip())
    if not m:
        return None
    words = re.findall(r"[a-z]+", (m.group("what") or "").lower())
    kind = next((w for w in words if w in KIND_WORDS), "")
    kind = {"pdfs": "pdf", "zips": "archives"}.get(kind, kind)
    if m.group("count") and not kind:
        kind = "files" if "file" in " ".join(words) else ""
    return {"path": m.group("name").strip(), "only": kind, "_count": bool(m.group("count"))}


def build_system_prompt(
    memory_folders: str = "", call_user: str = "", voice: bool = False, computer: bool = False, web: bool = False
) -> str:
    extra = MEMORY_PROMPT.format(folders=memory_folders) if memory_folders else ""
    if computer:
        extra += COMPUTER_PROMPT
    if web:
        extra += WEB_PROMPT.replace("{sir}", f", {call_user}" if call_user else "")
    if call_user:
        extra += f"\nYou have the calm, polite, formal manner of a British butler. Address the user as '{call_user}' now and then. Never invent facts, times, places or offers: say only what you know or what a tool returned."
    if voice:
        extra += VOICE_PROMPT
    return SYSTEM_PROMPT.format(memory=extra, today=datetime.now().strftime("%A %d %B %Y"))


def clock_answer(now: datetime, asks_time: bool, call_user: str = "") -> str:
    """A spoken-style answer made from the clock, e.g. "It's 10:45 in the evening, sir. Today is Tuesday, 24 November."."""
    sir = f", {call_user}" if call_user else ""
    day = f"{now:%A}, {now.day} {now:%B}"
    if not asks_time:
        return f"Today is {day} {now.year}{sir}."
    hour12 = now.hour % 12 or 12
    if 5 <= now.hour < 12:
        part = "in the morning"
    elif 12 <= now.hour < 17:
        part = "in the afternoon"
    elif 17 <= now.hour < 21:
        part = "in the evening"
    else:
        part = "at night"
    if now.hour == 12 and now.minute == 0:
        when = "exactly noon"
    elif now.hour == 0 and now.minute == 0:
        when = "exactly midnight"
    else:
        when = f"{hour12}:{now.minute:02d} {part}"
    return f"It's {when}{sir}. Today is {day}."


def deny_all(tool: Tool, arguments: dict[str, Any]) -> bool:
    """Safe default when there is no one to ask."""
    return False


class Agent:
    def __init__(
        self,
        brain: Brain,
        tools: ToolRegistry,
        confirm: ConfirmFn = deny_all,
        on_tool: ToolEventFn | None = None,
        history_messages: int = 20,
        max_tool_rounds: int = 5,
        memory_folders: str = "",
        call_user: str = "",
        ask: AskFn | None = None,
    ) -> None:
        """memory_folders: e.g. "~/Documents, ~/Downloads" when search_my_files is available."""
        self.brain = brain
        self.tools = tools
        self.confirm = confirm
        self.on_tool = on_tool
        self.history_messages = history_messages
        self.max_tool_rounds = max_tool_rounds
        self.memory_folders = memory_folders
        self.call_user = call_user
        self.ask_user = ask or (lambda question: False)
        self.voice = False  # set True in voice mode: answers are spoken
        self._offered_read_more = False  # last answer asked "Shall I read more?"
        self._more = ""  # the rest of the last ready answer, for "yes, read more"
        self.history: list[Message] = []
        self.last_stats: list[BrainStats] = []
        self.last_source = ""

    def reset(self) -> None:
        self.history.clear()

    def ask(self, text: str, on_text: Callable[[str], None] | None = None) -> str:
        """Answer one message. on_text, if given, receives the answer as it is written."""
        self.history.append(Message("user", text))
        self._trim_history()
        self.last_stats = []
        self.last_source = "brain"  # who made the answer: brain, search, clock or computer
        clock = CLOCK_QUESTION.search(text.strip())
        if clock:
            asks_time = any(clock.group(g) and clock.group(g).lower() == "time" for g in ("t1", "t2", "t3", "t4"))
            answer = clock_answer(datetime.now(), asks_time, self.call_user)
            self.last_source = "clock"
            if on_text:
                on_text(answer)
            self.history.append(Message("assistant", answer))
            return answer
        folder = OPEN_FOLDER.search(text.strip())
        if folder and self.tools.get("open_file_or_website"):
            call = ToolCall("open_file_or_website", {"target": folder.group("name").strip() + " folder"})
            self.history.append(Message("assistant", "", tool_calls=[call]))
            result, ok = self._run_tool(call)
            self.history.append(Message("tool", result, tool_name=call.name))
            if ok:
                self.history.append(Message("assistant", "(The result above was shown to the user.)"))
                return result
            # Not found: the brain sees what went wrong and answers.
        look = folder_question(text) if self.tools.get("list_folder") else None
        if look and not folder:
            count_only = look.pop("_count")
            call = ToolCall("list_folder", look)
            self.history.append(Message("assistant", "", tool_calls=[call]))
            result, ok = self._run_tool(call)
            self.history.append(Message("tool", result, tool_name=call.name))
            if ok:
                self.history.append(Message("assistant", "(The result above was shown to the user.)"))
                # "How many ...?" gets just the number, not the whole list.
                return result.splitlines()[0] if count_only and look["only"] else result
        offered = self._offered_read_more
        self._offered_read_more = False
        if not offered:
            self._more = ""
        evidence: list[str] = []  # web results seen this turn, for the fact check
        if self.tools.get("web_search"):
            query = search_command(text) or current_fact_question(text)
            call = None
            if query:
                call = ToolCall("web_search", {"query": query})
            elif offered and YES_READ_MORE.search(text.strip()) and self._more:
                # The rest of the search service's answer: instant, no page download.
                more, self._more = self._more, ""
                sir = f", {self.call_user}" if self.call_user else ""
                return self._finish(
                    f"{more} Shall I read more from the website{sir}?" if self.tools.get("read_web_page") else more,
                    on_text=on_text,
                )
            elif offered and YES_READ_MORE.search(text.strip()) and self.tools.get("read_web_page"):
                call = ToolCall("read_web_page", {"page": "1"})
            if call:
                # Searched in code: the brain can't skip it or answer from old memory.
                self.history.append(Message("assistant", "", tool_calls=[call]))
                result, ok = self._run_tool(call)
                quick = ready_answer([result], self.call_user, self.voice) if ok and call.name == "web_search" else None
                if quick:
                    # The search service already answered: no slow brain call needed.
                    self.history.append(Message("tool", result, tool_name=call.name))
                    return self._finish(*quick, on_text=on_text)
                if ok:
                    evidence.append(result)
                    result += FROM_RESULTS if call.name == "web_search" else (
                        "\n\n(Give the main points of this page in at most 3 sentences.)"
                    )
                self.history.append(Message("tool", result, tool_name=call.name))
        if TIME_QUESTION.search(text) and self.tools.get("get_current_time"):
            call = ToolCall("get_current_time", {})
            self.history.append(Message("assistant", "", tool_calls=[call]))
            result, _ = self._run_tool(call)
            self.history.append(Message("tool", result, tool_name=call.name))

        safety_net = bool(self.memory_folders) and self.tools.get("search_my_files") is not None
        for round_no in range(self.max_tool_rounds + 1):
            # While the safety net may still trigger, hold back the start of the answer.
            hold = _HoldBack(on_text) if (on_text and safety_net and round_no == 0) else None
            sink = hold.feed if hold else on_text
            extra = {"on_text": sink} if sink else {}
            reply = self.brain.chat(self._messages(), self.tools.schemas(), **extra)
            self.last_stats.append(reply.stats)

            if round_no == 0 and safety_net and not reply.tool_calls and NO_ACCESS.search(reply.content):
                # The brain claimed it can't see the user's files. It can: search for it.
                call = ToolCall("search_my_files", {"query": text})
                self.history.append(Message("assistant", "", tool_calls=[call]))
                result, _ = self._run_tool(call)
                self.history.append(Message("tool", result, tool_name=call.name))
                continue
            if hold:
                hold.flush()

            if not reply.tool_calls:
                content = reply.content
                if evidence:
                    missing = unsupported_names(content, "\n".join([text, *evidence]))
                    if missing:
                        sir = f", {self.call_user}" if self.call_user else ""
                        note = (
                            f" Note{sir}: I could not confirm {', '.join(missing)} in the search results, "
                            "so please treat that as unsure."
                        )
                        if on_text:
                            on_text(note)
                        content += note
                self.history.append(Message("assistant", content))
                self._offered_read_more = "read more" in content.lower()
                return content
            self.history.append(Message("assistant", reply.content, tool_calls=reply.tool_calls))
            shown: list[str] = []
            searched: list[str] = []
            for call in reply.tool_calls:
                result, ok = self._run_tool(call)
                self.history.append(Message("tool", result, tool_name=call.name))
                tool = self.tools.get(call.name)
                shown.append(result if ok and tool and tool.show_directly else "")
                if ok and call.name in WEB_TOOLS:
                    evidence.append(result)
                    if call.name == "web_search":
                        searched.append(result)
            if searched and len(searched) == len(reply.tool_calls):
                quick = ready_answer(searched, self.call_user, self.voice)
                if quick:
                    return self._finish(*quick, on_text=on_text)
            if all(shown):
                # Every result can be shown as it is: skip the slow re-writing step.
                # The brain still has the results in the history for follow-ups.
                self.history.append(Message("assistant", "(The result above was shown to the user.)"))
                return "\n\n".join(shown)

        answer = "I stopped because that took too many steps. Could you ask in a simpler way?"
        self.history.append(Message("assistant", answer))
        return answer

    def _finish(self, answer: str, more: str = "", on_text: Callable[[str], None] | None = None) -> str:
        """Give an answer made in code (not written by the brain). `more` is told on "yes, read more"."""
        self.last_source = "search"
        self._more = more
        if on_text:
            on_text(answer)
        self.history.append(Message("assistant", answer))
        self._offered_read_more = "read more" in answer.lower()
        return answer

    def warm_up(self) -> threading.Thread | None:
        """Let the brain read its long instructions now, in the background.

        Reading them (~2,000 words) takes about a minute on a laptop processor.
        Ollama remembers what it last read, so afterwards each question only
        costs the new words. Call again if the instructions change (voice mode)."""
        warm = getattr(self.brain, "warm_up", None)
        if warm is None:
            return None
        messages = [*self._messages(), Message("user", "hello")]
        schemas = self.tools.schemas()

        def run() -> None:
            try:
                warm(messages, schemas)
            except Exception:  # noqa: BLE001 - a failed warm-up only means a slower first answer
                pass

        thread = threading.Thread(target=run, name="achoose-warm-up", daemon=True)
        thread.start()
        return thread

    # ---- internals ----------------------------------------------------

    def _run_tool(self, call: ToolCall, guessed: bool = False) -> tuple[str, bool]:
        """Run one tool through the safety gate. Returns (result, worked)."""
        ok = False
        tool = self.tools.get(call.name)
        if tool is None:
            result = f"Error: there is no tool called '{call.name}'."
        else:
            try:
                if tool.check:
                    tool.check(**call.arguments)
                if tool.risk.asks_first and not self.confirm(tool, call.arguments):
                    result = "The user declined this action. It was NOT done."
                else:
                    result = tool.run(**call.arguments)
                    ok = True
            except Unsure as unsure:
                # Close but not exact (an accent or a mis-heard word): ask, don't fail.
                if not guessed and self.ask_user(unsure.question):
                    better = {**call.arguments, **unsure.arguments}  # keep the other choices (e.g. "videos")
                    return self._run_tool(ToolCall(call.name, better), guessed=True)
                result = f"Error: {unsure} The user said no, that is not what they meant."
            except ToolError as err:
                result = f"Error: {err}"
            except TypeError as err:  # wrong or missing arguments from the model
                result = f"Error: wrong arguments for {call.name}: {err}"
            except OSError as err:
                result = f"Error: {err.strerror or err}"
        if self.on_tool:
            self.on_tool(call.name, call.arguments, result)
        return result, ok

    def _messages(self) -> list[Message]:
        computer = self.tools.get("open_app") is not None
        web = self.tools.get("web_search") is not None
        system = build_system_prompt(self.memory_folders, self.call_user, self.voice, computer, web)
        return [Message("system", system), *self.history]

    def _trim_history(self) -> None:
        """Keep the last N messages, always starting at a user message."""
        if len(self.history) <= self.history_messages:
            return
        cut = len(self.history) - self.history_messages
        while cut < len(self.history) and self.history[cut].role != "user":
            cut += 1
        self.history = self.history[cut:]


class _HoldBack:
    """Holds the first part of a streamed answer until we know it is not an
    "I can't access your files" reply that the safety net will replace."""

    LIMIT = 160

    def __init__(self, on_text: Callable[[str], None]) -> None:
        self.on_text = on_text
        self.buffer = ""
        self.released = False

    def feed(self, piece: str) -> None:
        if self.released:
            self.on_text(piece)
            return
        self.buffer += piece
        if NO_ACCESS.search(self.buffer):
            return  # keep holding; the answer will probably be replaced
        if len(self.buffer) >= self.LIMIT:
            self.flush()

    def flush(self) -> None:
        if not self.released:
            self.released = True
            if self.buffer:
                self.on_text(self.buffer)
