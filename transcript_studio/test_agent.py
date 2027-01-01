"""Offline tests for the agent's tools and its Managed Agents event loop, with a fake API client."""

import json
from pathlib import Path
import queue
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .agent import READ_TOOLS, WRITE_TOOLS, AgentSettings, Conversation, ToolError, context_block, run_tool
from .transcript import Segment, Transcript, TranscriptError, spread_words

AGENT_FILE = Path(__file__).parent / "agents" / "transcript-agent" / "agent.md"


def sample() -> Transcript:
    lines = [("Hi, I'm Dana from the product team.", "S1"), ("And I'm Lee. Let's talk about cloud cost.", "S2"),
             ("Our bill fell by thirty percent.", "S1")]
    segments = [Segment(0, index * 5.0, index * 5.0 + 4.0, text, speaker, "en",
                        words=spread_words(text, index * 5.0, index * 5.0 + 4.0))
                for index, (text, speaker) in enumerate(lines)]
    return Transcript("Team sync", 15.0, segments)


class ToolTests(unittest.TestCase):
    def test_agent_file_declares_exactly_the_served_tools(self):
        declared = set()
        for line in AGENT_FILE.read_text().splitlines():
            if line.strip().startswith("name: ") and line.startswith("    name: "):
                declared.add(line.split("name: ", 1)[1].strip())
        self.assertEqual(declared, READ_TOOLS | WRITE_TOOLS)

    def test_read_tools(self):
        transcript = sample()
        overview = json.loads(run_tool("get_overview", {}, transcript)[0])
        self.assertEqual(overview["stats"]["segments"], 3)
        text, note = run_tool("read_transcript", {"limit": 2}, transcript)
        self.assertIn("[#1 0:00-0:04] Speaker 1: Hi, I'm Dana", text)
        self.assertTrue(text.endswith("(next_id: 3)"))
        self.assertIsNone(note)
        self.assertTrue(run_tool("read_transcript", {"first_id": 3}, transcript)[0].endswith("(end of transcript)"))
        self.assertTrue(run_tool("search_transcript", {"query": "cost"}, transcript)[0].startswith("1 matching segments"))

    def test_write_tools_change_the_transcript_and_report_a_note(self):
        transcript = sample()
        text, note = run_tool("edit_segments", {"edits": [{"segment_id": 3, "text": "Our bill fell by 30%."}],
                                                "reason": "Use numerals"}, transcript)
        self.assertEqual((text, note), ("Updated segments #3.", "Use numerals (1 segment)"))
        self.assertEqual(transcript.undo(), "Agent: Use numerals")
        self.assertIn("Dana", run_tool("rename_speaker", {"speaker_id": "S1", "name": "Dana"}, transcript)[1])
        run_tool("assign_speaker", {"segment_id": 3, "speaker_id": "S2"}, transcript)
        self.assertEqual(transcript.segments[2].speaker, "S2")
        run_tool("set_chapters", {"chapters": [{"start_seconds": 0, "title": "Intros"},
                                               {"start_seconds": 5, "title": "Costs"}]}, transcript)
        self.assertEqual([chapter["title"] for chapter in transcript.chapters], ["Intros", "Costs"])
        run_tool("set_summary", {"summary": "Costs fell."}, transcript)
        self.assertEqual(transcript.summary, "Costs fell.")
        text, _ = run_tool("add_translation", {"language": "es", "lines": [{"segment_id": 1, "text": "Hola, soy Dana."}]},
                           transcript)
        self.assertIn("covers 1 of 3", text)

    def test_clips_are_validated_before_cutting(self):
        transcript = sample()
        made = []

        def make(start, end, title):
            clip = {"id": "c1", "start": start, "end": end, "title": title, "file": "/tmp/x.mp4"}
            made.append(clip)
            transcript.add_clip(clip)
            return clip

        self.assertIn("Created clip c1 (0:05-0:09)",
                      run_tool("create_clip", {"start_seconds": 5, "end_seconds": 9, "title": "Cost"}, transcript, make)[0])
        for bad in ({"start_seconds": 5, "end_seconds": 5.5, "title": "x"},
                    {"start_seconds": 0, "end_seconds": 40, "title": "x"},
                    {"start_seconds": 0, "end_seconds": 4, "title": ""}):
            with self.assertRaises(ToolError):
                run_tool("create_clip", bad, transcript, make)
        with self.assertRaises(ToolError):
            run_tool("create_clip", {"start_seconds": 0, "end_seconds": 4, "title": "x"}, transcript, None)
        self.assertEqual(len(made), 1)

    def test_bad_inputs_become_tool_errors(self):
        transcript = sample()
        cases = [
            ("read_transcript", {"limit": 0}), ("read_transcript", {"first_id": "2"}), ("read_transcript", {"extra": 1}),
            ("search_transcript", {}), ("edit_segments", {"edits": [], "reason": "x"}),
            ("edit_segments", {"edits": [{"segment_id": 1}], "reason": "x"}),
            ("set_chapters", {"chapters": [{"start_seconds": -1, "title": "x"}]}),
            ("get_overview", "nope"), ("delete_everything", {}),
        ]
        for name, data in cases:
            with self.subTest(name=name, data=data), self.assertRaises((ToolError, TranscriptError)):
                run_tool(name, data, transcript)

    def test_context_block(self):
        block = context_block(sample())
        self.assertIn("Speakers: S1 (Speaker 1), S2 (Speaker 2)", block)
        self.assertIn("Length: 0:15", block)


class SettingsTests(unittest.TestCase):
    def test_reads_ids_from_the_lock_file(self):
        with TemporaryDirectory() as folder, patch.dict("os.environ", {}, clear=True):
            lock = Path(folder) / "claude-lock.json"
            lock.write_text(json.dumps({"resources": {
                "./agents/transcript-agent/agent.md": {"id": "agent_1"},
                "./agents/transcript-agent/environment.yaml": {"id": "env_1"},
            }}))
            self.assertEqual(AgentSettings.load(lock), AgentSettings("agent_1", "env_1"))
            self.assertIsNone(AgentSettings.load(Path(folder) / "missing.json"))

    def test_environment_overrides(self):
        with patch.dict("os.environ", {"TRANSCRIPT_AGENT_ID": "agent_x", "TRANSCRIPT_ENVIRONMENT_ID": "env_x"}):
            self.assertEqual(AgentSettings.load(Path("/missing")), AgentSettings("agent_x", "env_x"))


# ----- fake Managed Agents API -----
def event(kind, **fields):
    fields.setdefault("processed_at", "2026-01-01T00:00:00Z")
    return SimpleNamespace(type=kind, **fields)


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def idle(reason="end_turn"):
    return dict(stop_reason=SimpleNamespace(type=reason), stop_details=None)


class FakeServer:
    """Plays a scripted agent: reacts to what the client sends by emitting session events."""

    def __init__(self, script):
        self.script = script
        self.log, self.sent, self.created = [], [], []
        self.live: queue.Queue = queue.Queue()
        self.ids = iter(range(1, 10_000))
        self.lock = threading.Lock()

    def emit(self, kind, **fields):
        with self.lock:
            item = event(kind, id=f"sevt_{next(self.ids)}", **fields)
            self.log.append(item)
        self.live.put(item)
        return item

    # client surface
    @property
    def beta(self):
        return self

    @property
    def sessions(self):
        return self

    @property
    def events(self):
        return self

    def with_options(self, **_options):
        return self

    def create(self, **options):
        self.created.append(options)
        if getattr(self.script, "refuse_async", False) and "async_tools" in options:
            import anthropic
            import httpx2
            request = httpx2.Request("POST", "https://api.anthropic.com/v1/sessions")
            response = httpx2.Response(400, request=request)
            raise anthropic.BadRequestError("async tools unsupported", response=response, body={
                "error": {"type": "invalid_request_error", "details": {"error_code": "async_tools_unsupported"}}})
        return SimpleNamespace(id="sesn_1")

    def send(self, session_id, events):
        for sent in events:
            self.sent.append(sent)
            self.script(self, sent)

    def list(self, session_id, types=None):
        with self.lock:
            return [item for item in self.log if types is None or item.type in types]

    def stream(self, session_id):
        server = self

        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def __iter__(self):
                while True:
                    try:
                        yield server.live.get(timeout=3)
                    except queue.Empty:
                        return  # quiet stream ends; the client reconnects

        return Stream()


def wait_until(condition, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


class ConversationTests(unittest.TestCase):
    settings = AgentSettings("agent_1", "env_1")

    def test_allowed_tool_call_runs_and_the_reply_is_logged(self):
        def script(server, sent):
            if sent["type"] == "user.message":
                server.emit("user.message", content=[text_block(sent["content"][0]["text"])])
                server.emit("session.status_running")
                server.emit("agent.custom_tool_use", name="rename_speaker", evaluated_permission="allow",
                            input={"speaker_id": "S1", "name": "Dana"})
            elif sent["type"] == "user.custom_tool_result":
                server.emit("user.custom_tool_result", custom_tool_use_id=sent["custom_tool_use_id"],
                            content=sent["content"], is_error=sent["is_error"])
                server.emit("agent.message", content=[text_block("Speaker 1 is Dana (#1, 0:00).")])
                server.emit("session.status_idle", **idle())

        server = FakeServer(script)
        transcript = sample()
        chat = Conversation(server, self.settings, transcript)
        chat.send("Who is speaker 1?")
        self.assertTrue(wait_until(lambda: not chat.busy))
        self.assertEqual(transcript.speakers["S1"], "Dana")
        self.assertEqual(server.created[0]["async_tools"], {"type": "enabled"})
        first = server.sent[0]["content"][0]["text"]
        self.assertTrue(first.startswith("<recording>") and first.endswith("Who is speaker 1?"))
        result = next(item for item in server.sent if item["type"] == "user.custom_tool_result")
        self.assertFalse(result["is_error"])
        kinds = [(item["kind"], item.get("status")) for item in chat.snapshot()["items"]]
        self.assertEqual(kinds, [("user", None), ("tool", "done"), ("agent", None)])

        # A second turn reuses the session and does not resend the recording context.
        chat.send("Thanks")
        self.assertTrue(wait_until(lambda: not chat.busy))
        self.assertEqual(len(server.created), 1)
        messages = [item for item in server.sent if item["type"] == "user.message"]
        self.assertEqual(messages[-1]["content"][0]["text"], "Thanks")

    def test_ask_waits_for_the_user_and_runs_only_after_the_echo(self):
        def script(server, sent):
            if sent["type"] == "user.message":
                server.emit("agent.custom_tool_use", name="set_summary", evaluated_permission="ask",
                            input={"summary": "Costs fell 30%."})
                server.emit("session.status_idle", **idle("requires_action"))
            elif sent["type"] == "user.tool_confirmation":
                # Queued first, then processed: only the processed echo may start the tool.
                server.emit("user.tool_confirmation", tool_use_id=sent["tool_use_id"], result=sent["result"],
                            processed_at=None)
                server.emit("user.tool_confirmation", tool_use_id=sent["tool_use_id"], result=sent["result"])
                if sent["result"] == "deny":
                    server.emit("session.status_idle", **idle())
            elif sent["type"] == "user.custom_tool_result":
                server.emit("user.custom_tool_result", custom_tool_use_id=sent["custom_tool_use_id"],
                            content=sent["content"], is_error=False)
                server.emit("agent.message", content=[text_block("Saved.")])
                server.emit("session.status_idle", **idle())

        for allow in (True, False):
            with self.subTest(allow=allow):
                server = FakeServer(script)
                transcript = sample()
                chat = Conversation(server, self.settings, transcript)
                chat.send("Summarise")
                self.assertTrue(wait_until(lambda: chat.decisions))
                tool = next(item for item in chat.snapshot()["items"] if item["kind"] == "tool")
                self.assertEqual(tool["status"], "approval")
                self.assertEqual(transcript.summary, "", "nothing runs before the user answers")
                chat.decide(tool["call_id"], allow)
                self.assertTrue(wait_until(lambda: not chat.busy))
                confirmation = next(item for item in server.sent if item["type"] == "user.tool_confirmation")
                self.assertEqual(confirmation["result"], "allow" if allow else "deny")
                self.assertEqual(transcript.summary, "Costs fell 30%." if allow else "")
                results = [item for item in server.sent if item["type"] == "user.custom_tool_result"]
                self.assertEqual(len(results), 1 if allow else 0, "a call runs at most once")

    def test_server_denied_calls_do_not_run(self):
        def script(server, sent):
            if sent["type"] == "user.message":
                server.emit("agent.custom_tool_use", name="set_summary", evaluated_permission="deny",
                            input={"summary": "x"})
                server.emit("agent.message", content=[text_block("I could not save that.")])
                server.emit("session.status_idle", **idle())

        server = FakeServer(script)
        transcript = sample()
        chat = Conversation(server, self.settings, transcript)
        chat.send("Summarise")
        self.assertTrue(wait_until(lambda: not chat.busy))
        self.assertEqual(transcript.summary, "")
        self.assertFalse([item for item in server.sent if item["type"] == "user.custom_tool_result"])
        self.assertEqual(chat.snapshot()["items"][1]["status"], "denied")

    def test_tool_errors_are_returned_to_the_agent(self):
        def script(server, sent):
            if sent["type"] == "user.message":
                server.emit("agent.custom_tool_use", name="read_transcript", evaluated_permission="allow",
                            input={"first_id": 99})
            elif sent["type"] == "user.custom_tool_result":
                server.emit("session.status_idle", **idle())

        server = FakeServer(script)
        chat = Conversation(server, self.settings, sample())
        chat.send("Read")
        self.assertTrue(wait_until(lambda: not chat.busy))
        result = next(item for item in server.sent if item["type"] == "user.custom_tool_result")
        self.assertTrue(result["is_error"])
        self.assertIn("There is no segment 99", result["content"][0]["text"])

    def test_reconnect_after_a_quiet_stream_does_not_rerun_calls(self):
        def script(server, sent):
            if sent["type"] == "user.message":
                server.emit("agent.custom_tool_use", name="get_overview", evaluated_permission="allow", input={})
            elif sent["type"] == "user.custom_tool_result":
                server.emit("user.custom_tool_result", custom_tool_use_id=sent["custom_tool_use_id"],
                            content=sent["content"], is_error=False)

                def later():
                    time.sleep(3.5)  # longer than the fake stream's quiet timeout
                    server.emit("agent.message", content=[text_block("Done.")])
                    server.emit("session.status_idle", **idle())
                threading.Thread(target=later, daemon=True).start()

        server = FakeServer(script)
        chat = Conversation(server, self.settings, sample())
        chat.send("Overview")
        self.assertTrue(wait_until(lambda: not chat.busy, timeout=15))
        self.assertEqual(len([item for item in server.sent if item["type"] == "user.custom_tool_result"]), 1)
        self.assertEqual(chat.snapshot()["items"][-1]["text"], "Done.")

    def test_falls_back_when_async_tools_are_unsupported(self):
        def script(server, sent):
            if sent["type"] == "user.message":
                server.emit("agent.message", content=[text_block("Hello.")])
                server.emit("session.status_idle", **idle())
        script.refuse_async = True
        server = FakeServer(script)
        chat = Conversation(server, self.settings, sample())
        chat.send("Hi")
        self.assertTrue(wait_until(lambda: not chat.busy))
        self.assertEqual(len(server.created), 2)
        self.assertNotIn("async_tools", server.created[1])
        self.assertEqual(chat.snapshot()["items"][-1]["text"], "Hello.")

    def test_one_turn_at_a_time(self):
        def script(server, sent):
            pass  # never answers

        chat = Conversation(FakeServer(script), self.settings, sample())
        chat.send("First")
        with self.assertRaises(RuntimeError):
            chat.send("Second")
        with self.assertRaises(ValueError):
            Conversation(FakeServer(script), self.settings, sample()).send("   ")
        chat.close()


if __name__ == "__main__":
    unittest.main()
