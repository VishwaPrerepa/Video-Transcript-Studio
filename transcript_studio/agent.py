"""Claude Managed Agents chat over a transcript.

The agent is defined in agents/transcript-agent/agent.md and synced with `ant apply`. Each
uploaded recording gets its own session. The agent loop runs on Anthropic's side; its custom
tools are answered here, against the in-memory transcript. Sessions use async tools, so the
agent can keep working while a call waits for the user's approval.
"""

from dataclasses import dataclass
import itertools
import json
import os
from pathlib import Path
from threading import Event, Lock, Thread
import time
from typing import Callable

from .transcript import Transcript, TranscriptError, clock

ROOT = Path(__file__).parent
LOCK_FILE = ROOT / "claude-lock.json"
APPROVAL_TIMEOUT = 15 * 60
TURN_TIMEOUT = 30 * 60
MAX_CLIPS = 20

READ_TOOLS = {"get_overview", "read_transcript", "search_transcript"}
WRITE_TOOLS = {"edit_segments", "rename_speaker", "assign_speaker", "set_chapters", "set_summary",
               "add_translation", "create_clip"}


class ToolError(ValueError):
    """The agent's input was not valid for the tool. The message is returned to the agent."""


@dataclass(frozen=True)
class AgentSettings:
    agent_id: str
    environment_id: str

    @classmethod
    def load(cls, lock_file: Path = LOCK_FILE) -> "AgentSettings | None":
        """Read the IDs from the environment, else from the claude-lock.json written by ant apply."""
        agent_id = os.environ.get("TRANSCRIPT_AGENT_ID", "")
        environment_id = os.environ.get("TRANSCRIPT_ENVIRONMENT_ID", "")
        if (not agent_id or not environment_id) and lock_file.is_file():
            resources = json.loads(lock_file.read_text()).get("resources", {})
            for path, entry in resources.items():
                normalized = path.replace("\\", "/")
                if normalized.endswith("transcript-agent/agent.md"):
                    agent_id = agent_id or entry.get("id", "")
                elif normalized.endswith("transcript-agent/environment.yaml"):
                    environment_id = environment_id or entry.get("id", "")
        return cls(agent_id, environment_id) if agent_id and environment_id else None


# ----- tool input checks -----
def _integer(data: dict, key: str, *, required: bool = True, low: int = 1, high: int | None = None):
    value = data.get(key)
    if value is None and not required:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(f"{key} must be a whole number.")
    if value < low or (high is not None and value > high):
        raise ToolError(f"{key} must be between {low} and {high}." if high else f"{key} must be at least {low}.")
    return value


def _number(data: dict, key: str, *, required: bool = True):
    value = data.get(key)
    if value is None and not required:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ToolError(f"{key} must be a number of seconds, 0 or more.")
    return float(value)


def _text(data: dict, key: str, *, limit: int, required: bool = True) -> str:
    value = data.get(key, "" if not required else None)
    if not isinstance(value, str) or (required and not value.strip()):
        raise ToolError(f"{key} must be non-empty text.")
    if len(value) > limit:
        raise ToolError(f"{key} must be at most {limit} characters.")
    return value


def _items(data: dict, key: str, *, limit: int) -> list[dict]:
    value = data.get(key)
    if not isinstance(value, list) or not value or not all(isinstance(item, dict) for item in value):
        raise ToolError(f"{key} must be a non-empty list of objects.")
    if len(value) > limit:
        raise ToolError(f"Send at most {limit} {key} per call.")
    return value


def _only(data, *keys: str) -> dict:
    if not isinstance(data, dict):
        raise ToolError("The tool input must be an object.")
    extra = set(data) - set(keys)
    if extra:
        raise ToolError(f"Unknown fields: {', '.join(sorted(extra))}.")
    return data


ClipMaker = Callable[[float, float, str], dict]


def run_tool(name: str, data, transcript: Transcript, make_clip: ClipMaker | None = None) -> tuple[str, str | None]:
    """Run one tool call. Returns (text for the agent, note for the user's chat log or None)."""
    if name == "get_overview":
        _only(data)
        return json.dumps(transcript.overview(), ensure_ascii=False), None
    if name == "read_transcript":
        data = _only(data, "first_id", "from_seconds", "to_seconds", "limit")
        result = transcript.read(first_id=_integer(data, "first_id", required=False),
                                 from_seconds=_number(data, "from_seconds", required=False),
                                 to_seconds=_number(data, "to_seconds", required=False),
                                 limit=_integer(data, "limit", required=False, high=400) or 200)
        footer = f"\n(next_id: {result['next_id']})" if result["next_id"] else "\n(end of transcript)"
        return ("\n".join(result["lines"]) or "(no segments in this range)") + footer, None
    if name == "search_transcript":
        data = _only(data, "query")
        result = transcript.search(_text(data, "query", limit=200))
        shown = len(result["lines"])
        header = f"{result['matches']} matching segments" + (f", first {shown} shown" if shown < result["matches"] else "")
        return header + ("\n" + "\n".join(result["lines"]) if shown else ""), None
    if name == "edit_segments":
        data = _only(data, "edits", "reason")
        reason = _text(data, "reason", limit=200, required=False).strip() or "Agent edit"
        edits = []
        for item in _items(data, "edits", limit=100):
            _only(item, "segment_id", "text")
            edits.append((_integer(item, "segment_id"), _text(item, "text", limit=2000)))
        changed = transcript.edit_segments(edits, f"Agent: {reason}")
        if not changed:
            return "No text changed: the new text matched the current text.", None
        ids = ", ".join(f"#{number}" for number in changed)
        return f"Updated segments {ids}.", f"{reason} ({len(changed)} segment{'s' * (len(changed) > 1)})"
    if name == "rename_speaker":
        data = _only(data, "speaker_id", "name")
        key, new = _text(data, "speaker_id", limit=20), _text(data, "name", limit=60)
        old = transcript.speaker_name(key)
        merged = transcript.rename_speaker(key, new)
        if merged:
            return (f"{key} had the same name as {merged}, so {key}'s lines now belong to {merged} "
                    f"({transcript.speaker_name(merged)}) and {key} is gone."), f"Merged {old or key} into {transcript.speaker_name(merged)}"
        return f"{key} is now called {new.strip()}.", f"Renamed {old or key} to {new.strip()}"
    if name == "assign_speaker":
        data = _only(data, "segment_id", "speaker_id")
        segment_id, key = _integer(data, "segment_id"), _text(data, "speaker_id", limit=20)
        transcript.assign_speaker(segment_id, key)
        return f"Segment #{segment_id} now belongs to {transcript.speaker_name(key)}.", \
            f"Moved #{segment_id} to {transcript.speaker_name(key)}"
    if name == "set_chapters":
        data = _only(data, "chapters")
        chapters = []
        for item in _items(data, "chapters", limit=50):
            _only(item, "start_seconds", "title")
            chapters.append((_number(item, "start_seconds"), _text(item, "title", limit=120)))
        transcript.set_chapters(chapters)
        return f"Saved {len(chapters)} chapters.", f"Set {len(chapters)} chapters"
    if name == "set_summary":
        data = _only(data, "summary")
        transcript.set_summary(_text(data, "summary", limit=6000))
        return "Saved the summary.", "Wrote the summary"
    if name == "add_translation":
        data = _only(data, "language", "lines")
        language = _text(data, "language", limit=12).strip()
        lines = []
        for item in _items(data, "lines", limit=150):
            _only(item, "segment_id", "text")
            lines.append((_integer(item, "segment_id"), _text(item, "text", limit=2000)))
        total = transcript.add_translation(language, lines)
        speech = sum(segment.kind == "speech" for segment in transcript.segments)
        return f"Saved {len(lines)} lines. The {language} track now covers {total} of {speech} speech segments.", \
            f"Translated {len(lines)} segments to {language}"
    if name == "create_clip":
        data = _only(data, "start_seconds", "end_seconds", "title")
        start, end = _number(data, "start_seconds"), _number(data, "end_seconds")
        title = _text(data, "title", limit=100).strip()
        if make_clip is None:
            raise ToolError("Clips are not available for this recording.")
        if not 1 <= end - start <= 600:
            raise ToolError("Clips must be between 1 second and 10 minutes long.")
        if end > transcript.duration + 0.5:
            raise ToolError(f"The recording ends at {transcript.duration:.1f} seconds.")
        if len(transcript.clips) >= MAX_CLIPS:
            raise ToolError(f"This recording already has {MAX_CLIPS} clips.")
        clip = make_clip(start, end, title)
        return f"Created clip {clip['id']} ({clock(start)}-{clock(end)}).", f"Cut clip \u201c{title}\u201d"
    raise ToolError(f"Unknown tool {name!r}.")


def context_block(transcript: Transcript) -> str:
    speakers = ", ".join(f"{key} ({name})" for key, name in transcript.speakers.items()) or "none detected"
    return (f"<recording>\nName: {transcript.name}\nLength: {clock(transcript.duration)}\n"
            f"Segments: {len(transcript.segments)}\nSpeakers: {speakers}\n"
            f"Languages: {', '.join(transcript.languages()) or 'unknown'}\n</recording>\n\n")


def _error_code(error) -> str:
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        details = (body.get("error") or {}).get("details") or {}
        return str(details.get("error_code", ""))
    return ""


class Conversation:
    """One chat with the agent about one transcript, backed by one Managed Agents session."""

    def __init__(self, client, settings: AgentSettings, transcript: Transcript,
                 make_clip: ClipMaker | None = None):
        self.client = client
        self.settings = settings
        self.transcript = transcript
        self.make_clip = make_clip
        self.lock = Lock()
        self.items: list[dict] = []
        self.session_id: str | None = None
        self.busy = False
        self.cancelled = False
        self.seen: set[str] = set()
        self.closed: set[str] = set()
        self.started: set[str] = set()
        self.asked: dict = {}
        self.approved: set[str] = set()
        self.decisions: dict[str, tuple[Event, list]] = {}
        self.tool_items: dict[str, dict] = {}

    # ----- chat log for the browser -----
    def _log(self, kind: str, **fields) -> dict:
        with self.lock:
            item = {"id": len(self.items) + 1, "kind": kind, **fields}
            self.items.append(item)
            return item

    def _update(self, item: dict, **fields) -> None:
        with self.lock:
            item.update(fields)
            item["version"] = item.get("version", 0) + 1

    def snapshot(self) -> dict:
        with self.lock:
            return {"items": [dict(item) for item in self.items], "busy": self.busy}

    # ----- user actions -----
    def send(self, text: str) -> None:
        text = text.strip()
        if not text:
            raise ValueError("Write a message first.")
        if len(text) > 8000:
            raise ValueError("Keep messages under 8000 characters.")
        with self.lock:
            if self.busy:
                raise RuntimeError("The agent is still working on your last message.")
            self.busy = True
        self._log("user", text=text)
        Thread(target=self._turn, args=(text,), daemon=True).start()

    def decide(self, call_id: str, allow: bool) -> None:
        with self.lock:
            waiting = self.decisions.get(call_id)
        if waiting is None:
            raise KeyError(call_id)
        event, answer = waiting
        answer.append(bool(allow))
        event.set()

    def stop(self) -> None:
        if self.session_id and self.busy:
            self._send({"type": "user.interrupt"})
            for event, answer in list(self.decisions.values()):
                answer.append(False)
                event.set()

    def close(self) -> None:
        """Stop serving calls. The session itself stays in the Console until you delete it."""
        self.cancelled = True
        self.stop()

    # ----- Managed Agents plumbing -----
    @property
    def sessions(self):
        return self.client.beta.sessions

    def _send(self, event: dict) -> None:
        import anthropic
        try:
            # Extra retries: a call waits until it has an answer.
            self.client.with_options(max_retries=10).beta.sessions.events.send(self.session_id, events=[event])
        except anthropic.APIError as error:
            self._log("notice", text=f"Could not send {event['type']} to the agent: {getattr(error, 'message', error)}")

    def _ensure_session(self) -> None:
        if self.session_id:
            return
        options = dict(agent=self.settings.agent_id, environment_id=self.settings.environment_id,
                       title=f"Transcript: {self.transcript.name}"[:200], metadata={"app": "transcript-studio"})
        import anthropic
        try:
            session = self.sessions.create(**options, async_tools={"type": "enabled"})
        except anthropic.BadRequestError as error:
            if _error_code(error) != "async_tools_unsupported":
                raise
            # The agent's model or the platform has no async tools: calls then block the agent.
            session = self.sessions.create(**options)
        self.session_id = session.id

    def _turn(self, text: str) -> None:
        import anthropic
        first = self.session_id is None
        try:
            self._ensure_session()
            message = (context_block(self.transcript) if first else "") + text
            for event in self.sessions.events.list(self.session_id, types=["session.status_idle"]):
                self.seen.add(event.id)  # an earlier turn's idle doesn't end this one
            self.sessions.events.send(self.session_id, events=[
                {"type": "user.message", "content": [{"type": "text", "text": message}]}])
            deadline = time.monotonic() + TURN_TIMEOUT
            while not self.cancelled:
                if time.monotonic() > deadline:
                    self._send({"type": "user.interrupt"})
                    self._log("notice", text="The agent took too long, so this turn was stopped.")
                    return
                try:
                    with self.sessions.events.stream(self.session_id) as stream:
                        # A stream sends only new events, so read the earlier ones from the history.
                        history = [event for event in self.sessions.events.list(self.session_id) if event.processed_at]
                        for event in history:
                            self._note_result(event)
                        if any(self._handle(event) for event in itertools.chain(history, stream)):
                            return
                except anthropic.APIError as error:
                    if getattr(error, "status_code", None) in (400, 401, 403, 404):
                        raise
                time.sleep(1)  # the stream failed or ended early: reconnect
        except anthropic.AuthenticationError:
            self._log("error", text="The server's Anthropic credentials were rejected. Check ANTHROPIC_API_KEY or `ant auth login`.")
        except anthropic.NotFoundError:
            self._log("error", text="The agent or environment was not found. Run `ant apply` and restart the app.")
        except anthropic.APIConnectionError:
            self._log("error", text="Could not reach the Claude API. Check the server's network connection.")
        except anthropic.APIError as error:
            self._log("error", text=f"The Claude API returned an error: {getattr(error, 'message', error)}")
        except Exception as error:  # keep the chat usable if anything unexpected happens
            self._log("error", text=f"The agent stopped unexpectedly: {error}")
        finally:
            with self.lock:
                self.busy = False

    def _note_result(self, event) -> None:
        if event.type == "user.custom_tool_result":
            self.closed.add(event.custom_tool_use_id)
        elif event.type in ("agent.tool_result", "user.tool_result"):
            self.closed.add(event.tool_use_id)
        elif event.type == "agent.mcp_tool_result":
            self.closed.add(event.mcp_tool_use_id)

    def _handle(self, event) -> bool:
        """Process one session event. Returns True when the turn is over."""
        event_id = getattr(event, "id", None)
        if event.type in ("event_start", "event_delta"):
            return False  # live previews share the ID of the event they preview
        if event_id is None or event_id in self.seen:
            return False
        if event.type == "user.tool_confirmation" and not event.processed_at:
            return False  # only queued; the processed echo follows
        self.seen.add(event_id)
        self._note_result(event)
        kind = event.type
        if kind in ("agent.tool_use", "agent.mcp_tool_use", "agent.custom_tool_use"):
            if event_id in self.closed:
                return False
            permission = event.evaluated_permission
            if kind != "agent.custom_tool_use":
                # This agent has no built-in or MCP tools; refuse anything that asks.
                if permission == "ask":
                    Thread(target=self._send, args=({"type": "user.tool_confirmation", "tool_use_id": event_id,
                                                     "result": "deny"},), daemon=True).start()
                return False
            item = self._tool_item(event)
            if permission == "ask":
                self.asked[event_id] = event
                Thread(target=self._confirm, args=(event, item), daemon=True).start()
            elif permission == "allow":
                self._start(event, item)
            else:
                self._update(item, status="denied", note="Blocked by the server's safety check.")
        elif kind == "user.tool_confirmation":
            call = self.asked.pop(event.tool_use_id, None)
            if call and event.result == "allow" and call.id not in self.closed:
                self._start(call, self.tool_items.get(call.id) or self._tool_item(call))
        elif kind == "agent.message":
            text = "".join(block.text for block in event.content if getattr(block, "type", "") == "text")
            if text.strip():
                self._log("agent", text=text)
        elif kind == "session.error":
            message = getattr(getattr(event, "error", None), "message", "") or "unknown error"
            self._log("notice", text=f"Session error: {message}")
        elif kind == "session.status_idle":
            details = getattr(event, "stop_details", None)
            if details is not None and getattr(details, "type", "") == "refusal":
                self._log("notice", text="Claude declined to continue with this request.")
            reason = event.stop_reason.type
            if reason == "retries_exhausted":
                self._log("error", text="The agent could not finish this turn. Try again.")
            elif reason == "budget_reached":
                self._log("error", text="This session reached its spending limit.")
            return reason != "requires_action"
        elif kind == "session.status_terminated":
            self._log("error", text="The agent session ended. Upload the recording again to start a new chat.")
            return True
        return False

    def _tool_item(self, call) -> dict:
        item = self.tool_items.get(call.id)
        if item is None:
            item = self._log("tool", call_id=call.id, name=call.name, input=call.input,
                             status="waiting" if call.evaluated_permission == "ask" else "running",
                             write=call.name in WRITE_TOOLS)
            self.tool_items[call.id] = item
        return item

    def _confirm(self, call, item: dict) -> None:
        signal, answer = Event(), []
        with self.lock:
            self.decisions[call.id] = (signal, answer)
        self._update(item, status="approval")
        signal.wait(APPROVAL_TIMEOUT)
        with self.lock:
            self.decisions.pop(call.id, None)
        allowed = bool(answer and answer[0]) and not self.cancelled
        if allowed:
            self.approved.add(call.id)
            self._update(item, status="running")
            self._send({"type": "user.tool_confirmation", "tool_use_id": call.id, "result": "allow"})
        else:
            self._update(item, status="denied", note="You declined this change.")
            self._send({"type": "user.tool_confirmation", "tool_use_id": call.id, "result": "deny",
                        "deny_message": "The user declined this change. Ask what they would like instead."})

    def _start(self, call, item: dict) -> None:
        if call.id in self.started:
            return  # the history and idle events can list a call more than once
        self.started.add(call.id)
        Thread(target=self._run, args=(call, item), daemon=True).start()

    def _run(self, call, item: dict) -> None:
        note = None
        try:
            if call.evaluated_permission == "ask" and call.id not in self.approved:
                raise PermissionError("the user did not approve this call")
            if call.id in self.closed or self.cancelled:
                self._update(item, status="denied", note="Stopped before it ran.")
                return
            text, note = run_tool(call.name, call.input, self.transcript, self.make_clip)
            is_error = False
        except (ToolError, TranscriptError, PermissionError) as error:
            text, is_error = f"{call.name} failed: {error}", True
        except Exception as error:
            text, is_error = f"{call.name} failed unexpectedly: {error}", True
        self._update(item, status="error" if is_error else "done", note=text if is_error else note,
                     revision=self.transcript.revision)
        self._send({"type": "user.custom_tool_result", "custom_tool_use_id": call.id,
                    "content": [{"type": "text", "text": text or "(no output)"}], "is_error": is_error})
