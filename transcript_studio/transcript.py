"""Timed, speaker-labelled transcript with undoable edits and caption exports."""

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import re
from threading import RLock

MAX_LINE = 42
MAX_CUE_SECONDS = 7.0
MIN_CUE_SECONDS = 0.8
HISTORY_LIMIT = 50
LANGUAGE_CODE = re.compile(r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})?$")


class TranscriptError(ValueError):
    """A request named a segment, speaker or value that the transcript cannot accept."""


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    speaker: str = ""
    language: str = ""
    kind: str = "speech"  # "speech" or "event" (laughter, music, applause...)
    words: list[Word] = field(default_factory=list)
    edited: bool = False


def timestamp(seconds: float, separator: str = ".") -> str:
    minutes, milliseconds = divmod(max(0, round(seconds * 1000)), 60000)
    hours, minutes = divmod(minutes, 60)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{milliseconds:03}"


def clock(seconds: float) -> str:
    """Short readable time, such as 4:05 or 1:02:09."""
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02}:{secs:02}" if hours else f"{minutes}:{secs:02}"


def spread_words(text: str, start: float, end: float) -> list[Word]:
    """Give each word a share of the span in proportion to its length."""
    tokens = text.split()
    if not tokens:
        return []
    weights = [len(token) + 1 for token in tokens]
    scale = max(end - start, 0.0) / sum(weights)
    words, position = [], start
    for token, weight in zip(tokens, weights):
        finish = position + weight * scale
        words.append(Word(token, round(position, 3), round(finish, 3)))
        position = finish
    words[-1].end = round(end, 3)
    return words


def wrap(text: str, width: int = MAX_LINE) -> str:
    """Break caption text into at most two balanced lines."""
    if len(text) <= width:
        return text
    words = text.split()
    best, best_score = text, None
    for split in range(1, len(words)):
        first, second = " ".join(words[:split]), " ".join(words[split:])
        score = max(len(first), len(second))
        if best_score is None or score < best_score:
            best, best_score = f"{first}\n{second}", score
    return best


def fits(text: str) -> bool:
    return all(len(line) <= MAX_LINE for line in wrap(text).split("\n"))


def escape_vtt(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Transcript:
    """Thread-safe transcript store. Every change records an undo snapshot."""

    def __init__(self, name: str, duration: float, segments: list[Segment], *,
                 speakers: dict[str, str] | None = None, has_video: bool = False):
        self.lock = RLock()
        self.name = name
        self.duration = float(duration)
        self.has_video = has_video
        self.segments = sorted(segments, key=lambda segment: (segment.start, segment.id))
        for number, segment in enumerate(self.segments, 1):
            segment.id = number
        found = []
        for segment in self.segments:
            if segment.speaker and segment.speaker not in found:
                found.append(segment.speaker)
        self.speakers = {key: (speakers or {}).get(key, f"Speaker {index}")
                         for index, key in enumerate(found, 1)}
        self.chapters: list[dict] = []
        self.summary = ""
        self.translations: dict[str, dict[int, str]] = {}
        self.clips: list[dict] = []
        self.revision = 0
        self.history: list[tuple[str, dict]] = []

    # ----- persistence of mutable state for undo -----
    def _state(self) -> dict:
        return deepcopy({
            "segments": self.segments, "speakers": self.speakers, "chapters": self.chapters,
            "summary": self.summary, "translations": self.translations,
        })

    def _record(self, label: str) -> None:
        self.history.append((label, self._state()))
        del self.history[:-HISTORY_LIMIT]

    def _changed(self) -> int:
        self.revision += 1
        return self.revision

    def undo(self) -> str:
        with self.lock:
            if not self.history:
                raise TranscriptError("There is nothing to undo.")
            label, state = self.history.pop()
            for key, value in state.items():
                setattr(self, key, value)
            self._changed()
            return label

    # ----- lookups -----
    def segment(self, segment_id) -> Segment:
        if isinstance(segment_id, bool) or not isinstance(segment_id, int):
            raise TranscriptError("Segment IDs are whole numbers.")
        if not 1 <= segment_id <= len(self.segments):
            raise TranscriptError(f"There is no segment {segment_id}. IDs run from 1 to {len(self.segments)}.")
        return self.segments[segment_id - 1]

    def speaker_name(self, key: str) -> str:
        return self.speakers.get(key, "")

    def line(self, segment: Segment) -> str:
        who = self.speaker_name(segment.speaker)
        prefix = f"{who}: " if who and segment.kind == "speech" else ""
        return f"[#{segment.id} {clock(segment.start)}-{clock(segment.end)}] {prefix}{segment.text}"

    def languages(self) -> list[str]:
        counts: dict[str, int] = {}
        for segment in self.segments:
            if segment.kind == "speech" and segment.language:
                counts[segment.language] = counts.get(segment.language, 0) + len(segment.text.split())
        return sorted(counts, key=counts.get, reverse=True)

    def stats(self) -> dict:
        with self.lock:
            talk: dict[str, float] = {}
            words: dict[str, int] = {}
            for segment in self.segments:
                if segment.kind != "speech":
                    continue
                talk[segment.speaker] = talk.get(segment.speaker, 0) + segment.end - segment.start
                words[segment.speaker] = words.get(segment.speaker, 0) + len(segment.text.split())
            spoken = sum(talk.values())
            return {
                "duration_seconds": round(self.duration, 1),
                "segments": len(self.segments),
                "words": sum(words.values()),
                "speaking_seconds": round(spoken, 1),
                "words_per_minute": round(sum(words.values()) / (spoken / 60)) if spoken else 0,
                "speakers": [
                    {"id": key, "name": name, "speaking_seconds": round(talk.get(key, 0), 1),
                     "share": round(talk.get(key, 0) / spoken, 3) if spoken else 0,
                     "words": words.get(key, 0)}
                    for key, name in self.speakers.items()
                ],
                "sound_events": sum(segment.kind == "event" for segment in self.segments),
            }

    def overview(self) -> dict:
        with self.lock:
            return {
                "name": self.name,
                "has_video": self.has_video,
                "languages": self.languages(),
                "summary": self.summary,
                "chapters": deepcopy(self.chapters),
                "translations": sorted(self.translations),
                "clips": [{key: clip[key] for key in ("id", "start", "end", "title")} for clip in self.clips],
                "stats": self.stats(),
            }

    def read(self, *, from_seconds: float | None = None, to_seconds: float | None = None,
             first_id: int | None = None, limit: int = 200) -> dict:
        with self.lock:
            chosen = self.segments
            if first_id is not None:
                self.segment(first_id)
                chosen = chosen[first_id - 1:]
            if from_seconds is not None:
                chosen = [segment for segment in chosen if segment.end > from_seconds]
            if to_seconds is not None:
                chosen = [segment for segment in chosen if segment.start < to_seconds]
            page = chosen[:limit]
            more = len(chosen) > len(page)
            return {
                "lines": [self.line(segment) for segment in page],
                "next_id": page[-1].id + 1 if more else None,
                "total_segments": len(self.segments),
            }

    def search(self, query: str, *, limit: int = 50) -> dict:
        query = query.strip()
        if not query:
            raise TranscriptError("Search for at least one character.")
        needle = query.casefold()
        with self.lock:
            hits = [segment for segment in self.segments
                    if needle in segment.text.casefold()
                    or needle in self.speaker_name(segment.speaker).casefold()]
            return {"matches": len(hits), "lines": [self.line(segment) for segment in hits[:limit]]}

    # ----- edits -----
    def edit_segments(self, edits: list[tuple[int, str]], label: str = "Edit text") -> list[int]:
        with self.lock:
            checked = []
            for segment_id, text in edits:
                segment = self.segment(segment_id)
                cleaned = " ".join(str(text).split())
                if not cleaned:
                    raise TranscriptError(f"Segment {segment_id} needs some text.")
                if len(cleaned) > 2000:
                    raise TranscriptError(f"The text for segment {segment_id} is too long.")
                checked.append((segment, cleaned))
            changes = [(segment, text) for segment, text in checked if text != segment.text]
            if not changes:
                return []
            self._record(label)
            for segment, text in changes:
                tokens = text.split()
                if len(tokens) == len(segment.words):
                    segment.words = [Word(token, word.start, word.end) for token, word in zip(tokens, segment.words)]
                else:
                    segment.words = spread_words(text, segment.start, segment.end)
                segment.text = text
                segment.edited = True
            self._changed()
            return [segment.id for segment, _ in changes]

    def rename_speaker(self, key: str, name: str) -> str | None:
        """Rename a speaker. Giving a speaker another speaker's name (any case) merges the two: its lines move
        to that speaker, which is returned, and it is removed."""
        name = " ".join(str(name).split())
        with self.lock:
            if key not in self.speakers:
                raise TranscriptError(f"There is no speaker {key!r}. Speakers: {', '.join(self.speakers) or 'none'}.")
            if not name or len(name) > 60:
                raise TranscriptError("Speaker names need 1 to 60 characters.")
            if self.speakers[key] == name:
                return None
            same = next((other for other, other_name in self.speakers.items()
                         if other != key and other_name.casefold() == name.casefold()), None)
            if same:
                self._record(f"Merge {self.speakers[key]} into {self.speakers[same]}")
                for segment in self.segments:
                    if segment.speaker == key:
                        segment.speaker = same
                del self.speakers[key]
                self._changed()
                return same
            self._record(f"Rename {self.speakers[key]}")
            self.speakers[key] = name
            self._changed()
            return None

    def assign_speaker(self, segment_id: int, key: str) -> None:
        with self.lock:
            segment = self.segment(segment_id)
            if key not in self.speakers:
                raise TranscriptError(f"There is no speaker {key!r}.")
            if segment.kind != "speech" or segment.speaker == key:
                return
            self._record(f"Change speaker of segment {segment_id}")
            segment.speaker = key
            self._changed()

    def set_chapters(self, chapters: list[tuple[float, str]]) -> None:
        cleaned = []
        for start, title in chapters:
            title = " ".join(str(title).split())
            if not title or len(title) > 120:
                raise TranscriptError("Chapter titles need 1 to 120 characters.")
            if not 0 <= start <= self.duration + 1:
                raise TranscriptError(f"Chapter start {start} is outside the recording.")
            cleaned.append({"start": round(float(start), 2), "title": title})
        cleaned.sort(key=lambda chapter: chapter["start"])
        with self.lock:
            self._record("Set chapters")
            self.chapters = cleaned
            self._changed()

    def set_summary(self, summary: str) -> None:
        summary = str(summary).strip()
        if len(summary) > 6000:
            raise TranscriptError("Keep the summary under 6000 characters.")
        with self.lock:
            self._record("Set summary")
            self.summary = summary
            self._changed()

    def add_translation(self, language: str, lines: list[tuple[int, str]]) -> int:
        if not LANGUAGE_CODE.match(language or ""):
            raise TranscriptError("Name the language with a code such as es, fr, hi or pt-BR.")
        with self.lock:
            checked = []
            for segment_id, text in lines:
                self.segment(segment_id)
                text = " ".join(str(text).split())
                if not text:
                    raise TranscriptError(f"The translation of segment {segment_id} is empty.")
                checked.append((segment_id, text))
            self._record(f"Translate to {language}")
            track = self.translations.setdefault(language, {})
            track.update(checked)
            self._changed()
            return len(track)

    def add_clip(self, clip: dict) -> None:
        with self.lock:
            self.clips.append(clip)
            self._changed()

    # ----- exports -----
    def cues(self, track: str = "original", *, speakers: bool = True, events: bool = True) -> list[tuple[float, float, str]]:
        """Readable caption cues: at most two lines of 42 characters and seven seconds."""
        with self.lock:
            if track != "original" and track not in self.translations:
                raise TranscriptError(f"There is no {track!r} translation.")
            cues = []
            previous_speaker = None
            for segment in self.segments:
                if segment.kind == "event":
                    if events:
                        cues.append((segment.start, segment.end, segment.text))
                    continue
                text = segment.text if track == "original" else self.translations[track].get(segment.id)
                if not text:
                    continue
                words = segment.words if track == "original" and segment.words else spread_words(text, segment.start, segment.end)
                label = ""
                if speakers and len(self.speakers) > 1 and segment.speaker != previous_speaker:
                    label = f"{self.speaker_name(segment.speaker)}: "
                previous_speaker = segment.speaker
                group: list[Word] = []
                for word in words:
                    candidate = label + " ".join(item.text for item in group + [word])
                    too_long = group and (not fits(candidate) or word.end - group[0].start > MAX_CUE_SECONDS)
                    if too_long:
                        cues.append(self._cue(group, label))
                        label = ""
                        group = []
                    group.append(word)
                    if group and re.search(r"[.!?]$", word.text) and word.end - group[0].start >= 2.5:
                        cues.append(self._cue(group, label))
                        label = ""
                        group = []
                if group:
                    cues.append(self._cue(group, label))
            # Extend very short cues where the next one leaves room, and never overlap.
            cues.sort(key=lambda cue: cue[0])
            fixed = []
            for index, (start, end, text) in enumerate(cues):
                following = cues[index + 1][0] if index + 1 < len(cues) else self.duration
                if end - start < MIN_CUE_SECONDS:
                    end = min(start + MIN_CUE_SECONDS, max(following, end))
                end = min(end, following) if following > start else end
                fixed.append((start, end, text))
            return fixed

    @staticmethod
    def _cue(words: list[Word], label: str) -> tuple[float, float, str]:
        return words[0].start, words[-1].end, wrap(label + " ".join(word.text for word in words))

    def export(self, fmt: str, track: str = "original", *, speakers: bool = True, events: bool = True) -> str:
        if fmt == "srt":
            blocks = [f"{number}\n{timestamp(start, ',')} --> {timestamp(end, ',')}\n{text}"
                      for number, (start, end, text) in enumerate(self.cues(track, speakers=speakers, events=events), 1)]
            return "\n\n".join(blocks) + "\n" if blocks else ""
        if fmt == "vtt":
            blocks = [f"{timestamp(start)} --> {timestamp(end)}\n{escape_vtt(text)}"
                      for start, end, text in self.cues(track, speakers=speakers, events=events)]
            return "WEBVTT\n\n" + "\n\n".join(blocks) + ("\n" if blocks else "")
        if fmt == "txt":
            return self._plain(track, speakers=speakers, events=events)
        if fmt == "md":
            return self._markdown(track, speakers=speakers, events=events)
        if fmt == "json":
            return json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"
        raise TranscriptError("Choose srt, vtt, txt, md or json.")

    def _paragraphs(self, track: str, events: bool):
        """Group consecutive speech by the same speaker into paragraphs."""
        if track != "original" and track not in self.translations:
            raise TranscriptError(f"There is no {track!r} translation.")
        groups: list[list[Segment]] = []
        for segment in self.segments:
            if segment.kind == "event" and not events:
                continue
            if groups and segment.kind == "speech" and groups[-1][-1].kind == "speech" \
                    and groups[-1][-1].speaker == segment.speaker and segment.start - groups[-1][-1].end < 2.5:
                groups[-1].append(segment)
            else:
                groups.append([segment])
        for group in groups:
            texts = [segment.text if track == "original" or segment.kind == "event"
                     else self.translations[track].get(segment.id, "") for segment in group]
            yield group, " ".join(text for text in texts if text)

    def _plain(self, track: str, *, speakers: bool, events: bool) -> str:
        with self.lock:
            lines = []
            for group, text in self._paragraphs(track, events):
                if not text:
                    continue
                who = self.speaker_name(group[0].speaker) if speakers and group[0].kind == "speech" else ""
                lines.append(f"[{clock(group[0].start)}] " + (f"{who}: " if who else "") + text)
            return "\n\n".join(lines) + ("\n" if lines else "")

    def _markdown(self, track: str, *, speakers: bool, events: bool) -> str:
        with self.lock:
            parts = [f"# {self.name}"]
            if self.summary:
                parts.append("## Summary\n\n" + self.summary)
            if self.chapters:
                parts.append("## Chapters\n\n" + "\n".join(
                    f"- **{clock(chapter['start'])}** {chapter['title']}" for chapter in self.chapters))
            body = []
            for group, text in self._paragraphs(track, events):
                if not text:
                    continue
                who = self.speaker_name(group[0].speaker) if speakers and group[0].kind == "speech" else ""
                body.append(f"**[{clock(group[0].start)}]** " + (f"**{who}:** " if who else "") + text)
            parts.append("## Transcript\n\n" + "\n\n".join(body))
            return "\n\n".join(parts) + "\n"

    def to_dict(self) -> dict:
        with self.lock:
            return {
                "name": self.name,
                "duration": self.duration,
                "has_video": self.has_video,
                "revision": self.revision,
                "languages": self.languages(),
                "speakers": dict(self.speakers),
                "segments": [asdict(segment) for segment in self.segments],
                "chapters": deepcopy(self.chapters),
                "summary": self.summary,
                "translations": {language: {str(key): value for key, value in track.items()}
                                 for language, track in self.translations.items()},
                "clips": [{key: clip[key] for key in ("id", "start", "end", "title")} for clip in self.clips],
                "undo": self.history[-1][0] if self.history else None,
            }
