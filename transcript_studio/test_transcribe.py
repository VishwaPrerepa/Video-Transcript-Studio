"""Offline tests for the speech pipeline. Models are replaced with stubs; FFmpeg is required."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from . import transcribe
from .media import SAMPLE_RATE, MediaError, decode_audio
from .transcript import Word
from . import transcribe as transcribe_module
from .transcribe import (SPEAKER_MODEL, SPEAKER_THRESHOLD, Engine, SpeakerSeparator, align_words, find_turns, fill_gaps, take_agreed, parakeet_words, clean_text, limit_length, merge_close, merge_minor_speakers, regroup_speakers, smooth_labels, speech_spans, join_letters, split_by_speaker, Turn, sound_spans, speaker_for,
                         split_at_turns, widen)


def tone(seconds: float, level: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (level * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def turn(start, end, speaker):
    return SimpleNamespace(start=start, end=end, speaker=speaker)


def voices_at(centers, who, size=4, noise=0.0, seed=0):
    """Unit fingerprints: window i belongs to speaker who(centre)."""
    rng = np.random.default_rng(seed)
    vectors = np.zeros((len(centers), size))
    for i, center in enumerate(centers):
        vectors[i, who(center)] = 1.0
    vectors += noise * rng.standard_normal(vectors.shape)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class RegroupTests(unittest.TestCase):
    def test_a_quick_reply_inside_one_turn_gets_its_own_speaker(self):
        # the separator heard one speaker from 0 to 10 s; the voices say 4 to 6 s is someone else,
        # whose voice it also heard from 12 to 16 s
        turns = [Turn(0.0, 10.0, 0), Turn(12.0, 16.0, 1)]
        centers = np.concatenate([np.arange(0.25, 10.0, 0.25), np.arange(12.25, 16.0, 0.25)])
        voices = voices_at(centers, lambda c: 1 if 4.0 <= c < 6.0 or c > 11 else 0, noise=0.05)
        result = regroup_speakers(turns, centers, voices)
        self.assertEqual(len({t.speaker for t in result}), 2)
        first = [t for t in result if t.start < 10]
        self.assertEqual([t.speaker for t in first], [first[0].speaker, first[1].speaker, first[0].speaker])
        self.assertAlmostEqual(first[1].start, 4.0, delta=0.25)
        self.assertAlmostEqual(first[1].end, 6.0, delta=0.25)
        self.assertEqual({t.speaker for t in result if t.start >= 12}, {first[1].speaker})

    def test_speech_times_are_kept_and_one_voice_stays_one_speaker(self):
        turns = [Turn(0.0, 3.0, 0), Turn(2.5, 5.0, 1), Turn(8.0, 9.0, 1)]
        centers = np.concatenate([np.arange(0.25, 5.0, 0.25), np.arange(8.25, 9.0, 0.25)])
        result = regroup_speakers(turns, centers, voices_at(centers, lambda c: 0, noise=0.05))
        self.assertEqual({t.speaker for t in result}, {result[0].speaker})
        self.assertEqual(speech_spans(result), [(0.0, 5.0), (8.0, 9.0)])

    def test_a_single_odd_window_does_not_flicker(self):
        similarity = np.array([[0.9, 0.2]] * 5 + [[0.4, 0.45]] + [[0.9, 0.2]] * 5)
        self.assertEqual(smooth_labels(similarity, 0.1).tolist(), [0] * 11)
        switch = np.array([[0.9, 0.2]] * 5 + [[0.2, 0.9]] * 5)
        self.assertEqual(smooth_labels(switch, 0.1).tolist(), [0] * 5 + [1] * 5)

    def test_too_few_windows_keep_the_turns(self):
        turns = [Turn(0.0, 0.4, 3)]
        self.assertEqual(regroup_speakers(turns, np.array([0.2]), np.array([[1.0, 0.0]])), turns)


class VoiceWindowTests(unittest.TestCase):
    def test_no_turns_gives_no_windows_and_keeps_the_turns(self):
        engine = Engine.__new__(Engine)
        centers, voices = engine.voice_windows(np.zeros(SAMPLE_RATE, dtype=np.float32), [])
        self.assertEqual((len(centers), len(voices)), (0, 0))
        self.assertEqual(regroup_speakers([], centers, voices), [])


class SplitBySpeakerTests(unittest.TestCase):
    def words(self, *spans):
        return [Word(f"w{i}", start, end) for i, (start, end) in enumerate(spans)]

    def test_a_line_splits_where_the_speaker_changes(self):
        turns = [Turn(0.0, 2.0, 0), Turn(2.0, 4.0, 1)]
        words = self.words((0.1, 0.5), (0.6, 1.0), (1.1, 1.9), (2.1, 2.6), (2.7, 3.5))
        parts = split_by_speaker(words, turns)
        self.assertEqual([(speaker, [w.text for w in part]) for speaker, part in parts],
                         [(0, ["w0", "w1", "w2"]), (1, ["w3", "w4"])])

    def test_a_single_short_word_is_not_a_reply(self):
        turns = [Turn(0.0, 1.5, 0), Turn(1.5, 1.8, 1), Turn(1.8, 4.0, 0)]
        words = self.words((0.1, 0.7), (0.8, 1.4), (1.5, 1.75), (1.9, 2.5), (2.6, 3.2))
        self.assertEqual([(speaker, len(part)) for speaker, part in split_by_speaker(words, turns)], [(0, 5)])

    def test_words_between_turns_take_the_nearest(self):
        turns = [Turn(0.0, 1.0, 0), Turn(3.0, 4.0, 1)]
        words = self.words((0.2, 0.8), (1.1, 1.5), (2.6, 2.9), (3.1, 3.9))
        self.assertEqual([(speaker, len(part)) for speaker, part in split_by_speaker(words, turns)], [(0, 2), (1, 2)])


class LetterTests(unittest.TestCase):
    def join(self, text):
        return " ".join(word[0] for word in join_letters([[word, i, i + 0.5] for i, word in enumerate(text.split())]))

    def test_spelled_letters_become_one_word(self):
        self.assertEqual(self.join("open the P D F I'm sending"), "open the PDF I'm sending")
        self.assertEqual(self.join("the T V. And L C D s are"), "the TV. And LCDs are")
        self.assertEqual(self.join("send the P D F I made"), "send the PDF I made")
        self.assertEqual(self.join("the B B C's news, the I T team"), "the BBC's news, the IT team")

    def test_other_capitals_stay(self):
        for text in ("I I think", "A lot", "Is it A or B", "So I said"):
            self.assertEqual(self.join(text), text)

    def test_joined_word_spans_its_letters(self):
        self.assertEqual(join_letters([["the", 0, 0.2], ["U", 0.3, 0.4], ["S", 0.5, 0.6], ["B.", 0.7, 0.9]]),
                         [["the", 0, 0.2], ["USB.", 0.3, 0.9]])


class TextTests(unittest.TestCase):
    def test_clean_text_drops_markers_and_noise_only_output(self):
        self.assertEqual(clean_text(" Hello [Music] there "), "Hello there")
        self.assertEqual(clean_text("[BLANK_AUDIO]"), "")
        self.assertEqual(clean_text("(upbeat music)"), "")
        self.assertEqual(clean_text("♪ ♪"), "")
        self.assertEqual(clean_text("I said (quietly) yes"), "I said (quietly) yes")


class WhisperTextTests(unittest.TestCase):
    def test_pieces_are_joined_as_bytes_before_reading(self):
        # "ఇది": a letter split across two pieces is read whole
        self.assertEqual(transcribe.whisper_text(["20e0b0", "87e0b0a6", "e0b1"]), " ఇద\ufffd")
        self.assertEqual(transcribe.whisper_text(["20e0b0", "87e0b0a6", "e0b18a"]), " ఇదొ")

    def test_token_list_is_rewritten_as_hex(self):
        with TemporaryDirectory() as folder:
            tokens = Path(folder) / "whisper-tokens.txt"
            tokens.write_text("IQ== 0\n4LCH 1\n")  # "!" and "ఇ"
            path = transcribe.hex_tokens(tokens)
            self.assertEqual(path.read_text(), "MjE= 0\nZTBiMDg3 1\n")  # base64 of "21" and "e0b087"
            self.assertEqual(transcribe.hex_tokens(tokens), path)  # made once, then reused

    def test_whisper_gets_silence_after_the_region_when_its_limit_cuts_it_short(self):
        engine = Engine(Path("/nonexistent"), "base")
        heard = []

        def create_stream():
            stream = SimpleNamespace()
            def accept(rate, samples):
                heard.append(len(samples) / rate)
                count = 11 if len(samples) / rate < 5 else 40  # 11 pieces without silence, 40 with it
                stream.result = SimpleNamespace(tokens=["4869", "2e"] + ["20"] * (count - 2), lang="hi")
            stream.accept_waveform = accept
            return stream

        recognizer = SimpleNamespace(create_stream=create_stream, decode_stream=lambda stream: None)
        audio = np.zeros(SAMPLE_RATE * 40, dtype=np.float32)
        with patch.dict(engine.__dict__, {"recognizer": (recognizer, None)}):
            self.assertEqual(engine.decode(audio, 1.0, 4.0), ("Hi.", "hi", None))  # 11 pieces for 3 s: under the limit
            self.assertEqual(heard, [3.0])
            engine.decode(audio, 1.0, 3.0)  # 11 pieces for 2 s: at the limit (12), so read again with silence
            self.assertEqual(heard, [3.0, 2.0, 12.0])
            engine.decode(audio, 1.0, 26.0)  # later regions get the silence at once, up to a 30-second window
            self.assertEqual(heard, [3.0, 2.0, 12.0, 30.0])


class SetupTests(unittest.TestCase):
    def test_metadata_is_appended_as_onnx_metadata_entries(self):
        from .setup_models import with_metadata
        # field 14, length 6: an entry whose key (field 1) is "a" and value (field 2) is "b"
        self.assertEqual(with_metadata(b"model", {"a": "b"}), b"model\x72\x06\x0a\x01a\x12\x01b")
        long = with_metadata(b"", {"k": "v" * 200})
        self.assertEqual(long[:3], b"\x72\xce\x01")  # 206 bytes: lengths over 127 take two bytes


class TimingTests(unittest.TestCase):
    def test_words_skip_the_pause_inside_a_region(self):
        audio = np.concatenate([tone(1.0), silence(1.0), tone(1.0)])
        words = align_words("aaaa bbbb", 0.0, 3.0, audio)
        self.assertEqual([word.text for word in words], ["aaaa", "bbbb"])
        self.assertLess(words[0].end, 1.1)
        self.assertGreater(words[1].start, 1.9)
        self.assertTrue(all(0 <= word.start < word.end <= 3.0 for word in words))

    def test_words_are_ordered_and_inside_the_region(self):
        audio = np.concatenate([silence(0.5), tone(4.0), silence(0.5)])
        words = align_words("the quick brown fox jumps over the lazy dog", 0.0, 5.0, audio)
        starts = [word.start for word in words]
        self.assertEqual(starts, sorted(starts))
        self.assertGreaterEqual(words[0].start, 0.45)
        self.assertLessEqual(words[-1].end, 5.0)

    def test_silent_region_falls_back_to_even_spread(self):
        words = align_words("one two", 2.0, 3.0, silence(4.0))
        self.assertEqual((words[0].start, words[-1].end), (2.0, 3.0))


class SpeakerTests(unittest.TestCase):
    def test_regions_split_where_the_speaker_changes(self):
        turns = [turn(0.0, 4.0, 0), turn(4.0, 9.0, 1)]
        self.assertEqual(split_at_turns([(0.5, 8.0)], turns), [(0.5, 4.0), (4.0, 8.0)])
        # A change too close to the edge is not worth a split.
        self.assertEqual(split_at_turns([(3.5, 8.0)], turns), [(3.5, 8.0)])

    def test_speaker_for_uses_overlap_then_nearest(self):
        turns = [turn(0.0, 4.0, 0), turn(4.0, 9.0, 1)]
        self.assertEqual(speaker_for(3.0, 6.0, turns), 1)
        self.assertEqual(speaker_for(9.5, 10.0, turns), 1)
        self.assertIsNone(speaker_for(1, 2, []))

    def test_long_regions_are_cut_at_quiet_points(self):
        audio = np.concatenate([tone(6.0), silence(0.2), tone(10.0)])
        pieces = limit_length([(0.0, 16.2)], audio, longest=10.0)
        self.assertAlmostEqual(pieces[0][1], 6.0, delta=0.1)
        self.assertEqual((pieces[0][0], pieces[-1][1]), (0.0, 16.2))
        self.assertTrue(all(a[1] == b[0] for a, b in zip(pieces, pieces[1:])))
        self.assertTrue(all(end - start <= 10.0 for start, end in pieces))


class SoundTests(unittest.TestCase):
    def test_sound_spans_exclude_speech(self):
        audio = np.concatenate([tone(2.0), silence(1.0), tone(2.0), silence(0.5), tone(0.3)])
        spans = sound_spans(audio, [(0.0, 2.0)], len(audio) / SAMPLE_RATE)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][0], 3.0, delta=0.35)


MODELS = Path(os.environ.get("TRANSCRIPT_MODELS", Path(__file__).parent / ".models"))


class SpeakerSeparatorTests(unittest.TestCase):
    def test_a_failure_in_the_helper_is_reported(self):
        separator = SpeakerSeparator(Path("/nonexistent/segmentation.onnx"), Path("/nonexistent/speaker.onnx"), 0.9)
        with self.assertRaisesRegex(RuntimeError, "Speaker separation failed"):
            separator.turns(np.zeros(16000, dtype=np.float32))

    @unittest.skipUnless((MODELS / SPEAKER_MODEL).is_file(), "the speaker models are not installed")
    def test_helper_matches_running_sherpa_here(self):
        rng = np.random.default_rng(0)
        voices = [np.sin(2 * np.pi * pitch * np.arange(16000 * 4) / 16000) * 0.2 + rng.normal(0, 0.01, 16000 * 4)
                  for pitch in (140, 260)]
        audio = np.concatenate([voices[0], np.zeros(8000), voices[1], np.zeros(8000), voices[0]]).astype(np.float32)
        separator = SpeakerSeparator(MODELS / "segmentation.onnx", MODELS / SPEAKER_MODEL, SPEAKER_THRESHOLD)
        with TemporaryDirectory() as folder:
            raw = Path(folder) / "audio.f32"
            audio.astype("<f4").tofile(raw)
            here = find_turns(str(MODELS / "segmentation.onnx"), str(MODELS / SPEAKER_MODEL), SPEAKER_THRESHOLD, str(raw))
            self.assertEqual([tuple(turn) for turn in separator.turns(audio)], here)
            self.assertEqual([tuple(turn) for turn in separator.turns(np.memmap(raw, dtype="<f4", mode="r"))], here)


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required")
class RegionTests(unittest.TestCase):
    def test_padding_stops_halfway_to_the_neighbour(self):
        self.assertEqual(widen([(1.0, 2.0), (2.2, 3.0)], 0.25, 3.1), [(0.75, 2.1), (2.1, 3.1)])

    def test_close_regions_merge_up_to_the_longest_allowed(self):
        regions = [(0.0, 4.0), (4.5, 9.0), (9.6, 15.0), (17.0, 18.0)]
        self.assertEqual(merge_close(regions, 0.8, 10.0), [(0.0, 9.0), (9.6, 15.0), (17.0, 18.0)])


class MinorSpeakerTests(unittest.TestCase):
    def test_slivers_join_the_most_alike_main_speaker(self):
        turns = [Turn(0, 30, 0), Turn(30, 31, 2), Turn(31, 60, 1), Turn(60, 61, 3)]
        prints = {0: np.array([1.0, 0.0]), 1: np.array([0.0, 1.0]), 2: np.array([0.9, 0.1]), 3: np.array([-0.9, -0.1])}
        embed = lambda spans: prints[next(t.speaker for t in turns if (t.start, t.end) == spans[0])]
        merged = merge_minor_speakers(turns, embed, share=0.04, floor=0.0)
        # speaker 2 sounds like speaker 0; speaker 3 sounds like nobody, so it stays
        self.assertEqual([t.speaker for t in merged], [0, 0, 1, 3])


class EngineTests(unittest.TestCase):
    """Pipeline tests with stubbed models. Padding, merging and level evening are tested separately."""

    def setUp(self):
        for name, value in (("PAD", 0.0), ("MERGE_GAP", 0.0), ("EVEN_LEVELS", False)):
            patcher = patch.object(transcribe_module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_written_laughter_becomes_a_sound(self):
        engine = Engine(Path("/nonexistent"), "base", parakeet=False, telugu=False)
        texts = iter([("Hello there.", "en", None), ("Ha, ha, ha!", "en", None)])
        with TemporaryDirectory() as folder, \
                patch.object(Engine, "speech_regions", lambda self, audio: [(0.0, 3.0), (4.0, 9.0)]), \
                patch.object(Engine, "decode", lambda self, audio, start, end: next(texts)), \
                patch.object(Engine, "voice_score", lambda self, audio, start, end: 0.7), \
                patch.object(Engine, "label_sound", lambda self, audio, start, end: None), \
                patch.object(Engine, "_set_language", lambda self, language: None):
            audio = np.concatenate([tone(3.0), silence(1.0), tone(5.0)])
            transcript = engine.transcribe(self.write_wav(Path(folder), audio), Path(folder), speakers=False)
        self.assertEqual([(segment.kind, segment.text) for segment in transcript.segments],
                         [("speech", "Hello there."), ("event", "(laughter)")])
    def write_wav(self, folder: Path, audio: np.ndarray) -> Path:
        raw = folder / "input.f32"
        raw.write_bytes(audio.astype("<f4").tobytes())
        path = folder / "input.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1",
                        "-i", str(raw), "-y", str(path)], check=True)
        return path

    def test_pipeline_assembles_speakers_text_and_events(self):
        audio = np.concatenate([tone(3.0), silence(1.0), tone(3.0), silence(1.0), tone(2.0, 0.2)])
        engine = Engine(Path("/nonexistent"), "base", parakeet=False, telugu=False)
        texts = iter([("Hello there.", "en", None), ("General Kenobi.", "en", None)])
        diarizer = SimpleNamespace(turns=lambda _audio: [turn(0.0, 3.2, 7), turn(3.8, 7.2, 3)])

        def voice_windows(self, audio, spans):  # the two turns' voices: one fingerprint each quarter second
            assert spans == [(0.0, 3.2), (3.8, 7.2)], spans
            centers = np.concatenate([np.arange(0.25, 3.2, 0.25), np.arange(4.05, 7.2, 0.25)])
            return centers, np.array([[1.0, 0.0] if c < 3.5 else [0.0, 1.0] for c in centers])
        stages = []
        with TemporaryDirectory() as folder, \
                patch.object(Engine, "voice_windows", voice_windows), \
                patch.object(Engine, "speech_regions", lambda self, audio: [(0.0, 3.0), (4.0, 7.0)]), \
                patch.object(Engine, "decode", lambda self, audio, start, end: next(texts)), \
                patch.object(Engine, "_set_language", lambda self, language: None), \
                patch.object(Engine, "voice_score", lambda self, audio, start, end: 0.7), \
                patch.object(Engine, "label_sound", lambda self, audio, start, end: "applause"), \
                patch.dict(engine.__dict__, {"diarizer": diarizer}):
            source = self.write_wav(Path(folder), audio)
            transcript = engine.transcribe(source, Path(folder), name="Demo",
                                           progress=lambda fraction, stage: stages.append(fraction))
        self.assertEqual([segment.text for segment in transcript.segments], ["Hello there.", "General Kenobi.", "(applause)"])
        self.assertEqual([segment.speaker for segment in transcript.segments[:2]], ["S1", "S2"])
        self.assertEqual(transcript.speakers, {"S1": "Speaker 1", "S2": "Speaker 2"})
        self.assertEqual(transcript.segments[2].kind, "event")
        self.assertFalse(transcript.has_video)
        self.assertAlmostEqual(transcript.duration, 10.0, places=1)
        self.assertEqual(stages[-1], 1.0)
        self.assertEqual(stages, sorted(stages))

    def test_short_filler_hallucinations_are_dropped(self):
        engine = Engine(Path("/nonexistent"), "base", parakeet=False, telugu=False)
        with TemporaryDirectory() as folder, \
                patch.object(Engine, "speech_regions", lambda self, audio: [(0.0, 1.0), (2.0, 4.5)]), \
                patch.object(Engine, "decode", lambda self, audio, start, end: ("Thank you.", "en", None)), \
                patch.object(Engine, "voice_score", lambda self, audio, start, end: 0.7), \
                patch.object(Engine, "_set_language", lambda self, language: None):
            source = self.write_wav(Path(folder), np.concatenate([tone(1.0), silence(1.0), tone(2.5)]))
            transcript = engine.transcribe(source, Path(folder), speakers=False, events=False)
        self.assertEqual([(segment.start, segment.text) for segment in transcript.segments], [(2.0, "Thank you.")])

    def test_regions_that_are_not_a_voice_lose_their_text(self):
        engine = Engine(Path("/nonexistent"), "base", parakeet=False, telugu=False)
        scores = {0.0: 0.7, 4.0: 0.05, 7.0: 0.6}  # the second region is laughter
        with TemporaryDirectory() as folder, \
                patch.object(Engine, "speech_regions", lambda self, audio: [(0.0, 3.0), (4.0, 5.0), (7.0, 12.0)]), \
                patch.object(Engine, "decode", lambda self, audio, start, end: (f"Words at {start:g}.", "en", None)), \
                patch.object(Engine, "voice_score", lambda self, audio, start, end: scores[start]), \
                patch.object(Engine, "label_sound", lambda self, audio, start, end: "laughter"), \
                patch.object(Engine, "_set_language", lambda self, language: None):
            audio = np.concatenate([tone(3.0), silence(1.0), tone(1.0, 0.3), silence(2.0), tone(5.0)])
            transcript = engine.transcribe(self.write_wav(Path(folder), audio), Path(folder), speakers=False)
        self.assertEqual([(segment.kind, segment.text) for segment in transcript.segments],
                         [("speech", "Words at 0."), ("event", "(laughter)"), ("speech", "Words at 7.")])
        self.assertAlmostEqual(transcript.segments[1].start, 4.0, delta=0.3)

    def route(self, language: str, share: float, votes: list[str] | None = None,
              english_only: bool = False) -> tuple[list[str], list[str]]:
        """Which reader each region went to, and which languages Whisper was set to. `share` of five votes
        are English; `votes` gives them all instead."""
        votes = votes or ["en"] * round(share * 5) + ["fr"] * (5 - round(share * 5))
        engine = Engine(Path("/nonexistent"), "base", parakeet=True, english_only=english_only)
        used, whisper_languages = [], []
        with TemporaryDirectory() as folder, \
                patch.object(Engine, "speech_regions", lambda self, audio: [(0.0, 3.0)]), \
                patch.object(Engine, "decode", lambda self, audio, start, end: used.append("whisper") or ("Bonjour.", "fr", None)), \
                patch.object(Engine, "decode_english", lambda self, audio, start, end: used.append("parakeet") or ("Hello.", "en", None)), \
                patch.object(Engine, "decode_telugu", lambda self, audio, start, end: used.append("indicconformer") or ("నమస్కారం", "te", None)), \
                patch.object(Engine, "language_votes", lambda self, audio, regions, first=0, last=5:
                             used.append("identify") or votes[first:last]), \
                patch.object(Engine, "_set_language", lambda self, language: whisper_languages.append(language)), \
                patch.object(Engine, "voice_score", lambda self, audio, start, end: 0.7):
            source = self.write_wav(Path(folder), tone(3.0))
            transcript = engine.transcribe(source, Path(folder), language=language, speakers=False, events=False)
        expected = "en" if "parakeet" in used else "te" if "indicconformer" in used else "fr"
        self.assertEqual(transcript.segments[0].language, expected)
        return used, whisper_languages

    def test_english_goes_to_parakeet_and_other_languages_to_whisper(self):
        self.assertEqual(self.route("", 0.8), (["identify", "parakeet"], []))
        self.assertEqual(self.route("", 0.4), (["identify", "identify", "whisper"], [""]))
        self.assertEqual(self.route("en", 0.0), (["parakeet"], []))  # a chosen language is not checked
        self.assertEqual(self.route("fr", 1.0), (["whisper"], ["fr"]))

    def test_english_only_refuses_recordings_that_are_not_mostly_english(self):
        self.assertEqual(self.route("", 0.8, english_only=True), (["identify", "parakeet"], []))
        self.assertEqual(self.route("", 0.6, english_only=True), (["identify", "parakeet"], []))
        for language, votes in (("", ["en", "en", "te", "te", "ml"]), ("", ["te", "te", "te", "te", "te"]),
                                ("en", ["fr"] * 5), ("te", ["te"] * 5)):  # a chosen language is checked too
            with self.subTest(language=language, votes=votes):
                with self.assertRaisesRegex(MediaError, "No English speech"):
                    self.route(language, 0, votes, english_only=True)

    def test_english_only_needs_parakeet(self):
        self.assertFalse(Engine(Path("/nonexistent"), "base", parakeet=False, english_only=True).english_only)

    def test_telugu_goes_to_indicconformer_when_it_wins_the_vote(self):
        self.assertEqual(self.route("", 0, ["te", "te", "ml", "te", "en"]), (["identify", "identify", "indicconformer"], []))
        self.assertEqual(self.route("", 0, ["te", "ml"]), (["identify", "identify", "indicconformer"], []))  # a tie goes to Telugu
        self.assertEqual(self.route("", 0, ["ml", "ml", "te"]), (["identify", "identify", "whisper"], [""]))
        # Malayalam leads the five longest regions, but Telugu leads the twelve
        many = ["ml", "ml", "ml", "te", "te"] + ["te"] * 3 + ["ml"] * 2 + ["kn"] * 2
        self.assertEqual(self.route("", 0, many), (["identify", "identify", "indicconformer"], []))
        self.assertEqual(self.route("", 0, ["te", "en", "en", "en", "en"]), (["identify", "parakeet"], []))
        self.assertEqual(self.route("te", 1.0), (["indicconformer"], []))  # a chosen language is not checked

    def test_telugu_pieces_become_timed_words(self):
        engine = Engine(Path("/nonexistent"), "base")
        result = SimpleNamespace(tokens=[" న", "మ", " స్", "కారం"], timestamps=[0.16, 0.28, 1.2, 1.32])
        stream = SimpleNamespace(accept_waveform=lambda rate, samples: None, result=result)
        reader = SimpleNamespace(create_stream=lambda: stream, decode_stream=lambda stream: None)
        with patch.dict(engine.__dict__, {"telugu_reader": reader}):
            text, language, words = engine.decode_telugu(np.zeros(SAMPLE_RATE * 4, dtype=np.float32), 1.0, 3.0)
        self.assertEqual((text, language), ("నమ స్కారం", "te"))
        # The first word ends 0.3 s after its last piece starts, not at the next word a second later.
        self.assertEqual([(w.text, w.start, w.end) for w in words], [("నమ", 1.16, 1.58), ("స్కారం", 2.2, 2.62)])

    def test_language_is_voted_on_the_longest_regions(self):
        """Whisper base votes on the five longest regions."""
        engine = Engine(Path("/nonexistent"), "base")

        def compute(stream):
            return "en" if stream.seconds > 4 else "de"

        def create_stream():
            stream = SimpleNamespace()
            stream.accept_waveform = lambda rate, samples: setattr(stream, "seconds", len(samples) / rate)
            return stream

        identifier = SimpleNamespace(create_stream=create_stream, compute=compute)
        regions = [(0.0, 1.0), (2.0, 7.0), (8.0, 14.0), (15.0, 16.0), (17.0, 23.0), (24.0, 30.0), (31.0, 32.0)]
        with patch.dict(engine.__dict__, {"identifier": identifier}):
            votes = engine.language_votes(np.zeros(33 * SAMPLE_RATE, dtype=np.float32), regions)
        self.assertEqual(sorted(votes), ["de", "en", "en", "en", "en"])  # the four long regions and one short one

    def test_parakeet_pieces_become_timed_words(self):
        tokens, times = [" Hel", "lo", " there", "."], [0.24, 0.32, 0.56, 0.88]
        words = parakeet_words("Hello there.", tokens, times, [0.08, 0.16, 0.24, 0.08], offset=9.75, start=10.0, end=11.0)
        self.assertEqual([(w.text, w.start, w.end) for w in words], [("Hello", 10.0, 10.23), ("there.", 10.31, 10.71)])
        self.assertIsNone(parakeet_words("Hello, there.", tokens, times, [0.08] * 4, 9.75, 10.0, 11.0))  # text differs

    def test_other_readings_fill_only_the_silences_parakeet_left(self):
        words = [["We", 1.0, 1.2], ["should", 1.25, 1.5], ["go", 2.3, 2.5], ["Annika.", 2.55, 3.0]]
        filled = fill_gaps(words, ["We should really go Anika.", "We should really go, Annika. Thank you."], 0.75, 3.25)
        # "really" fits the 0.8 s silence before "go"; "Thank you." needs 0.5 s but only 0.25 s is left;
        # "Anika" disagrees with Parakeet's word, so Parakeet's stands.
        self.assertEqual([w[0] for w in filled], ["We", "should", "really", "go", "Annika."])
        self.assertEqual(filled[2][1:], [1.5, 2.3])
        self.assertEqual(fill_gaps(words, ["We should go Annika."], 0.75, 3.25), words)  # nothing to add
        self.assertEqual(fill_gaps([], ["Thank you."], 0.0, 2.0), [])  # never adds a line Parakeet heard none of
        self.assertEqual([w[0] for w in fill_gaps([["Hi", 0.5, 0.7]], ["... Hi ...", "so Hi"], 0.0, 1.0)], ["so", "Hi"])

    def test_two_readings_of_three_outvote_parakeet_on_a_word(self):
        words = [["We", 1.0, 1.3], ["sale", 1.4, 1.8], ["at", 1.9, 2.0], ["noon.", 2.1, 2.5]]
        # Cohere and Whisper both heard "set sail" there: the two words share the time of the one they replace
        agreed = take_agreed(words, "We set sail at noon.", "We set sail at noon.")
        self.assertEqual([w[0] for w in agreed], ["We", "set", "sail", "at", "noon."])
        self.assertEqual([(round(w[1], 2), round(w[2], 2)) for w in agreed[1:3]], [(1.4, 1.6), (1.6, 1.8)])
        # Only Cohere heard it: Parakeet's word stands
        self.assertEqual(take_agreed(words, "We sale at noon.", "We set sail at noon."), words)
        # Words only Cohere has are not added here (fill_gaps adds missing words), and none are dropped
        self.assertEqual(take_agreed(words, "We sale at noon today.", "We sale at noon today."), words)
        self.assertEqual(take_agreed(words, "We at noon.", "We at noon."), words)

    def test_review_adds_what_parakeet_missed_with_times(self):
        engine = Engine(Path("."), "base", review=True)
        result = SimpleNamespace(tokens=[" We", " go", "."], timestamps=[0.25, 1.25, 1.33], durations=[0.16, 0.08, 0.04])
        stream = SimpleNamespace(accept_waveform=lambda *_: None, result=result)
        engine.__dict__["english_reader"] = SimpleNamespace(create_stream=lambda: stream, decode_stream=lambda _: None)
        with patch.object(Engine, "second_readings", return_value=["We can go.", "We go."]) as second:
            text, language, words = engine.decode_english(np.zeros(SAMPLE_RATE * 3, dtype=np.float32), 1.0, 2.25)
        self.assertEqual(second.call_count, 1)
        self.assertEqual((text, language), ("We can go.", "en"))
        self.assertEqual([w.text for w in words], ["We", "can", "go."])
        self.assertTrue(words[0].end <= words[1].start < words[1].end <= words[2].start)
        self.assertFalse(Engine(Path("."), "base", parakeet=False, review=True).review)  # review needs Parakeet

    def test_unreadable_media_is_reported(self):
        with TemporaryDirectory() as folder:
            bad = Path(folder) / "bad.mp4"
            bad.write_bytes(b"not a video")
            with self.assertRaises(MediaError):
                decode_audio(bad, Path(folder) / "out.f32")

    def test_missing_models_are_named(self):
        with self.assertRaisesRegex(RuntimeError, "silero_vad.onnx"):
            Engine(Path("/nonexistent"))._require("silero_vad.onnx")
        with self.assertRaises(ValueError):
            Engine(Path("."), "tiny")


class LabelTests(unittest.TestCase):
    def test_sound_labels_are_short_lowercase_phrases(self):
        for label in transcribe.SOUND_LABELS.values():
            self.assertEqual(label, label.lower())
            self.assertLessEqual(len(label), 20)


if __name__ == "__main__":
    unittest.main()
