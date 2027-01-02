"""Run with python -m unittest discover -s transcript_studio -t ."""

import json
import unittest

from .transcript import MAX_LINE, Segment, Transcript, TranscriptError, Word, clock, spread_words, timestamp, wrap


def sample() -> Transcript:
    return Transcript("Interview", 30.0, [
        Segment(0, 0.5, 4.0, "Welcome to the show, everyone.", "S1", "en", words=spread_words("Welcome to the show, everyone.", 0.5, 4.0)),
        Segment(0, 4.5, 9.0, "Thanks for having me here today.", "S2", "en", words=spread_words("Thanks for having me here today.", 4.5, 9.0)),
        Segment(0, 9.2, 10.4, "(laughter)", kind="event"),
        Segment(0, 11.0, 27.0, " ".join(["We built a transcription agent that runs locally and edits with Claude."] * 3), "S1", "en",
                words=spread_words(" ".join(["We built a transcription agent that runs locally and edits with Claude."] * 3), 11.0, 27.0)),
    ], has_video=True)


class FormattingTests(unittest.TestCase):
    def test_timestamps(self):
        self.assertEqual(timestamp(3725.4567, ","), "01:02:05,457")
        self.assertEqual(timestamp(-1), "00:00:00.000")
        self.assertEqual(clock(65), "1:05")
        self.assertEqual(clock(3725), "1:02:05")

    def test_spread_words_covers_the_span(self):
        words = spread_words("one two three", 1.0, 4.0)
        self.assertEqual([word.text for word in words], ["one", "two", "three"])
        self.assertEqual(words[0].start, 1.0)
        self.assertEqual(words[-1].end, 4.0)
        self.assertTrue(all(a.end <= b.start + 1e-6 for a, b in zip(words, words[1:])))

    def test_wrap_balances_two_lines(self):
        text = "This caption is long enough that it needs a second line to read well"
        first, second = wrap(text).split("\n")
        self.assertLessEqual(abs(len(first) - len(second)), 12)
        self.assertEqual(wrap("short"), "short")


class TranscriptTests(unittest.TestCase):
    def test_ids_and_speakers_are_assigned_in_order(self):
        transcript = sample()
        self.assertEqual([segment.id for segment in transcript.segments], [1, 2, 3, 4])
        self.assertEqual(transcript.speakers, {"S1": "Speaker 1", "S2": "Speaker 2"})
        self.assertEqual(transcript.languages(), ["en"])

    def test_cues_respect_line_and_duration_limits(self):
        cues = sample().cues()
        for start, end, text in cues:
            self.assertLessEqual(len(text.split("\n")), 2)
            self.assertTrue(all(len(line) <= MAX_LINE for line in text.split("\n")), text)
            self.assertLessEqual(end - start, 7.01)
            self.assertLess(start, end)
        self.assertTrue(all(a[1] <= b[0] + 1e-6 for a, b in zip(cues, cues[1:])), "cues overlap")
        self.assertTrue(cues[0][2].startswith("Speaker 1: "))
        self.assertIn("(laughter)", [text for _, _, text in cues])

    def test_srt_and_vtt(self):
        transcript = sample()
        transcript.segments[0].text = "Tom & Jerry <3"
        transcript.segments[0].words = spread_words(transcript.segments[0].text, 0.5, 4.0)
        srt = transcript.export("srt")
        self.assertTrue(srt.startswith("1\n00:00:00,500 --> "))
        self.assertIn("Tom & Jerry <3", srt)
        vtt = transcript.export("vtt", events=False)
        self.assertTrue(vtt.startswith("WEBVTT\n\n00:00:00.500 --> "))
        self.assertIn("Tom &amp; Jerry &lt;3", vtt)
        self.assertNotIn("(laughter)", vtt)
        self.assertNotIn("Speaker", transcript.export("srt", speakers=False))

    def test_plain_markdown_and_json(self):
        transcript = sample()
        transcript.set_summary("A short chat.")
        transcript.set_chapters([(11, "The agent"), (0, "Intro")])
        text = transcript.export("txt")
        self.assertTrue(text.startswith("[0:00] Speaker 1: Welcome"))
        markdown = transcript.export("md")
        self.assertIn("## Summary\n\nA short chat.", markdown)
        self.assertIn("- **0:00** Intro\n- **0:11** The agent", markdown)
        data = json.loads(transcript.export("json"))
        self.assertEqual(data["segments"][0]["words"][0]["text"], "Welcome")
        with self.assertRaises(TranscriptError):
            transcript.export("docx")

    def test_edits_keep_word_times_when_word_count_matches(self):
        transcript = sample()
        before = [word.start for word in transcript.segments[1].words]
        self.assertEqual(transcript.edit_segments([(2, "Thanks for having me here, Anna.")]), [2])
        segment = transcript.segments[1]
        self.assertEqual([word.start for word in segment.words][:5], before[:5])
        self.assertTrue(segment.edited)
        transcript.edit_segments([(2, "Thanks.")])
        self.assertEqual(len(transcript.segments[1].words), 1)
        self.assertEqual(transcript.edit_segments([(2, "Thanks.")]), [], "no-op edits record nothing")

    def test_undo_restores_each_change(self):
        transcript = sample()
        transcript.edit_segments([(1, "Welcome back.")], "Fix greeting")
        transcript.rename_speaker("S1", "Priya")
        transcript.add_translation("es", [(1, "Bienvenidos.")])
        self.assertEqual(transcript.undo(), "Translate to es")
        self.assertEqual(transcript.translations, {})
        self.assertEqual(transcript.undo(), "Rename Speaker 1")
        self.assertEqual(transcript.speakers["S1"], "Speaker 1")
        self.assertEqual(transcript.undo(), "Fix greeting")
        self.assertEqual(transcript.segments[0].text, "Welcome to the show, everyone.")
        with self.assertRaises(TranscriptError):
            transcript.undo()

    def test_a_shared_name_merges_two_speakers(self):
        transcript = sample()
        s2_lines = [segment.id for segment in transcript.segments if segment.speaker == "S2"]
        self.assertTrue(s2_lines)
        self.assertEqual(transcript.rename_speaker("S2", "speaker 1"), "S1")
        self.assertNotIn("S2", transcript.speakers)
        self.assertTrue(all(segment.speaker == "S1" for segment in transcript.segments if segment.kind == "speech"))
        self.assertEqual(transcript.undo(), "Merge Speaker 2 into Speaker 1")
        self.assertEqual(transcript.speakers["S2"], "Speaker 2")
        self.assertEqual([segment.id for segment in transcript.segments if segment.speaker == "S2"], s2_lines)

    def test_invalid_changes_are_refused_without_side_effects(self):
        transcript = sample()
        revision = transcript.revision
        for change in (
            lambda: transcript.edit_segments([(1, "fine"), (99, "missing")]),
            lambda: transcript.edit_segments([(True, "bool id")]),
            lambda: transcript.edit_segments([(1, "   ")]),
            lambda: transcript.rename_speaker("S9", "Nobody"),
            lambda: transcript.rename_speaker("S1", ""),
            lambda: transcript.set_chapters([(999, "Too late")]),
            lambda: transcript.add_translation("Spanish", [(1, "Hola")]),
            lambda: transcript.add_translation("es", [(1, "")]),
        ):
            with self.assertRaises(TranscriptError):
                change()
        self.assertEqual(transcript.revision, revision)
        self.assertEqual(transcript.segments[0].text, "Welcome to the show, everyone.")

    def test_translation_track_exports(self):
        transcript = sample()
        transcript.add_translation("es", [(1, "Bienvenidos al programa."), (2, "Gracias por invitarme.")])
        srt = transcript.export("srt", "es")
        self.assertIn("Bienvenidos al programa.", srt)
        self.assertNotIn("Welcome", srt)
        self.assertIn("(laughter)", srt)
        with self.assertRaises(TranscriptError):
            transcript.export("srt", "fr")

    def test_read_pages_and_search(self):
        transcript = sample()
        page = transcript.read(limit=2)
        self.assertEqual(len(page["lines"]), 2)
        self.assertEqual(page["next_id"], 3)
        self.assertTrue(page["lines"][0].startswith("[#1 0:00-0:04] Speaker 1: Welcome"))
        rest = transcript.read(first_id=3)
        self.assertIsNone(rest["next_id"])
        self.assertEqual(len(transcript.read(from_seconds=10, to_seconds=12)["lines"]), 2)
        self.assertEqual(transcript.search("CLAUDE")["matches"], 1)
        transcript.rename_speaker("S2", "Anna")
        self.assertEqual(transcript.search("anna")["matches"], 1)
        with self.assertRaises(TranscriptError):
            transcript.search("  ")

    def test_stats(self):
        stats = sample().stats()
        self.assertEqual(stats["segments"], 4)
        self.assertEqual(stats["sound_events"], 1)
        self.assertEqual([speaker["id"] for speaker in stats["speakers"]], ["S1", "S2"])
        self.assertAlmostEqual(sum(speaker["share"] for speaker in stats["speakers"]), 1.0, places=2)

    def test_assign_speaker(self):
        transcript = sample()
        transcript.assign_speaker(2, "S1")
        self.assertEqual(transcript.segments[1].speaker, "S1")
        self.assertEqual(transcript.undo(), "Change speaker of segment 2")
        with self.assertRaises(TranscriptError):
            transcript.assign_speaker(2, "S7")

    def test_history_is_bounded(self):
        transcript = sample()
        for number in range(60):
            transcript.edit_segments([(1, f"Version {number}")])
        self.assertEqual(len(transcript.history), 50)

    def test_words_are_plain_floats_in_json(self):
        transcript = Transcript("x", 2, [Segment(0, 0, 1, "hi", "S1", words=[Word("hi", 0.1, 0.9)])])
        json.dumps(transcript.to_dict())


if __name__ == "__main__":
    unittest.main()
