"""Translator tests: the batching logic with a stub model, and the real model when it is installed."""

import os
from pathlib import Path
from types import SimpleNamespace
import unittest

from .translate import LANGUAGES, MODEL, TranslationError, Translator, code, spaced

MODELS = Path(os.environ.get("TRANSCRIPT_MODELS", Path(__file__).parent / ".models"))


class StubPieces:
    def encode(self, text, out_type=str):
        return text.split()

    def decode(self, pieces):
        return " ".join(pieces)


class StubModel:
    def __init__(self):
        self.calls = []

    def translate_batch(self, tokens, target_prefix, **_options):
        self.calls.append((tokens, target_prefix))
        return [SimpleNamespace(hypotheses=[[prefix[0], *[word.upper() for word in sentence[1:-1]]]])
                for sentence, prefix in zip(tokens, target_prefix)]


class TranslatorTests(unittest.TestCase):
    def translator(self):
        translator = Translator(Path("/nonexistent"))
        translator._model, translator._pieces = StubModel(), StubPieces()
        return translator

    def test_lines_keep_their_order_across_languages(self):
        translator = self.translator()
        progress = []
        out = translator.translate([("hola amigo", "es"), ("hello", "en"), ("que tal", "es")], "en", progress.append)
        self.assertEqual(out, ["HOLA AMIGO", "hello", "QUE TAL"])  # English is already English
        tokens, prefix = translator._model.calls[0]
        self.assertEqual(tokens, [["__es__", "hola", "amigo", "</s>"], ["__es__", "que", "tal", "</s>"]])
        self.assertEqual(prefix, [["__en__"], ["__en__"]])
        self.assertEqual(progress, [1.0])

    def test_unknown_languages_are_refused(self):
        translator = self.translator()
        with self.assertRaisesRegex(TranslationError, "into 'te'"):
            translator.translate([("hello", "en")], "te")
        with self.assertRaisesRegex(TranslationError, "does not know Telugu"):
            translator.translate([("namaskaram", "te")], "en")

    def test_whisper_codes_are_mapped(self):
        self.assertEqual(code("jw"), "jv")
        self.assertEqual(code("pt-BR"), "pt")
        self.assertEqual(len(LANGUAGES), 100)

    def test_joined_sentences_get_their_space_back(self):
        self.assertEqual(spaced("para ellos.Entonces llegó"), "para ellos. Entonces llegó")
        self.assertEqual(spaced("¿Vienes?¡Claro!"), "¿Vienes? ¡Claro!")
        for kept in ("Vive en los EE.UU. desde 2019.", "U.S.A.", "3.5 km", "e.g. this", "www.example.com", "他来了。然后"):
            self.assertEqual(spaced(kept), kept)

    def test_missing_model_is_reported(self):
        with self.assertRaisesRegex(TranslationError, "not set up"):
            Translator(Path("/nonexistent")).translate([("hello", "en")], "es")

    @unittest.skipUnless((MODELS / MODEL / "model.bin").is_file(), "translation model not installed")
    def test_the_real_model_translates(self):
        out = Translator(MODELS, threads=2).translate([("Thank you very much for coming today.", "en")], "es")
        self.assertIn("gracias", out[0].lower())


if __name__ == "__main__":
    unittest.main()
