"""Free translation on this server: Meta's M2M100 1.2B (MIT licence), run with CTranslate2 in int8.

It translates between any two of its 100 languages directly (no detour through English). Telugu is not one of them.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
from threading import Lock

MODEL = "m2m100_1.2B-int8"  # folder in the model directory, written by setup_translation

# M2M100's language codes and their English names.
LANGUAGES = {
    "af": "Afrikaans", "am": "Amharic", "ar": "Arabic", "ast": "Asturian", "az": "Azerbaijani", "ba": "Bashkir",
    "be": "Belarusian", "bg": "Bulgarian", "bn": "Bengali", "br": "Breton", "bs": "Bosnian", "ca": "Catalan",
    "ceb": "Cebuano", "cs": "Czech", "cy": "Welsh", "da": "Danish", "de": "German", "el": "Greek", "en": "English",
    "es": "Spanish", "et": "Estonian", "fa": "Persian", "ff": "Fulah", "fi": "Finnish", "fr": "French",
    "fy": "Western Frisian", "ga": "Irish", "gd": "Scottish Gaelic", "gl": "Galician", "gu": "Gujarati", "ha": "Hausa",
    "he": "Hebrew", "hi": "Hindi", "hr": "Croatian", "ht": "Haitian Creole", "hu": "Hungarian", "hy": "Armenian",
    "id": "Indonesian", "ig": "Igbo", "ilo": "Ilocano", "is": "Icelandic", "it": "Italian", "ja": "Japanese",
    "jv": "Javanese", "ka": "Georgian", "kk": "Kazakh", "km": "Khmer", "kn": "Kannada", "ko": "Korean",
    "lb": "Luxembourgish", "lg": "Ganda", "ln": "Lingala", "lo": "Lao", "lt": "Lithuanian", "lv": "Latvian",
    "mg": "Malagasy", "mk": "Macedonian", "ml": "Malayalam", "mn": "Mongolian", "mr": "Marathi", "ms": "Malay",
    "my": "Burmese", "ne": "Nepali", "nl": "Dutch", "no": "Norwegian", "ns": "Northern Sotho", "oc": "Occitan",
    "or": "Odia", "pa": "Punjabi", "pl": "Polish", "ps": "Pashto", "pt": "Portuguese", "ro": "Romanian",
    "ru": "Russian", "sd": "Sindhi", "si": "Sinhala", "sk": "Slovak", "sl": "Slovenian", "so": "Somali",
    "sq": "Albanian", "sr": "Serbian", "ss": "Swati", "su": "Sundanese", "sv": "Swedish", "sw": "Swahili",
    "ta": "Tamil", "th": "Thai", "tl": "Tagalog", "tn": "Tswana", "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu",
    "uz": "Uzbek", "vi": "Vietnamese", "wo": "Wolof", "xh": "Xhosa", "yi": "Yiddish", "yo": "Yoruba",
    "zh": "Chinese", "zu": "Zulu",
}
# Languages the app transcribes that M2M100 does not know, named in messages.
MISSING = {"te": "Telugu"}
# Whisper's names for a few of the same languages.
ALIASES = {"jw": "jv", "iw": "he", "nn": "no", "yue": "zh"}
BATCH = 16
# The model sometimes joins two sentences without a space ("ellos.Entonces"): a lowercase letter, then . ! or ?,
# then a capital (or Spanish ¿ ¡). Abbreviations such as "U.S." have a capital before the stop, so they are left alone.
JOINED = re.compile(r"(?<=[^\W\d_])([.!?])(?=[¿¡]|[^\W\d_])")


def spaced(text: str) -> str:
    return JOINED.sub(lambda m: m.group(1) + (" " if text[m.start() - 1].islower() and
                                               (text[m.end()] in "¿¡" or text[m.end()].isupper()) else ""), text)


class TranslationError(ValueError):
    pass


def code(language: str) -> str:
    language = (language or "").split("-")[0].lower()
    return ALIASES.get(language, language)


class Translator:
    def __init__(self, models: Path, threads: int = 4):
        self.folder = Path(models) / MODEL
        self.threads = threads
        self.lock = Lock()
        self._model = None

    @property
    def available(self) -> bool:
        return (self.folder / "model.bin").is_file()

    def _load(self):
        if self._model is None:
            if not self.available:
                raise TranslationError("Translation is not set up on this server.")
            import ctranslate2
            import sentencepiece
            self._pieces = sentencepiece.SentencePieceProcessor(model_file=str(self.folder / "sentencepiece.bpe.model"))
            self._model = ctranslate2.Translator(str(self.folder), device="cpu", compute_type="int8",
                                                 intra_threads=self.threads, inter_threads=1)
        return self._model

    def translate(self, lines: list[tuple[str, str]], target: str,
                  progress: Callable[[float], None] = lambda _fraction: None) -> list[str]:
        """Translate (text, source language) pairs into the target language, keeping their order."""
        target = code(target)
        if target not in LANGUAGES:
            raise TranslationError(f"Translation into {target!r} is not available.")
        results = [""] * len(lines)
        todo: dict[str, list[int]] = {}
        for index, (text, source) in enumerate(lines):
            source = code(source) or "en"
            if source == target:
                results[index] = text
            elif source not in LANGUAGES:
                raise TranslationError(f"The free translator does not know {MISSING.get(source, repr(source))} yet, so it cannot translate it.")
            else:
                todo.setdefault(source, []).append(index)
        total, done = sum(len(indexes) for indexes in todo.values()), 0
        with self.lock:  # one translation at a time: the model uses every thread it was given
            model = self._load()
            for source, indexes in todo.items():
                for first in range(0, len(indexes), BATCH):
                    batch = indexes[first:first + BATCH]
                    tokens = [[f"__{source}__", *self._pieces.encode(lines[i][0], out_type=str), "</s>"] for i in batch]
                    outputs = model.translate_batch(tokens, target_prefix=[[f"__{target}__"]] * len(batch), beam_size=4,
                                                    max_decoding_length=256)
                    for i, output in zip(batch, outputs):
                        results[i] = spaced(self._pieces.decode(output.hypotheses[0][1:]).strip())
                    done += len(batch)
                    progress(done / total)
        return results
