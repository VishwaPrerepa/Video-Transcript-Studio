"""Build the Transcript Studio test set: real LibriSpeech speech + ESC-50 sounds, with exact references.

python gen.py DATA OUT     (writes OUT/<split>/<id>.<ext> and OUT/<split>/<id>.json)

Splits use different LibriSpeech speakers and different ESC-50 folds, so tuning on "dev"
cannot leak into "test".
"""

import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

SR = 16000
DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
LIBRI = DATA / "LibriSpeech"
ESC = DATA / "esc50" / "ESC-50-master"

# ESC-50 class -> the label Transcript Studio should give it (None: no label expected, but no words either)
TARGET = {"dog": "dog barking", "laughing": "laughter", "clapping": "applause", "crying_baby": "baby crying",
          "door_wood_knock": "knocking", "siren": "siren", "clock_alarm": "alarm", "coughing": "cough",
          "sneezing": "sneeze"}
DISTRACTOR = ["rooster", "church_bells", "keyboard_typing", "footsteps", "glass_breaking", "cat", "cow",
              "hen", "can_opening", "mouse_click", "water_drops", "pouring_water"]
BACKGROUND = ["rain", "wind", "engine", "vacuum_cleaner", "crackling_fire", "sea_waves", "airplane", "train",
              "helicopter", "washing_machine"]
FORMATS = ["mp4", "mp4", "webm", "mp3", "m4a", "wav"]


def load(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4").copy()


def rms(x):
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def trim(x, threshold=0.02):
    """Return the clip without its silent padding, and the active span inside the original."""
    frame = 320
    levels = [rms(x[i:i + frame]) for i in range(0, len(x) - frame, frame)]
    peak = max(levels) if levels else 0
    active = [i for i, level in enumerate(levels) if level > max(threshold * peak, 1e-4)]
    if not active:
        return x
    return x[active[0] * frame:(active[-1] + 1) * frame]


def active_span(x, threshold=0.05):
    """Seconds into the clip where speech starts and ends (LibriSpeech clips carry silent padding)."""
    frame = 320
    levels = np.array([rms(x[i:i + frame]) for i in range(0, max(len(x) - frame, 1), frame)])
    if not len(levels) or levels.max() <= 0:
        return 0.0, len(x) / SR
    active = np.flatnonzero(levels > threshold * levels.max())
    return active[0] * frame / SR, min(len(x), (active[-1] + 1) * frame) / SR


def utterances(subset):
    pool = {}
    for trans in sorted((LIBRI / subset).glob("*/*/*.trans.txt")):
        for line in trans.read_text().splitlines():
            key, text = line.split(" ", 1)
            pool.setdefault(key.split("-")[0], []).append((trans.parent / f"{key}.flac", text))
    return pool


def sounds():
    by_class = {}
    with (ESC / "meta" / "esc50.csv").open() as handle:
        for row in csv.DictReader(handle):
            by_class.setdefault(row["category"], []).append((int(row["fold"]), ESC / "audio" / row["filename"]))
    return by_class


class Builder:
    def __init__(self, rng, speakers, pool, sound_pool, folds):
        self.rng, self.speakers, self.pool = rng, speakers, pool
        self.sound_pool = {c: [p for f, p in items if f in folds] for c, items in sound_pool.items()}
        self.cache = {}

    def audio(self, path):
        if path not in self.cache:
            self.cache[path] = load(path)
        return self.cache[path]

    def sound(self, category):
        clip = trim(self.audio(self.rng.choice(self.sound_pool[category])))
        return clip / max(np.abs(clip).max(), 1e-6) * 0.5

    def utterance(self, speaker, max_seconds=14):
        choices = self.pool[speaker]
        for _ in range(30):
            path, text = self.rng.choice(choices)
            x = self.audio(path)
            if len(x) / SR <= max_seconds:
                return x, text
        return x, text

    def conversation(self, speakers, turns, gap=(0.4, 1.2), events=0, distractors=0, overlap=False, gains=None):
        """Alternate speakers turn by turn and mix them onto one timeline. Returns signal and references."""
        placed, segments, refs_events = [], [], []
        t = self.rng.uniform(0.3, 1.0)
        order = [speakers[i % len(speakers)] for i in range(turns)]
        if len(speakers) > 2:
            self.rng.shuffle(order)
            for i in range(1, len(order)):
                if order[i] == order[i - 1]:
                    order[i] = self.rng.choice([s for s in speakers if s != order[i - 1]])
        slots = sorted(self.rng.sample(range(1, turns), min(events + distractors, turns - 1)))
        kinds = ["target"] * events + ["distractor"] * distractors
        self.rng.shuffle(kinds)
        event_at = dict(zip(slots, kinds))
        for i, speaker in enumerate(order):
            if i in event_at:
                category = self.rng.choice(list(TARGET) if event_at[i] == "target" else DISTRACTOR)
                clip = self.sound(category)
                placed.append((t, clip))
                refs_events.append({"start": round(t, 3), "end": round(t + len(clip) / SR, 3),
                                    "category": category, "label": TARGET.get(category)})
                t += len(clip) / SR + self.rng.uniform(0.4, 0.9)
            x, text = self.utterance(speaker)
            x = (x * (gains or {}).get(speaker, 1.0)).astype(np.float32)
            if overlap and segments and self.rng.random() < 0.6:
                # start before the previous speaker has finished (crosstalk)
                t = max(segments[-1]["clip_start"] + 0.5, segments[-1]["clip_end"] - self.rng.uniform(0.3, 0.8))
            placed.append((t, x))
            lead, tail = active_span(x)
            segments.append({"start": round(t + lead, 3), "end": round(t + tail, 3), "speaker": speaker, "text": text,
                             "clip_start": round(t, 3), "clip_end": round(t + len(x) / SR, 3)})
            t = max(t + len(x) / SR, round(t + len(x) / SR, 3)) + self.rng.uniform(*gap)
        signal = np.zeros(int((t + 0.5) * SR) + 1, dtype=np.float32)
        for start, x in placed:
            begin = int(round(start * SR))
            signal[begin:begin + len(x)] += x[:len(signal) - begin]
        return signal, segments, refs_events

    def background(self, signal, segments, snr_db):
        category = self.rng.choice(BACKGROUND)
        clip = self.audio(self.rng.choice(self.sound_pool[category]))
        bed = np.resize(clip, len(signal)).astype(np.float32)
        speech = np.concatenate([signal[int(s["start"] * SR):int(s["end"] * SR)] for s in segments])
        bed *= rms(speech) / max(rms(bed), 1e-6) / (10 ** (snr_db / 20))
        return signal + bed, category


def render(x, path: Path):
    x = np.clip(x, -1, 1).astype("<f4")
    pcm = ["-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-"]
    if path.suffix in (".mp4", ".webm"):
        seconds = len(x) / SR
        command = ["-f", "lavfi", "-i", f"testsrc=size=320x240:rate=10:duration={seconds:.2f}", *pcm,
                   "-map", "0:v", "-map", "1:a", "-shortest"]
        if path.suffix == ".mp4":
            command += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac"]
        else:
            command += ["-c:v", "libvpx", "-deadline", "realtime", "-b:v", "200k", "-c:a", "libopus"]
    else:
        command = pcm
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *command, "-y", str(path)], input=x.tobytes(), check=True)


def build_split(name, rng, clean_speakers, other_speakers, folds, counts):
    clean_pool, other_pool = utterances("test-clean"), utterances("test-other")
    pool = {**{s: clean_pool[s] for s in clean_speakers}, **{s: other_pool[s] for s in other_speakers}}
    builder = Builder(rng, None, pool, sounds(), folds)
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    number = 0
    for category, count in counts.items():
        for _ in range(count):
            number += 1
            item = f"{name}-{number:03d}-{category}"
            events, notes = [], {}
            base = clean_speakers if category != "accented" else other_speakers
            if category == "single":
                x, segments, events = builder.conversation([rng.choice(base)], rng.randint(3, 6))
            elif category == "two":
                x, segments, events = builder.conversation(rng.sample(base, 2), rng.randint(5, 8))
            elif category == "three":
                x, segments, events = builder.conversation(rng.sample(base, rng.choice([3, 4])), rng.randint(7, 10))
            elif category == "noisy":
                x, segments, events = builder.conversation(rng.sample(base, 2), rng.randint(4, 7))
                snr = rng.choice([15, 10, 5])
                x, bed = builder.background(x, segments, snr)
                notes = {"background": bed, "snr_db": snr}
            elif category == "events":
                turns = rng.randint(6, 8)
                x, segments, events = builder.conversation(rng.sample(base, 2), turns, events=3, distractors=1)
            elif category == "accented":
                x, segments, events = builder.conversation(rng.sample(base, 2), rng.randint(5, 8))
            elif category == "overlap":
                x, segments, events = builder.conversation(rng.sample(base, 2), rng.randint(6, 8), gap=(0.6, 1.0), overlap=True)
            elif category == "levels":
                speakers = rng.sample(base, 2)
                gains = {speakers[0]: 10 ** (rng.choice([-18, -12]) / 20), speakers[1]: 10 ** (rng.choice([0, 4]) / 20)}
                x, segments, events = builder.conversation(speakers, rng.randint(5, 7), gains=gains)
                notes = {"gains_db": {k: round(20 * np.log10(v), 1) for k, v in gains.items()}}
            elif category == "long":
                x, segments, events = builder.conversation(rng.sample(base, 3), rng.randint(22, 28), events=3, distractors=1)
            elif category == "negative":
                parts, segments = [], []
                t = 0.5
                parts.append(np.zeros(int(0.5 * SR), dtype=np.float32))
                kind = rng.choice(["sounds", "noise", "silence"])
                if kind == "sounds":
                    for _ in range(rng.randint(3, 5)):
                        category_ = rng.choice(list(TARGET) + DISTRACTOR)
                        clip = builder.sound(category_)
                        events.append({"start": round(t, 3), "end": round(t + len(clip) / SR, 3),
                                       "category": category_, "label": TARGET.get(category_)})
                        parts += [clip, np.zeros(int(1.0 * SR), dtype=np.float32)]
                        t += len(clip) / SR + 1.0
                    x = np.concatenate(parts)
                elif kind == "noise":
                    x = np.zeros(int(rng.uniform(15, 30) * SR), dtype=np.float32)
                    x, bed = builder.background(x + 1e-3, [{"start": 0, "end": len(x) / SR}], 0)
                    x *= 0.1 / max(rms(x), 1e-6)
                    notes = {"background": bed}
                else:
                    x = np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 1e-4, int(20 * SR)).astype(np.float32)
                notes["kind"] = kind
            else:
                raise ValueError(category)
            peak = np.abs(x).max()
            if peak > 0.98:
                x = x * (0.98 / peak)
            fmt = rng.choice(FORMATS)
            path = folder / f"{item}.{fmt}"
            if not os.environ.get("REFS_ONLY"):
                render(x, path)
            elif not path.exists():
                raise SystemExit(f"{path} is missing: the set would not match")
            reference = {"id": item, "file": path.name, "category": category, "duration": round(len(x) / SR, 3),
                         "segments": segments, "events": events, "notes": notes}
            (folder / f"{item}.json").write_text(json.dumps(reference, indent=1))
            print(item, fmt, round(len(x) / SR, 1), "s", flush=True)


def main():
    rng = random.Random(20261226)
    clean = sorted(utterances("test-clean"))
    other = sorted(utterances("test-other"))
    rng.shuffle(clean)
    rng.shuffle(other)
    dev_clean, test_clean = clean[:12], clean[12:]
    dev_other, test_other = other[:9], other[9:]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "splits.json").write_text(json.dumps(
        {"dev": {"clean": dev_clean, "other": dev_other, "esc_folds": [1, 2]},
         "test": {"clean": test_clean, "other": test_other, "esc_folds": [3, 4, 5]}}, indent=1))
    dev_counts = {"single": 5, "two": 5, "three": 4, "noisy": 6, "events": 6, "accented": 4, "overlap": 2,
                  "levels": 2, "long": 1, "negative": 3}
    test_counts = {"single": 12, "two": 14, "three": 8, "noisy": 14, "events": 14, "accented": 10, "overlap": 5,
                   "levels": 5, "long": 4, "negative": 6}
    build_split("dev", random.Random(1), dev_clean, dev_other, {1, 2}, dev_counts)
    build_split("test", random.Random(2), test_clean, test_other, {3, 4, 5}, test_counts)


if __name__ == "__main__":
    main()
