"""Local speech pipeline: voice activity, speakers, Whisper text, word timing, sound events."""

from bisect import bisect_left
from collections import Counter
from difflib import SequenceMatcher
from functools import cached_property
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from threading import Lock
from typing import Callable, NamedTuple, Sequence

import numpy as np

from .media import MAX_SECONDS, SAMPLE_RATE, MediaError, decode_audio, even_levels, has_video
from .transcript import Segment, Transcript, Word, spread_words

FRAME = SAMPLE_RATE // 50  # 20 ms analysis frames
# These settings were tuned on a practice set of real recordings (LibriSpeech speakers mixed with
# ESC-50 sounds) and checked on a separate held-out set: see the README's Accuracy section.
MAX_REGION = 20.0  # longest stretch decoded at once: long enough for context, short enough for word timing
VAD_THRESHOLD = 0.35  # Silero speech probability needed to start a region
PAD = 0.25  # seconds of audio added before and after each region, so first and last words are not clipped
# Voice fingerprints for telling speakers apart: 3D-Speaker's CAM++ (VoxCeleb). On real meetings it
# found the right number of speakers more often than NeMo TitaNet-small (23 against 16 of 54).
SPEAKER_MODEL = "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
SPEAKER_THRESHOLD = 0.9  # voice-fingerprint distance below which two stretches are the same speaker
MINOR_SPEAKER = 0.06  # a "speaker" with less than this share of the speech is merged into a main speaker
# Regrouping: sherpa-onnx's turns can hold two people when they reply to each other within seconds, and a
# turn's voice fingerprint is then a blend. So the speech is also fingerprinted in short overlapping windows,
# the windows are grouped by voice (average-linkage clustering, cosine distance), and each window takes the
# closest group, smoothed so a label does not flicker (Viterbi with a cost per change). Chosen on 60 practice
# VoxConverse conversations and checked on held-out ones (README, Accuracy).
REGROUP = True
VOICE_WINDOW = 1.0  # seconds of audio per fingerprint
VOICE_HOP = 0.25  # seconds between fingerprints
REGROUP_DISTANCE = 0.78  # groups closer than this (1 - cosine similarity, averaged) are one speaker
REGROUP_SWITCH = 0.1  # cost of changing speaker between neighbouring windows, in cosine similarity
REGROUP_PASSES = 2  # group centres re-estimated from the smoothed labels
REGROUP_MINOR = 0.06  # a voice group with less than this share of the windows is not a speaker of its own
MINOR_ALIKE = 0.0  # unless its voice is less alike than this (cosine similarity) to every main speaker
EVEN_LEVELS = True  # find and read speech on a level-evened copy, so quiet speakers are not missed
MERGE_GAP = 0.8  # regions closer than this are decoded together, which gives Whisper more context

WHISPER_MODELS = ("large-v3", "turbo", "base")
# English speech is read by NVIDIA's Parakeet TDT 0.6B v2, which writes more of what was said than
# Whisper does (repeats, false starts, fillers) and is faster. It only knows English, so every other
# language goes to Whisper. On held-out AMI meetings it cut word errors from 25.0% to 23.6%.
PARAKEET = "parakeet-tdt-0.6b-v2"  # model folder
LANGUAGE_SAMPLES = 5  # the longest regions checked by the language identifier (Whisper base)
ENGLISH_SHARE = 0.6  # Parakeet is used when at least this share of them is heard as English
# Telugu speech goes to AI4Bharat's IndicConformer (MIT), trained for Telugu. On FLEURS Telugu practice
# clips it got 7.6% of characters wrong, against 12.5% for Deaf 8's IndicASR. Whisper base names Telugu on
# 66% of single Telugu clips (Malayalam on 14%, English on none), so Telugu wins when it gets the most votes,
# and when the five longest regions are not mostly English, up to TELUGU_SAMPLES of them vote: drawing from
# those clips, Telugu would lose a vote of 5 regions 4.8% of the time, and of 12 regions 0.7%.
TELUGU_SAMPLES = 12
# English-only mode (TRANSCRIPT_ENGLISH_ONLY=1, the public site): only English has been measured to the app's
# standard, so a recording that is not mostly English is refused rather than transcribed badly.
ENGLISH_ONLY_SHARE = ENGLISH_SHARE  # share of the longest regions that must be heard as English
NOT_ENGLISH = ("No English speech was heard in this recording. Video Transcript Studio only transcribes English "
               "for now, because English is the only language it has been tested on.")
TELUGU = "indicconformer-te"  # model folder
# sherpa-onnx hands back Whisper's word pieces already turned into text, and a piece that holds part of a
# letter comes back empty: Telugu came out blank, and Hindi and Tamil lost letters. Whisper is given its
# pieces written as hex instead, and the bytes are joined and read as UTF-8 here.
WHISPER_HEX_TOKENS = "whisper-tokens.hex.txt"
# sherpa-onnx also lets Whisper write only about 6 pieces per second of audio, which cut off sentences in
# scripts that take several pieces per letter. Silence after the region raises the limit. It costs time, so a
# region is read again with it only when Whisper used nearly all its pieces, and once that happens in a
# recording, its later regions get the silence at once.
WHISPER_TAIL = 10.0  # seconds, up to Whisper's 30-second window
WHISPER_PIECES = 6  # pieces per second of audio that sherpa-onnx lets Whisper write
TELUGU_PIECE = 0.3  # longest a Telugu word piece is taken to last: the model gives only start times
PARAKEET_LEAD = 0.25  # seconds of silence before and after each region: Parakeet can return nothing for speech that starts at once
# Review (optional, TRANSCRIPT_REVIEW=1): Whisper and Cohere Transcribe (Deaf 8's English model) also read every
# English stretch. A word they heard where Parakeet heard nothing is added only where Parakeet's own word times
# leave this much silence per added word (fill_gaps), and where Cohere has other words than Parakeet and
# Whisper agrees with Cohere, Cohere's words are used (take_agreed); otherwise Parakeet's words stand.
COHERE = "cohere-transcribe"  # model folder
REVIEW_GAP = 0.25

SOUND_LABELS = {
    "Laughter": "laughter", "Belly laugh": "laughter", "Baby laughter": "laughter", "Snicker": "laughter",
    "Giggle": "laughter", "Chuckle, chortle": "laughter", "Singing": "singing", "A capella": "singing",
    "Applause": "applause", "Clapping": "applause", "Cheering": "cheering", "Crowd": "crowd noise",
    "Music": "music", "Musical instrument": "music", "Cough": "cough", "Sneeze": "sneeze",
    "Sigh": "sigh", "Baby cry, infant cry": "baby crying", "Dog": "dog barking",
    "Knock": "knocking", "Door": "door", "Doorbell": "doorbell", "Telephone bell ringing": "phone ringing",
    "Ringtone": "phone ringing", "Siren": "siren", "Civil defense siren": "siren",
    "Smoke detector, smoke alarm": "alarm", "Bark": "dog barking", "Whistling": "whistling",
    "Bow-wow": "dog barking", "Yip": "dog barking", "Alarm clock": "alarm", "Alarm": "alarm",
    "Crying, sobbing": "crying",
}

SOUND_SCORE = 0.4  # a label is used when its tagger classes together reach this probability
SOUND_BRIDGE = 0.8  # quiet gaps up to this long inside one sound (a dog's barks) do not split it

# Whisper sometimes writes these for silence or noise. Drop them only on short regions.
FILLER_HALLUCINATIONS = {"you", "thank you.", "thank you", "thanks for watching!", "thanks for watching.", "bye."}

LAUGH = re.compile(r"^(?:(?:ha|haha|hah|he|hehe|heh|hi|ho)[\s,.!-]*)+$", re.IGNORECASE)

# A region that the sound tagger hears as something other than voice (laughter, an animal,
# music, noise) is where Whisper invents words, so its text is dropped. On the practice set this
# removed every invented line over noise and did not drop any real speech.
VOICE_SCORE = 0.2
VOICE_LABELS = {
    "Speech", "Male speech, man speaking", "Female speech, woman speaking", "Child speech, kid speaking",
    "Conversation", "Narration, monologue", "Babbling", "Speech synthesizer", "Shout", "Bellow", "Whoop",
    "Yell", "Children shouting", "Screaming", "Whispering", "Singing", "Male singing", "Female singing",
    "Child singing", "Choir", "Rapping", "Chant",
}

Progress = Callable[[float, str], None]


def clean_text(text: str) -> str:
    text = re.sub(r"\[[^\]]*(?:\]|$)", " ", text)  # [Music], [BLANK_AUDIO]
    text = re.sub(r"<\|[^|]*\|>", " ", text)       # stray special tokens
    text = " ".join(text.split())
    if re.fullmatch(r"[\(\*♪][^)]*\)?\*?|[♪\s.]*", text):
        return ""
    return text


def hex_tokens(tokens: Path) -> Path:
    """Whisper's token list with each piece's bytes written as hex (see WHISPER_HEX_TOKENS), made beside it
    when missing, or in a temporary folder when that folder cannot be written."""
    import base64
    lines = []
    for line in tokens.read_text().splitlines():
        piece, number = line.split()
        lines.append(base64.b64encode(base64.b64decode(piece).hex().encode()).decode() + " " + number)
    text = "\n".join(lines) + "\n"
    for folder in (tokens.parent, Path(tempfile.gettempdir())):
        path = folder / WHISPER_HEX_TOKENS
        try:
            if not path.is_file() or path.read_text() != text:
                temporary = path.with_suffix(f".{os.getpid()}.tmp")
                temporary.write_text(text)
                temporary.replace(path)
            return path
        except OSError:
            continue
    raise RuntimeError("Could not write Whisper's token list.")


def whisper_text(pieces: Sequence[str]) -> str:
    """The text of Whisper's hex-written pieces."""
    return bytes.fromhex("".join(pieces)).decode("utf-8", "replace")


def frame_levels(audio: np.ndarray, start: float = 0.0, end: float | None = None) -> np.ndarray:
    chunk = np.asarray(audio[round(start * SAMPLE_RATE):None if end is None else round(end * SAMPLE_RATE)],
                       dtype=np.float32)
    count = len(chunk) // FRAME
    if not count:
        return np.zeros(0, dtype=np.float32)
    frames = chunk[:count * FRAME].reshape(count, FRAME)
    return np.sqrt(np.einsum("ij,ij->i", frames, frames) / FRAME)


def piece_words(tokens: list[str], times: list[float], durations: list[float], offset: float) -> list[list]:
    """Words as [text, start, end] from Parakeet's word pieces (80 ms steps). A piece that begins with a space
    starts a word. Piece times count from the start of the audio Parakeet was given, which is `offset`."""
    words: list[list] = []
    for token, time, duration in zip(tokens, times, durations):
        at = offset + time
        if token.startswith(" ") or not words:
            words.append([token.strip(), at, at + duration])
        else:
            words[-1][0] += token
            words[-1][2] = at + duration
    return [word for word in words if word[0]]


LETTER = re.compile(r"[A-Z]")
LAST_LETTER = re.compile(r"[A-Z](?:'s)?[.,!?;:]*")
PLURAL = re.compile(r"s[.,!?;:]*")


def join_letters(words: list[list]) -> list[list]:
    """Join letters Parakeet writes one by one into the abbreviation: "P D F" becomes "PDF" and "D V D s"
    "DVDs", timed from the first letter to the last. "I I" (a repeated "I") stays as it is, and so does
    an I between the letters and a lower-case word ("the P D F I made")."""
    joined: list[list] = []
    i = 0
    while i < len(words):
        j = i
        while j < len(words) and LETTER.fullmatch(words[j][0]):
            j += 1
        if j < len(words) and j > i and LAST_LETTER.fullmatch(words[j][0]):
            j += 1  # the last letter may carry punctuation or 's
        elif j - i >= 2 and j < len(words) and PLURAL.fullmatch(words[j][0]):
            j += 1
        if j - i >= 3 and words[j - 1][0] == "I" and j < len(words) and words[j][0][:1].islower():
            j -= 1  # "the P D F I made": the last I is the word "I"
        run = words[i:j]
        letters = "".join(word[0] for word in run)
        if len(run) >= 2 and sum(word[0][0].isupper() for word in run) >= 2 and set(re.sub(r"[^A-Z]", "", letters)) != {"I"}:
            joined.append([letters, run[0][1], run[-1][2]])
            i = j
        else:
            joined.append(words[i])
            i += 1
    return joined


def word_key(word: str) -> str:
    return re.sub(r"[^\w']", "", word.lower())


def fill_gaps(words: list[list], readings: Sequence[str], low: float, high: float,
              per_word: float = REVIEW_GAP) -> list[list]:
    """Add words that other readings heard where Parakeet heard nothing. Parakeet's words always stand: only
    words another reading has between two of Parakeet's (or before the first, after the last) are added,
    and only where Parakeet's word times leave `per_word` seconds of silence for each, from `low` to `high`.
    Of two readings with words for the same place, the one with more words is used (the first on a tie).
    Added words are timed evenly across the silence."""
    if not words:
        return words
    mine = [word_key(word[0]) for word in words]
    added: dict[int, list[str]] = {}
    for reading in readings:
        theirs = [word for word in reading.split() if word_key(word)]  # bare punctuation is not a word
        matcher = SequenceMatcher(None, mine, [word_key(word) for word in theirs], autojunk=False)
        for tag, i1, _, j1, j2 in matcher.get_opcodes():
            if tag == "insert" and j2 - j1 > len(added.get(i1, [])):
                added[i1] = theirs[j1:j2]
    out: list[list] = []
    for place in range(len(words) + 1):
        extra = added.get(place, [])
        after = words[place - 1][2] if place else low
        before = words[place][1] if place < len(words) else high
        if extra and before - after >= per_word * len(extra):
            step = (before - after) / len(extra)
            out += [[word, after + n * step, after + (n + 1) * step] for n, word in enumerate(extra)]
        if place < len(words):
            out.append(words[place])
    return out


def take_agreed(words: list[list], whisper: str, cohere: str) -> list[list]:
    """Where Cohere's reading has other words than `words` in the same place and Whisper's reading has those
    words too, two readings of three agree, so Cohere's words are used, timed evenly across the words they
    replace. Words only Cohere has, or only `words` has, are left as they are (fill_gaps adds missing words)."""
    if not words:
        return words
    theirs = [word for word in cohere.split() if word_key(word)]
    witness = " " + " ".join(word_key(word) for word in whisper.split() if word_key(word)) + " "
    matcher = SequenceMatcher(None, [word_key(word[0]) for word in words], [word_key(word) for word in theirs],
                              autojunk=False)
    out: list[list] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        agreed = " ".join(word_key(word) for word in theirs[j1:j2])
        if tag == "replace" and f" {agreed} " in witness:
            low, high = words[i1][1], words[i2 - 1][2]
            step = (high - low) / (j2 - j1)
            out += [[word, low + n * step, low + (n + 1) * step] for n, word in enumerate(theirs[j1:j2])]
        elif tag != "insert":
            out += words[i1:i2]
    return out


def parakeet_words(text: str, tokens: list[str], times: list[float], durations: list[float],
                   offset: float, start: float, end: float) -> list[Word] | None:
    """Word times from Parakeet's word pieces, kept inside the region from `start` to `end`. None when the
    pieces do not spell out the text's words, so the caller can estimate the times instead."""
    return timed_words(text, piece_words(tokens, times, durations, offset), start, end)


def timed_words(text: str, words: list[list], start: float, end: float) -> list[Word] | None:
    if [word[0] for word in words] != text.split():
        return None
    timed = []
    for word, word_start, word_end in words:
        word_start = min(max(word_start, start), end)
        timed.append(Word(word, round(word_start, 3), round(min(max(word_end, word_start + 0.04), end), 3)))
    return timed


def align_words(text: str, start: float, end: float, audio: np.ndarray) -> list[Word]:
    """Estimate word times by spreading words across the voiced frames of the region.

    Whisper's ONNX export returns text without timestamps, so its word times are an estimate:
    each word gets a share of the voiced audio in proportion to its length, and pauses
    inside the region are skipped.
    """
    tokens = text.split()
    levels = frame_levels(audio, start, end)
    if not tokens or len(levels) < 4:
        return spread_words(text, start, end)
    threshold = max(0.25 * float(np.percentile(levels, 90)), 0.004)
    voiced = levels >= threshold
    # Bridge dips under 120 ms, which are within words rather than pauses.
    gaps = np.flatnonzero(np.diff(voiced.astype(np.int8), prepend=1, append=1)).reshape(-1, 2)
    for gap_start, gap_end in gaps:
        if gap_end - gap_start <= 6 and gap_start > 0 and gap_end < len(voiced):
            voiced[gap_start:gap_end] = True
    indices = np.flatnonzero(voiced)
    if len(indices) < len(tokens):
        return spread_words(text, start, end)
    weights = np.cumsum([0] + [len(token) + 1 for token in tokens], dtype=float)
    weights /= weights[-1]
    total = len(indices)
    words = []
    for number, token in enumerate(tokens):
        first = indices[min(total - 1, int(weights[number] * total))]
        last = indices[max(0, min(total - 1, int(np.ceil(weights[number + 1] * total)) - 1))]
        word_start = start + float(first) * FRAME / SAMPLE_RATE
        word_end = start + float(last + 1) * FRAME / SAMPLE_RATE
        words.append(Word(token, round(word_start, 3), round(max(word_end, word_start + 0.04), 3)))
    words[-1].end = round(min(max(words[-1].end, words[-1].start + 0.04), end), 3)
    return words


def split_at_turns(regions: list[tuple[float, float]], turns: list, minimum: float = 0.8) -> list[tuple[float, float]]:
    """Split speech regions where the diarized speaker changes."""
    boundaries = sorted({round(turn.start, 3) for turn in turns} | {round(turn.end, 3) for turn in turns})
    pieces = []
    for start, end in regions:
        cuts = [start]
        index = bisect_left(boundaries, start + minimum)
        while index < len(boundaries) and boundaries[index] <= end - minimum:
            point = boundaries[index]
            if point - cuts[-1] >= minimum and speaker_at(point - 0.15, turns) != speaker_at(point + 0.15, turns):
                cuts.append(point)
            index += 1
        cuts.append(end)
        pieces.extend(zip(cuts, cuts[1:]))
    return pieces


class Turn(NamedTuple):
    start: float
    end: float
    speaker: int


def find_turns(segmentation: str, embedding: str, threshold: float, raw: str) -> list[tuple[float, float, int]]:
    """Speaker turns from sherpa-onnx for a raw 16 kHz float32 file. Runs in the helper process."""
    import sherpa_onnx
    separator = sherpa_onnx.OfflineSpeakerDiarization(sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=segmentation),
            num_threads=2,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=embedding, num_threads=2),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=threshold),
        min_duration_on=0.3,
        min_duration_off=0.5,
    ))
    samples = np.fromfile(raw, dtype="<f4")
    return [(turn.start, turn.end, turn.speaker) for turn in separator.process(samples).sort_by_start_time()]


def find_turns_main() -> None:
    segmentation, embedding, threshold, raw = sys.argv[1:5]
    print(json.dumps(find_turns(segmentation, embedding, float(threshold), raw)))


class SpeakerSeparator:
    """Finds speaker turns in a separate Python process. sherpa-onnx holds Python's lock for the whole
    step (about 7 s per minute of audio on 4 cores), which would stall every other request to the server
    and can outlast a web server's worker timeout."""

    def __init__(self, segmentation: Path, embedding: Path, threshold: float):
        self.args = [str(segmentation), str(embedding), str(threshold)]

    def turns(self, audio) -> list[Turn]:
        with tempfile.TemporaryDirectory() as folder:
            if isinstance(audio, np.memmap) and audio.filename:
                raw = audio.filename  # already on disk: not copied
            else:
                raw = str(Path(folder) / "audio.f32")
                np.asarray(audio, dtype="<f4").tofile(raw)
            package = Path(__file__).resolve().parent
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(package.parent), os.environ.get("PYTHONPATH")]))}
            command = f"from {package.name}.transcribe import find_turns_main; find_turns_main()"
            done = subprocess.run([sys.executable, "-c", command, *self.args, raw], capture_output=True, text=True, env=env)
        if done.returncode != 0:
            raise RuntimeError("Speaker separation failed: " + (done.stderr.strip().splitlines() or ["no output"])[-1])
        return [Turn(*turn) for turn in json.loads(done.stdout.strip().splitlines()[-1])]


def merge_minor_speakers(turns: list, embed: Callable[[list[tuple[float, float]]], np.ndarray],
                         share: float, floor: float) -> list[Turn]:
    """Give speakers with only a sliver of the speech to the main speaker whose voice is most alike.

    Clustering often splits one person into a main voice and a few short extra "speakers" (a laugh,
    a cough, a word said away from the microphone). A minor speaker is merged only when its voice is
    at least `floor` alike (cosine similarity) to a main speaker, so a quiet real participant stays.
    """
    talk: dict = {}
    for turn in turns:
        talk[turn.speaker] = talk.get(turn.speaker, 0.0) + turn.end - turn.start
    total = sum(talk.values())
    minor = {speaker for speaker, seconds in talk.items() if seconds < share * total}
    major = [speaker for speaker in talk if speaker not in minor]
    if not minor or not major:
        return [Turn(t.start, t.end, t.speaker) for t in turns]
    spans = {speaker: [(t.start, t.end) for t in turns if t.speaker == speaker] for speaker in talk}
    voices = {speaker: embed(spans[speaker]) for speaker in talk}
    target = {}
    for speaker in minor:
        alike = {other: float(np.dot(voices[speaker], voices[other])) for other in major}
        best = max(alike, key=alike.get)
        if alike[best] >= floor:
            target[speaker] = best
    return [Turn(t.start, t.end, target.get(t.speaker, t.speaker)) for t in turns]


def speech_spans(turns: list) -> list[tuple[float, float]]:
    """The union of the turns' times."""
    spans: list[list[float]] = []
    for turn in sorted(turns, key=lambda turn: (turn.start, turn.end)):
        if spans and turn.start <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], turn.end)
        else:
            spans.append([turn.start, turn.end])
    return [(start, end) for start, end in spans]


def smooth_labels(similarity: np.ndarray, switch: float) -> np.ndarray:
    """The label sequence with the highest total similarity less `switch` per change (Viterbi)."""
    count, groups = similarity.shape
    score = similarity[0].copy()
    back = np.zeros((count, groups), dtype=int)
    penalty = switch * (1 - np.eye(groups))
    for i in range(1, count):
        options = score[:, None] - penalty
        back[i] = np.argmax(options, axis=0)
        score = options[back[i], np.arange(groups)] + similarity[i]
    path = [int(np.argmax(score))]
    for i in range(count - 1, 0, -1):
        path.append(int(back[i][path[-1]]))
    return np.array(path[::-1])


def regroup_speakers(turns: list, centers: np.ndarray, voices: np.ndarray, *, distance: float | None = None,
                     switch: float | None = None, minor: float | None = None, passes: int | None = None) -> list:
    """Speaker turns over the same speech as `turns`, relabelled from voice fingerprints taken at `centers`
    (seconds, ascending; `voices` holds unit-length fingerprints, one per row). Settings left out are the
    REGROUP_ constants, read at each call."""
    distance = REGROUP_DISTANCE if distance is None else distance
    switch = REGROUP_SWITCH if switch is None else switch
    minor = REGROUP_MINOR if minor is None else minor
    passes = REGROUP_PASSES if passes is None else passes
    if len(centers) < 2:
        return list(turns)
    from scipy.cluster.hierarchy import fcluster, linkage
    labels = fcluster(linkage(voices, method="average", metric="cosine"), t=distance, criterion="distance") - 1
    for _ in range(passes):
        counts = np.bincount(labels)
        kept = [group for group in range(len(counts)) if counts[group] >= minor * len(labels)] or [int(np.argmax(counts))]
        centres = np.array([voices[labels == group].mean(axis=0) for group in kept])
        centres /= np.linalg.norm(centres, axis=1, keepdims=True)
        similarity = voices @ centres.T
        labels = np.zeros(len(centers), dtype=int)
        start = 0  # smoothed within each stretch of speech: a pause of over a second starts afresh
        for i in range(1, len(centers) + 1):
            if i == len(centers) or centers[i] - centers[i - 1] > VOICE_HOP + 0.85:
                labels[start:i] = smooth_labels(similarity[start:i], switch) if len(kept) > 1 else 0
                start = i
    # each stretch of speech takes, moment by moment, the label of the nearest window
    result = []
    for start, end in speech_spans(turns):
        inside = np.flatnonzero((centers >= start - VOICE_HOP) & (centers <= end + VOICE_HOP))
        if not len(inside):
            nearest = int(np.argmin(np.abs(centers - (start + end) / 2)))
            result.append(Turn(start, end, int(labels[nearest])))
            continue
        edge = start
        for a, b in zip(inside, inside[1:]):
            if labels[a] != labels[b]:
                middle = min(max((centers[a] + centers[b]) / 2, start), end)
                if middle > edge:
                    result.append(Turn(edge, middle, int(labels[a])))
                edge = middle
        if end > edge:
            result.append(Turn(edge, end, int(labels[inside[-1]])))
    return result


SHORTEST_PART = 0.4  # seconds: a shorter run of words is not split off as another speaker's line


def split_by_speaker(words: list, turns: list) -> list[tuple[object, list]]:
    """Consecutive words grouped by the speaker at each word's middle (else the nearest turn's)."""
    labels = []
    for word in words:
        speaker = speaker_at((word.start + word.end) / 2, turns)
        labels.append(speaker if speaker is not None else speaker_for(word.start, word.end, turns))
    runs: list[list] = []
    for word, speaker in zip(words, labels):
        if runs and runs[-1][0] == speaker:
            runs[-1][1].append(word)
        else:
            runs.append([speaker, [word]])
    # a run too short to be a reply joins the longer of its neighbours
    while len(runs) > 1:
        lengths = [run[1][-1].end - run[1][0].start for run in runs]
        i = min(range(len(runs)), key=lengths.__getitem__)
        if lengths[i] >= SHORTEST_PART:
            break
        if i == 0 or (i + 1 < len(runs) and lengths[i + 1] > lengths[i - 1]):
            runs[i + 1][1][:0] = runs[i][1]
        else:
            runs[i - 1][1].extend(runs[i][1])
        del runs[i]
        merged = [runs[0]]
        for run in runs[1:]:
            if run[0] == merged[-1][0]:
                merged[-1][1].extend(run[1])
            else:
                merged.append(run)
        runs = merged
    return [(speaker, part) for speaker, part in runs]


def speaker_at(moment: float, turns: list):
    for turn in turns:
        if turn.start <= moment < turn.end:
            return turn.speaker
    return None


def speaker_for(start: float, end: float, turns: list):
    """Speaker with the most overlap, else the nearest turn's speaker."""
    overlap: dict = {}
    for turn in turns:
        shared = min(end, turn.end) - max(start, turn.start)
        if shared > 0:
            overlap[turn.speaker] = overlap.get(turn.speaker, 0) + shared
    if overlap:
        return max(overlap, key=overlap.get)
    if not turns:
        return None
    middle = (start + end) / 2
    return min(turns, key=lambda turn: min(abs(turn.start - middle), abs(turn.end - middle))).speaker


def widen(regions: list[tuple[float, float]], pad: float, duration: float) -> list[tuple[float, float]]:
    """Add padding around each region without crossing into its neighbours."""
    result = []
    for index, (start, end) in enumerate(regions):
        low = (regions[index - 1][1] + start) / 2 if index else 0.0
        high = (end + regions[index + 1][0]) / 2 if index + 1 < len(regions) else duration
        result.append((max(low, start - pad), min(high, end + pad)))
    return result


def merge_close(regions: list[tuple[float, float]], gap: float, longest: float) -> list[tuple[float, float]]:
    """Join regions separated by short pauses, up to the longest allowed region."""
    result: list[tuple[float, float]] = []
    for start, end in regions:
        if result and start - result[-1][1] <= gap and end - result[-1][0] <= longest:
            result[-1] = (result[-1][0], end)
        else:
            result.append((start, end))
    return result


def limit_length(regions: list[tuple[float, float]], audio: np.ndarray, longest: float = MAX_REGION):
    """Cut long regions at their quietest point so each Whisper call stays short."""
    result = []
    pending = list(regions)
    while pending:
        start, end = pending.pop(0)
        if end - start <= longest:
            result.append((start, end))
            continue
        levels = frame_levels(audio, start, end)
        low, high = int(0.4 * longest * 50), int(longest * 50)
        window = levels[low:high]
        cut = start + (low + int(np.argmin(window))) * FRAME / SAMPLE_RATE if len(window) else start + longest
        result.append((start, cut))
        pending.insert(0, (cut, end))
    return result


def sound_spans(audio: np.ndarray, speech: list[tuple[float, float]], duration: float) -> list[tuple[float, float]]:
    """Loud stretches at least 0.6 s long that do not overlap speech."""
    levels = frame_levels(audio)
    if not len(levels):
        return []
    blocked = np.zeros(len(levels), dtype=bool)
    for start, end in speech:
        blocked[max(0, int((start - 0.3) * 50)):int(np.ceil((end + 0.3) * 50))] = True
    loud = (levels >= 0.02) & ~blocked
    edges = np.flatnonzero(np.diff(loud.astype(np.int8), prepend=0, append=0)).reshape(-1, 2)
    spans: list[tuple[int, int]] = []
    for first, last in edges:
        if spans and first - spans[-1][1] < SOUND_BRIDGE * 50 and not blocked[spans[-1][1]:first].any():
            spans[-1] = (spans[-1][0], last)
        else:
            spans.append((first, last))
    return [(first / 50, min(last / 50, duration)) for first, last in spans if last - first >= 30]


class Engine:
    """CPU transcription service. One recording is processed at a time."""

    def __init__(self, models: Path, whisper: str = "large-v3", threads: int = 4, parakeet: bool = True, telugu: bool = True,
                 review: bool = False, english_only: bool = False):
        if whisper not in WHISPER_MODELS:
            raise ValueError(f"Choose a Whisper model from {', '.join(WHISPER_MODELS)}.")
        self.models = Path(models)
        self.whisper_name = whisper
        self.parakeet = parakeet  # read English with Parakeet; False reads every language with Whisper
        self.telugu = telugu  # read Telugu with IndicConformer; False leaves Telugu to Whisper
        self.whisper_tail = False  # this recording's script needs silence after each region (see WHISPER_TAIL)
        self.review = review and parakeet  # Whisper and Cohere fill words Parakeet missed (English only)
        self.english_only = english_only and parakeet  # refuse recordings that are not mostly English
        self.threads = threads
        self.max_seconds = MAX_SECONDS
        self.lock = Lock()

    def _require(self, *names: str) -> list[Path]:
        paths = [self.models / name for name in names]
        missing = [path.name for path in paths if not path.is_file()]
        if missing:
            raise RuntimeError(f"Missing model files ({', '.join(missing)}). Run setup_models first.")
        return paths

    @cached_property
    def recognizer(self):
        import sherpa_onnx
        prefix = self.whisper_name
        encoder, decoder, tokens = self._require(
            f"{prefix}-encoder.int8.onnx", f"{prefix}-decoder.int8.onnx", "whisper-tokens.txt")
        tokens = hex_tokens(tokens)
        recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
            str(encoder), str(decoder), str(tokens), language="", task="transcribe", num_threads=self.threads)
        config = sherpa_onnx.OfflineRecognizerConfig()
        config.model_config.whisper = sherpa_onnx.OfflineWhisperModelConfig(
            encoder=str(encoder), decoder=str(decoder), language="", task="transcribe")
        return recognizer, config

    def _set_language(self, language: str) -> None:
        recognizer, config = self.recognizer
        if config.model_config.whisper.language != language:
            config.model_config.whisper.language = language
            recognizer.recognizer.set_config(config)

    def decode(self, audio: np.ndarray, start: float, end: float) -> tuple[str, str, None]:
        recognizer, _ = self.recognizer
        samples = np.asarray(audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)], dtype=np.float32)

        def read(tail: float):
            stream = recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, np.concatenate([samples, np.zeros(round(tail * SAMPLE_RATE), dtype=np.float32)]))
            recognizer.decode_stream(stream)
            return stream.result

        tail = max(0.0, min(WHISPER_TAIL, 30.0 - len(samples) / SAMPLE_RATE))
        result = read(tail if self.whisper_tail else 0.0)
        if not self.whisper_tail and tail and len(result.tokens) >= int(len(samples) / SAMPLE_RATE * WHISPER_PIECES) - 2:
            self.whisper_tail = True  # the limit cut this region short: read it again, and the rest with silence
            result = read(tail)
        return clean_text(whisper_text(result.tokens)), result.lang, None

    @cached_property
    def english_reader(self):
        import sherpa_onnx
        encoder, decoder, joiner, tokens = self._require(*(f"{PARAKEET}/{name}" for name in (
            "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")))
        self._require(f"{PARAKEET}/encoder.int8.weights")  # the encoder's weights, read with it
        return sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(encoder), decoder=str(decoder), joiner=str(joiner), tokens=str(tokens),
            model_type="nemo_transducer", num_threads=self.threads)

    def decode_english(self, audio: np.ndarray, start: float, end: float) -> tuple[str, str, list[Word] | None]:
        stream = self.english_reader.create_stream()
        lead = np.zeros(round(PARAKEET_LEAD * SAMPLE_RATE), dtype=np.float32)
        stream.accept_waveform(SAMPLE_RATE, np.concatenate(
            [lead, np.asarray(audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)], dtype=np.float32), lead]))
        self.english_reader.decode_stream(stream)
        result = stream.result
        # The pieces, not result.text: the text glues a word that starts with an apostrophe ('cause) to the one before.
        text = clean_text("".join(result.tokens))
        # Parakeet's word times, less the silence put in front of the region.
        pieces = piece_words(list(result.tokens), list(result.timestamps), list(result.durations), start - PARAKEET_LEAD)
        if self.review and pieces and [word[0] for word in pieces] == text.split():
            samples = np.asarray(audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)], dtype=np.float32)
            readings = self.second_readings(samples)
            pieces = fill_gaps(pieces, readings, start - PARAKEET_LEAD, end + PARAKEET_LEAD)
            pieces = take_agreed(pieces, *readings)
            text = " ".join(word[0] for word in pieces)
        if pieces and [word[0] for word in pieces] == text.split():
            pieces = join_letters(pieces)
            text = " ".join(word[0] for word in pieces)
        return text, "en", timed_words(text, pieces, start, end)

    @cached_property
    def checker(self):
        """Cohere Transcribe (Apache 2.0), the English reader Deaf 8 checks Whisper with."""
        import sherpa_onnx
        encoder, decoder, tokens = self._require(*(f"{COHERE}/{name}" for name in (
            "encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt")))
        self._require(f"{COHERE}/encoder.int8.onnx.data")  # the encoder's weights, read with it
        return sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
            str(encoder), str(decoder), str(tokens), num_threads=self.threads)

    def second_readings(self, samples: np.ndarray) -> list[str]:
        """Whisper's and Cohere's English readings of a stretch, for fill_gaps."""
        self._set_language("en")
        readings = []
        for recognizer, is_whisper in ((self.recognizer[0], True), (self.checker, False)):
            stream = recognizer.create_stream()
            if not is_whisper:
                stream.set_option("language", "en")
            stream.accept_waveform(SAMPLE_RATE, samples)
            recognizer.decode_stream(stream)
            readings.append(clean_text(whisper_text(stream.result.tokens) if is_whisper else stream.result.text))
        return readings

    @cached_property
    def identifier(self):
        import sherpa_onnx
        encoder, decoder = self._require("base-encoder.int8.onnx", "base-decoder.int8.onnx")
        return sherpa_onnx.SpokenLanguageIdentification(sherpa_onnx.SpokenLanguageIdentificationConfig(
            whisper=sherpa_onnx.SpokenLanguageIdentificationWhisperConfig(encoder=str(encoder), decoder=str(decoder)),
            num_threads=self.threads))

    def language_votes(self, audio: np.ndarray, regions: list[tuple[float, float]], first: int = 0,
                       last: int = LANGUAGE_SAMPLES) -> list[str]:
        """The language Whisper base hears in each region, from the `first` to the `last` longest."""
        longest = sorted(regions, key=lambda region: region[1] - region[0], reverse=True)[first:last]
        votes = []
        for start, end in longest:
            stream = self.identifier.create_stream()
            stream.accept_waveform(SAMPLE_RATE, np.asarray(audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)]))
            votes.append(self.identifier.compute(stream))
        return votes

    @cached_property
    def telugu_reader(self):
        import sherpa_onnx
        model, tokens = self._require(f"{TELUGU}/model.int8.onnx", f"{TELUGU}/tokens.txt")
        return sherpa_onnx.OfflineRecognizer.from_nemo_ctc(model=str(model), tokens=str(tokens), num_threads=self.threads)

    def decode_telugu(self, audio: np.ndarray, start: float, end: float) -> tuple[str, str, list[Word] | None]:
        stream = self.telugu_reader.create_stream()
        stream.accept_waveform(SAMPLE_RATE, np.asarray(audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)], dtype=np.float32))
        self.telugu_reader.decode_stream(stream)
        tokens, times = list(stream.result.tokens), list(stream.result.timestamps)
        text = clean_text("".join(tokens))
        # A piece lasts until the next one starts, up to TELUGU_PIECE, so a pause after a word is not part of it.
        durations = [min(later - now, TELUGU_PIECE) for now, later in zip(times, times[1:] + [end - start])]
        return text, "te", timed_words(text, piece_words(tokens, times, durations, start), start, end)

    @cached_property
    def diarizer(self) -> SpeakerSeparator:
        segmentation, embedding = self._require("segmentation.onnx", SPEAKER_MODEL)
        return SpeakerSeparator(segmentation, embedding, SPEAKER_THRESHOLD)

    @cached_property
    def embedder(self):
        import sherpa_onnx
        (model,) = self._require(SPEAKER_MODEL)
        return sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model), num_threads=2))

    def voice_windows(self, audio: np.ndarray, spans: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
        """Unit-length voice fingerprints of VOICE_WINDOW seconds every VOICE_HOP seconds within the spans,
        and the times they are centred on."""
        centers, voices = [], []
        shortest = SAMPLE_RATE // 2
        for start, end in spans:
            center = start + min(VOICE_HOP, (end - start) / 2)
            while center <= end:
                low, high = max(start, center - VOICE_WINDOW / 2), min(end, center + VOICE_WINDOW / 2)
                piece = np.asarray(audio[round(low * SAMPLE_RATE):round(high * SAMPLE_RATE)], dtype=np.float32)
                if len(piece) < shortest:
                    piece = np.pad(piece, (0, shortest - len(piece)))
                stream = self.embedder.create_stream()
                stream.accept_waveform(SAMPLE_RATE, piece)
                stream.input_finished()
                vector = np.array(self.embedder.compute(stream), dtype=np.float32)
                voices.append(vector / max(float(np.linalg.norm(vector)), 1e-9))
                centers.append(center)
                center += VOICE_HOP
        if not centers:  # no speaker turns: nothing to fingerprint
            return np.zeros(0), np.zeros((0, 0), dtype=np.float32)
        return np.array(centers), np.stack(voices)

    def voice_print(self, audio: np.ndarray, spans: list[tuple[float, float]], longest: float = 30.0) -> np.ndarray:
        """A unit-length voice embedding from up to `longest` seconds of the given spans, longest spans first."""
        pieces, kept = [], 0.0
        for start, end in sorted(spans, key=lambda span: span[0] - span[1]):
            if kept >= longest:
                break
            end = min(end, start + longest - kept)
            pieces.append(np.asarray(audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)], dtype=np.float32))
            kept += end - start
        sample = np.concatenate(pieces) if pieces else np.zeros(SAMPLE_RATE, dtype=np.float32)
        if len(sample) < SAMPLE_RATE:
            sample = np.pad(sample, (0, SAMPLE_RATE - len(sample)))
        stream = self.embedder.create_stream()
        stream.accept_waveform(SAMPLE_RATE, sample)
        stream.input_finished()
        vector = np.array(self.embedder.compute(stream), dtype=np.float32)
        return vector / max(float(np.linalg.norm(vector)), 1e-9)

    @cached_property
    def tagger(self):
        import sherpa_onnx
        model, labels = self._require("ced-small.int8.onnx", "sound-labels.csv")
        return sherpa_onnx.AudioTagging(sherpa_onnx.AudioTaggingConfig(
            model=sherpa_onnx.AudioTaggingModelConfig(ced=str(model), num_threads=2), labels=str(labels)))

    def speech_regions(self, audio: np.ndarray) -> list[tuple[float, float]]:
        import sherpa_onnx
        (silero,) = self._require("silero_vad.onnx")
        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(silero)
        config.silero_vad.min_silence_duration = 0.3
        config.silero_vad.threshold = VAD_THRESHOLD
        config.silero_vad.max_speech_duration = 20
        config.sample_rate = SAMPLE_RATE
        detector = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)
        window = config.silero_vad.window_size
        regions = []

        def drain():
            while not detector.empty():
                region = detector.front
                regions.append((region.start / SAMPLE_RATE,
                                min(len(audio), region.start + len(region.samples)) / SAMPLE_RATE))
                detector.pop()

        for offset in range(0, len(audio), window):
            frame = np.asarray(audio[offset:offset + window], dtype=np.float32)
            if len(frame) < window:
                frame = np.pad(frame, (0, window - len(frame)))
            detector.accept_waveform(frame)
            drain()
        detector.flush()
        drain()
        return regions

    def label_sound(self, audio: np.ndarray, start: float, end: float) -> str | None:
        """The best caption label for a sound. Related tagger classes (laughter, snicker, chuckle) add up."""
        sample = np.asarray(audio[round(start * SAMPLE_RATE):round(min(end, start + 5) * SAMPLE_RATE)], dtype=np.float32)
        if len(sample) < SAMPLE_RATE:
            sample = np.pad(sample, (0, SAMPLE_RATE - len(sample)))
        stream = self.tagger.create_stream()
        stream.accept_waveform(SAMPLE_RATE, sample)
        scores: dict[str, float] = {}
        for event in self.tagger.compute(stream, top_k=15):
            if event.name in SOUND_LABELS:
                label = SOUND_LABELS[event.name]
                scores[label] = min(1.0, scores.get(label, 0.0) + event.prob)
        best = max(scores, key=scores.get, default=None)
        return best if best and scores[best] >= SOUND_SCORE else None

    def voice_score(self, audio: np.ndarray, start: float, end: float) -> float:
        """The tagger's strongest voice label for a region, from 0 to 1."""
        sample = np.asarray(audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)], dtype=np.float32)
        if len(sample) < SAMPLE_RATE:
            sample = np.pad(sample, (0, SAMPLE_RATE - len(sample)))
        stream = self.tagger.create_stream()
        stream.accept_waveform(SAMPLE_RATE, sample)
        return max((event.prob for event in self.tagger.compute(stream, top_k=10) if event.name in VOICE_LABELS),
                   default=0.0)

    def transcribe(self, source: Path, workdir: Path, *, name: str = "Recording", language: str = "",
                   speakers: bool = True, events: bool = True,
                   progress: Progress = lambda fraction, stage: None) -> Transcript:
        with self.lock:
            self.whisper_tail = False
            progress(0.02, "Reading audio")
            audio = decode_audio(source, Path(workdir) / "audio.f32", self.max_seconds)
            duration = len(audio) / SAMPLE_RATE
            video = has_video(source)
            progress(0.06, "Finding speech")
            heard = audio
            if EVEN_LEVELS:
                heard = even_levels(Path(workdir) / "audio.f32", Path(workdir) / "even.f32")
                if len(heard) != len(audio):
                    heard = audio
            regions = self.speech_regions(heard)
            regions = merge_close(widen(regions, PAD, duration), MERGE_GAP, MAX_REGION)
            turns = []
            if speakers and regions:
                progress(0.1, "Separating speakers")
                raw_turns = self.diarizer.turns(audio)
                turns = raw_turns
                if MINOR_SPEAKER > 0:
                    turns = merge_minor_speakers(turns, lambda spans: self.voice_print(heard, spans), MINOR_SPEAKER, MINOR_ALIKE)
                # Stretches are read as the separator's turns cut them, so the speech model keeps its context;
                # lines are then split by word where the regrouped voices say the speaker changes.
                regions = split_at_turns(regions, turns)
                if REGROUP:
                    centers, voices = self.voice_windows(audio, speech_spans(raw_turns))
                    turns = regroup_speakers(raw_turns, centers, voices)
            regions = limit_length(regions, audio)
            if self.english_only:
                language = ""  # always checked: the menu is hidden, and a request could still name a language
            english, telugu = language == "en", language == "te"
            if self.english_only and regions:
                progress(0.22, "Checking the language")
                votes = Counter(self.language_votes(heard, regions))
                if votes["en"] / max(votes.total(), 1) < ENGLISH_ONLY_SHARE:
                    raise MediaError(NOT_ENGLISH)
                english = True
            elif (self.parakeet or self.telugu) and regions and not language:
                progress(0.22, "Detecting language")
                votes = Counter(self.language_votes(heard, regions))
                english = votes["en"] / max(votes.total(), 1) >= ENGLISH_SHARE
                if not english and self.telugu:
                    votes.update(self.language_votes(heard, regions, LANGUAGE_SAMPLES, TELUGU_SAMPLES))
                    telugu = votes["te"] > 0 and votes["te"] == max(votes.values())
            if self.parakeet and english:
                read = self.decode_english
            elif self.telugu and telugu:
                read = self.decode_telugu
            else:
                self._set_language(language)
                read = self.decode
            segments = []
            laughs: list[tuple[float, float]] = []
            keys: dict = {}
            for number, (start, end) in enumerate(regions, 1):
                progress(0.25 + 0.68 * number / max(len(regions), 1), f"Transcribing {number} of {len(regions)}")
                text, spoken, words = read(heard, start, end)
                if not text or (text.casefold() in FILLER_HALLUCINATIONS and end - start < 2):
                    continue
                if self.voice_score(heard, start, end) < VOICE_SCORE:
                    continue  # not a voice; the sound pass below can still label it
                if LAUGH.match(text):
                    laughs.append((start, end))  # "Ha ha ha" is laughter, captioned as a sound
                    continue
                words = words or align_words(text, start, end, heard)  # Whisper gives no word times
                if turns and words:
                    parts = split_by_speaker(words, turns)
                else:
                    parts = [(speaker_for(start, end, turns) if turns else 0, words)]
                for speaker, part in parts:
                    key = keys.setdefault(speaker, f"S{len(keys) + 1}")
                    part_text = " ".join(word.text for word in part) if len(parts) > 1 else text
                    # The region was padded; the words' times mark where the speech is.
                    first, last = (part[0].start, part[-1].end) if part else (start, end)
                    segments.append(Segment(0, round(first, 3), round(last, 3), part_text, key, spoken or language,
                                            "speech", part or None))
            if events:
                speech = [(segment.start, segment.end) for segment in segments]
                spans = sound_spans(audio, speech, duration)
                for number, (start, end) in enumerate(spans[:400], 1):
                    progress(0.94 + 0.05 * number / len(spans), "Tagging sounds")
                    label = self.label_sound(audio, start, end)
                    if not label:
                        continue
                    previous = segments[-1] if segments and segments[-1].kind == "event" else None
                    if previous and previous.text == f"({label})" and start - previous.end < 1.0:
                        previous.end = round(end, 3)  # one event, briefly interrupted
                    else:
                        segments.append(Segment(0, round(start, 3), round(end, 3), f"({label})", kind="event"))
                for start, end in laughs:
                    if not any(s.kind == "event" and s.start < end and s.end > start for s in segments):
                        segments.append(Segment(0, round(start, 3), round(end, 3), "(laughter)", kind="event"))
            if not segments:
                raise MediaError("No speech or recognisable sound was found in this recording.")
            progress(1.0, "Done")
            return Transcript(name, duration, segments, has_video=video)


def local_engine() -> Engine:
    models = Path(os.environ.get("TRANSCRIPT_MODELS", Path(__file__).parent / ".models"))
    threads = int(os.environ.get("TRANSCRIPT_THREADS", "4"))
    parakeet = os.environ.get("TRANSCRIPT_PARAKEET", "1") != "0"
    telugu = os.environ.get("TRANSCRIPT_TELUGU", "1") != "0"
    review = os.environ.get("TRANSCRIPT_REVIEW", "0") == "1"
    english_only = os.environ.get("TRANSCRIPT_ENGLISH_ONLY", "0") == "1"
    return Engine(models, os.environ.get("TRANSCRIPT_WHISPER", "large-v3"), threads=max(1, threads), parakeet=parakeet,
                  telugu=telugu, review=review, english_only=english_only)
