"""Build a real-meeting test set from the AMI Meeting Corpus (CC BY 4.0).

python ami.py ANNOTATIONS AUDIO OUT [KIND]

ANNOTATIONS is the unpacked ami_public_manual_1.6.2.zip; AUDIO holds <meeting>.<KIND>.wav files
(KIND is Mix-Headset by default, or Array1-01 for one far-field microphone). Writes a 10-minute
excerpt of each meeting with a reference in the same format as gen.py, to OUT/dev and OUT/test.

The splits are AMI's own: practice meetings come from its development set, held-out meetings
from its evaluation set, so no speaker or room is shared.
"""

import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SPLITS = {
    "dev": ["ES2011a", "ES2011b", "IS1008a", "IS1008b", "TS3004a", "TS3004b", "IB4001", "IB4010",
            "ES2011c", "ES2011d", "IS1008c", "IS1008d", "TS3004c", "TS3004d", "IB4002", "IB4003", "IB4004", "IB4011"],
    "test": ["EN2002a", "EN2002b", "EN2002c", "EN2002d", "ES2004a", "ES2004b", "ES2004c", "ES2004d",
             "IS1009a", "IS1009b", "IS1009c", "IS1009d", "TS3003a", "TS3003b", "TS3003c", "TS3003d"],
}
LENGTH = 600.0
# Minutes 5 to 15 of every meeting (past the start-of-meeting setup), then minutes 15 to 25 of every
# meeting long enough. Items are numbered in this order, so adding windows or meetings later keeps the
# names of items that already exist.
WINDOWS = [(300.0, False), (900.0, True)]
GAP = 0.5  # a speaker's words further apart than this start a new reference segment
NITE = "{http://nite.sourceforge.net/}"


def duration_of(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out)


def spelled(word: str) -> str:
    """AMI writes letters said one by one as T_V_ and a clipped okay as 'kay; people and Whisper write TV, okay."""
    if word.lower() == "'kay":
        return "okay"
    return word.replace("_", "") if re.fullmatch(r"(?:[A-Za-z]_)+(?:'?s)?", word) else word


def speaker_items(path: Path):
    """Words and vocal sounds of one speaker, with times."""
    words, sounds = [], []
    for element in ET.parse(path).getroot():
        start, end = element.get("starttime"), element.get("endtime")
        if start is None or end is None:
            continue
        start, end = float(start), float(end)
        tag = element.tag.replace(NITE, "")
        if tag == "w" and element.get("punc") != "true" and element.get("trunc") != "true" and element.text:
            words.append((start, max(end, start + 0.05), spelled(element.text.strip())))
        elif tag == "vocalsound":
            sounds.append((start, end, element.get("type", "other")))
    return words, sounds


def build(annotations: Path, audio: Path, out: Path, kind: str):
    for split, meetings in SPLITS.items():
        folder = out / split
        folder.mkdir(parents=True, exist_ok=True)
        jobs = [(start, strict, meeting) for start, strict in WINDOWS for meeting in meetings]
        for number, (first, strict, meeting) in enumerate(jobs, 1):
            source = audio / f"{meeting}.{kind}.wav"
            if not source.exists():
                print(f"{meeting}: no audio, skipped")
                continue
            total = duration_of(source)
            if strict and total < first + LENGTH:
                continue  # too short for a second window
            start = first if total >= first + LENGTH else max(0.0, total - LENGTH)
            end = min(total, start + LENGTH)
            segments, all_words, events = [], [], []
            for path in sorted((annotations / "words").glob(f"{meeting}.*.words.xml")):
                speaker = path.name.split(".")[1]
                words, sounds = speaker_items(path)
                inside = [(a - start, b - start, t) for a, b, t in words if a >= start and b <= end]
                all_words.extend(inside)
                run = []
                for word in inside + [None]:
                    if run and (word is None or word[0] - run[-1][1] > GAP):
                        segments.append({"start": round(run[0][0], 3), "end": round(run[-1][1], 3), "speaker": speaker,
                                         "text": " ".join(t for _, _, t in run),
                                         "words": [[round(a, 3), round(b, 3), t] for a, b, t in run]})
                        run = []
                    if word:
                        run.append(word)
                for a, b, kind_ in sounds:
                    if a >= start and b <= end:
                        events.append((a - start, b - start, kind_))
            spoken = [(a, b) for a, b, _ in all_words]
            refs_events = []
            for a, b, kind_ in sorted(events):
                # A laugh is a target only when nobody talks over it and it is long enough to tag;
                # every other vocal sound is listed without a label, so it is neither a target nor an excuse.
                alone = not any(x < b + 0.3 and y > a - 0.3 for x, y in spoken)
                label = {"laugh": "laughter", "cough": "cough"}.get(kind_) if alone and b - a >= 0.6 else None
                refs_events.append({"start": round(a, 3), "end": round(b, 3), "category": kind_, "label": label})
            item = f"{split}-{number:03d}-{meeting}" + ("-later" if strict else "")
            target = folder / f"{item}.wav"
            if not os.environ.get("REFS_ONLY") and not target.exists():
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(end - start), "-i", str(source),
                               "-ac", "1", "-ar", "16000", str(target)], check=True)
            ref = {"id": item, "file": target.name, "category": meeting[:2], "duration": round(end - start, 3),
                   "segments": sorted(segments, key=lambda s: s["start"]), "events": refs_events,
                   "notes": {"meeting": meeting, "audio": kind, "from_seconds": start}}
            (folder / f"{item}.json").write_text(json.dumps(ref, indent=1))
            print(item, f"{len(all_words)} words", f"{len({s['speaker'] for s in segments})} speakers",
                  f"{sum(1 for e in refs_events if e['label'])} target sounds")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "Mix-Headset")
