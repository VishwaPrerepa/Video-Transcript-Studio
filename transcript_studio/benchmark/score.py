"""Score transcripts against the references.

python score.py SET_DIR SPLIT HYP_DIR [--details]
"""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import jiwer
from whisper_normalizer.english import EnglishTextNormalizer

norm = EnglishTextNormalizer()
STEP = 0.1
# British -ise/-isation spellings the normalizer's word list misses (recogniser, characterisation);
# applied to both sides, so it only joins spellings, never changes which words match
BRITISH = re.compile(r"(?<=[a-z]{3})is(e|es|ed|er|ers|ing|ation|ations)\b")


def normalize(text):
    return " ".join(BRITISH.sub(r"iz\1", norm(text)).split())


def frames(spans, duration, key):
    labels = [None] * (int(duration / STEP) + 2)
    for span in spans:
        for i in range(int(span["start"] / STEP), min(len(labels), int(span["end"] / STEP) + 1)):
            if labels[i] is None:
                labels[i] = span[key]
    return labels


def diarization(ref, hyp, duration):
    r = frames(ref, duration, "speaker")
    h = frames([s for s in hyp if s["kind"] == "speech"], duration, "speaker")
    pairs = Counter((a, b) for a, b in zip(r, h) if a and b)
    mapping, used = {}, set()
    for (a, b), _ in pairs.most_common():
        if a not in mapping and b not in used:
            mapping[a] = b
            used.add(b)
    speech = sum(1 for a in r if a)
    miss = sum(1 for a, b in zip(r, h) if a and not b)
    false_alarm = sum(1 for a, b in zip(r, h) if b and not a)
    confusion = sum(1 for a, b in zip(r, h) if a and b and mapping.get(a) != b)
    return speech, miss, false_alarm, confusion


def score_item(ref, hyp):
    ref_text = normalize(" ".join(s["text"] for s in sorted(ref["segments"], key=lambda s: s["start"])))
    hyp_speech = [s for s in hyp["segments"] if s["kind"] == "speech"]
    hyp_text = normalize(" ".join(s["text"] for s in hyp_speech))
    item = {"id": ref["id"], "category": ref["category"], "ref_words": len(ref_text.split())}
    if ref_text:
        out = jiwer.process_words(ref_text, hyp_text or "")
        item.update(sub=out.substitutions, dele=out.deletions, ins=out.insertions)
        item["pairs"] = []
        for chunk in out.alignments[0]:
            if chunk.type != "equal":
                r = " ".join(out.references[0][chunk.ref_start_idx:chunk.ref_end_idx])
                h = " ".join(out.hypotheses[0][chunk.hyp_start_idx:chunk.hyp_end_idx])
                item["pairs"].append((chunk.type, r, h))
    else:
        item.update(sub=0, dele=0, ins=len(hyp_text.split()), pairs=[("insert", "", hyp_text)] if hyp_text else [])
    speech, miss, fa, conf = diarization(ref["segments"], hyp["segments"], ref["duration"])
    item.update(speech_frames=speech, miss=miss, fa=fa, conf=conf,
                ref_speakers=len({s["speaker"] for s in ref["segments"]}),
                hyp_speakers=len({s["speaker"] for s in hyp_speech}))
    # sound events
    hyp_events = [s for s in hyp["segments"] if s["kind"] == "event"]
    found, wrong, spurious = 0, [], []
    targets = [e for e in ref["events"] if e["label"]]
    for e in targets:
        near = [h for h in hyp_events if h["start"] < e["end"] + 1 and h["end"] > e["start"] - 1]
        if any(h["text"] == f"({e['label']})" for h in near):
            found += 1
        else:
            wrong.append((e["category"], [h["text"] for h in near]))
    for h in hyp_events:
        near = [e for e in ref["events"] if h["start"] < e["end"] + 1 and h["end"] > e["start"] - 1]
        if not any(e["label"] and h["text"] == f"({e['label']})" for e in near):
            spurious.append((h["text"], [e["category"] for e in near], round(h["start"], 1)))
    item.update(events=len(targets), events_found=found, events_missed=wrong, events_spurious=spurious,
                hyp_events=len(hyp_events))
    # words written over non-speech sounds (hallucination)
    item["words_over_sounds"] = [s["text"] for s in hyp_speech
                                 if not any(s["start"] < r["end"] and s["end"] > r["start"] for r in ref["segments"])]
    return item


def main():
    root, split, hyp_dir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    details = "--details" in sys.argv
    items = []
    for ref_path in sorted((root / split).glob("*.json")):
        hyp_path = hyp_dir / ref_path.name
        if hyp_path.exists():
            items.append(score_item(json.loads(ref_path.read_text()), json.loads(hyp_path.read_text())))
    by_cat = defaultdict(list)
    for it in items:
        by_cat[it["category"]].append(it)
    def line(name, group):
        words = sum(i["ref_words"] for i in group)
        errors = sum(i["sub"] + i["dele"] + i["ins"] for i in group)
        speech = sum(i["speech_frames"] for i in group)
        der = sum(i["miss"] + i["fa"] + i["conf"] for i in group if i["speech_frames"]) / max(speech, 1)
        spk_ok = sum(i["ref_speakers"] == i["hyp_speakers"] for i in group if i["ref_speakers"])
        spk_n = sum(1 for i in group if i["ref_speakers"])
        ev = sum(i["events"] for i in group)
        ev_found = sum(i["events_found"] for i in group)
        spurious = sum(len(i["events_spurious"]) for i in group)
        halluc = sum(len(" ".join(i["words_over_sounds"]).split()) for i in group)
        wer = f"{100 * errors / words:5.1f}%" if words else "   - "
        print(f"{name:10s} n={len(group):3d}  WER {wer}  (S{sum(i['sub'] for i in group)} D{sum(i['dele'] for i in group)} I{sum(i['ins'] for i in group)})"
              f"  DER {100 * der:5.1f}%  speakers right {spk_ok}/{spk_n}  events {ev_found}/{ev}  false events {spurious}"
              f"  words over sounds {halluc}")
    for name in sorted(by_cat):
        line(name, by_cat[name])
    line("ALL", items)
    if details:
        print()
        for it in items:
            problems = []
            if it["pairs"]:
                problems.append("words: " + "; ".join(f"{t[:3]} '{r}'→'{h}'" for t, r, h in it["pairs"][:12]))
            if it["ref_speakers"] != it["hyp_speakers"] and it["ref_speakers"]:
                problems.append(f"speakers {it['hyp_speakers']} (want {it['ref_speakers']})")
            if it["speech_frames"] and (it["miss"] + it["fa"] + it["conf"]) / it["speech_frames"] > 0.1:
                problems.append(f"DER miss {it['miss']} fa {it['fa']} conf {it['conf']} of {it['speech_frames']}")
            if it["events_missed"]:
                problems.append(f"missed events {it['events_missed']}")
            if it["events_spurious"]:
                problems.append(f"false events {it['events_spurious']}")
            if it["words_over_sounds"]:
                problems.append(f"words over sounds {it['words_over_sounds']}")
            if problems:
                print(it["id"], "|", " | ".join(problems))


if __name__ == "__main__":
    main()
