"""Compare two Parakeet folders (sherpa-onnx int8, read as the app does) on clips, with a paired bootstrap over recordings.
python -I heldout.py MODEL_A MODEL_B ROWS.jsonl [THREADS]"""
import json, random, re, sys
import numpy as np, soundfile as sf, sherpa_onnx, jiwer
from whisper_normalizer.english import EnglishTextNormalizer
norm = EnglishTextNormalizer()
def rec(d):
    return sherpa_onnx.OfflineRecognizer.from_transducer(encoder=d + "/encoder.int8.onnx", decoder=d + "/decoder.int8.onnx",
        joiner=d + "/joiner.int8.onnx", tokens=d + "/tokens.txt", model_type="nemo_transducer", num_threads=int(sys.argv[4]) if len(sys.argv) > 4 else 4)
models = [rec(sys.argv[1]), rec(sys.argv[2])]
pad = np.zeros(4000, np.float32); by = {}; tot = [[0, 0, 0] for _ in models]
for l in open(sys.argv[3]):
    r = json.loads(l); R = norm(r.get("ref") or r["text"])
    if not R.strip(): continue
    x, rate = sf.read(r["audio"], dtype="float32"); x = np.concatenate([pad, x if x.ndim == 1 else x.mean(1), pad])
    g = r.get("source") or re.split(r"[-_.]", r["audio"].split("/")[-1])[0]
    e = by.setdefault(g, [0, 0, 0])
    for k, m in enumerate(models):
        s = m.create_stream(); s.accept_waveform(rate, x); m.decode_stream(s)
        w = jiwer.process_words(R, norm(s.result.text) or "-")
        e[k] += w.substitutions + w.deletions + w.insertions
        tot[k][0] += w.substitutions; tot[k][1] += w.deletions; tot[k][2] += w.insertions
    e[2] += len(R.split())
keys = list(by); n = sum(by[g][2] for g in keys); rng = random.Random(1); d = []
for _ in range(10000):
    s = [rng.choice(keys) for _ in keys]
    d.append((sum(by[g][1] for g in s) - sum(by[g][0] for g in s)) / sum(by[g][2] for g in s))
d.sort()
print(f"{sys.argv[3].split('/')[-2]}/{sys.argv[3].split('/')[-1]}: {100*sum(by[g][0] for g in keys)/n:.2f}% -> {100*sum(by[g][1] for g in keys)/n:.2f}% "
      f"(change 95% range {100*d[250]:+.2f} to {100*d[9750]:+.2f}; {len(keys)} recordings, {n} words; sub/del/ins {tot[0]} -> {tot[1]})")
