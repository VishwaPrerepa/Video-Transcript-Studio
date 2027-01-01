"""Read a manifest with the app's Parakeet and write training targets in Parakeet's own style.
python -I restyle.py IN.jsonl OUT.jsonl [THREADS]
The words come from the human transcript; capitals, punctuation and number formatting come from Parakeet where the
two agree in meaning. Each row also gets 'hyp' (Parakeet's reading) and 'errors'/'words' (after Whisper's normalizer)."""
import os, json, re, sys, time
from difflib import SequenceMatcher
import numpy as np, soundfile as sf, sherpa_onnx
from whisper_normalizer.english import EnglishTextNormalizer
P = os.path.join(os.environ.get("TRANSCRIPT_MODELS", ".models"), "parakeet-tdt-0.6b-v2", "")
norm = EnglishTextNormalizer()
rec = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=P + "encoder.int8.onnx", decoder=P + "decoder.int8.onnx",
    joiner=P + "joiner.int8.onnx", tokens=P + "tokens.txt", model_type="nemo_transducer", num_threads=int(sys.argv[3]) if len(sys.argv) > 3 else 4)
LEAD = np.zeros(4000, dtype=np.float32)
def read(audio):
    s = rec.create_stream(); s.accept_waveform(16000, np.concatenate([LEAD, audio, LEAD])); rec.decode_stream(s)
    return " ".join("".join(s.result.tokens).replace("\u2581", " ").split())
key = lambda w: re.sub(r"[^a-z0-9']", "", w.lower())
def fixi(w): return re.sub(r"^i(?='|$)", "I", w)
def styled(ref, hyp):
    r, h = ref.split(), hyp.split()
    out = []
    def ends(): return not out or out[-1][-1] in ".?!"
    for op, a, b, c, d in SequenceMatcher(None, [key(x) for x in r], [key(x) for x in h], autojunk=False).get_opcodes():
        if op == "equal":
            span = list(h[c:d])
            starts_sentence_in_hyp = c == 0 or h[c - 1][-1] in ".?!"
            if starts_sentence_in_hyp and out and not ends() and span[0][:1].isupper() and not re.match(r"I('|$)", span[0]):
                span[0] = span[0][:1].lower() + span[0][1:]
            out += span; continue
        if op == "insert":
            tail = re.search(r"[.?!,]$", h[d - 1])
            if tail and out and out[-1][-1] not in ".?!": out[-1] = out[-1].rstrip(",") + tail.group()
            continue
        ref_span = [fixi(x) for x in r[a:b]]
        if op == "replace" and (any(ch.isdigit() for ch in "".join(h[c:d])) and not any(ch.isdigit() for ch in "".join(ref_span))
                                or norm(" ".join(h[c:d])) == norm(" ".join(ref_span))):
            out += h[c:d]; continue  # the same words, written another way: keep Parakeet's form
        if op == "replace":
            if h[c][:1].isupper(): ref_span[0] = ref_span[0][:1].upper() + ref_span[0][1:]
            tail = re.search(r"[.?!,]$", h[d - 1])
            if tail: ref_span[-1] += tail.group()
        elif ends():
            ref_span[0] = ref_span[0][:1].upper() + ref_span[0][1:]
        out += ref_span
    if out and out[-1][-1] == "," : out[-1] = out[-1][:-1] + "."
    if out and h and h[-1][-1] in ".?!" and out[-1][-1] not in ".?!": out[-1] += h[-1][-1]
    text = " ".join(out)
    return text[:1].upper() + text[1:]
import jiwer
src, dst = sys.argv[1], sys.argv[2]
done = {}
try:
    for l in open(dst): x = json.loads(l); done[x["audio"]] = x
except FileNotFoundError: pass
t0 = time.time(); n = 0
with open(dst, "a") as f:
    for l in open(src):
        x = json.loads(l)
        if x["audio"] in done: continue
        audio, sr = sf.read(x["audio"], dtype="float32")
        if audio.ndim > 1: audio = audio.mean(1)
        assert sr == 16000, sr
        x["hyp"] = read(audio)
        x["text"] = styled(x["ref"], x["hyp"])
        R, H = norm(x["ref"]), norm(x["hyp"])
        if R.strip():
            m = jiwer.process_words(R, H or "-"); x["errors"], x["words"] = m.substitutions + m.deletions + m.insertions, len(R.split())
        else:
            x["errors"], x["words"] = len(H.split()), 0
        f.write(json.dumps(x) + "\n"); n += 1
print(src, n, "read in", round(time.time() - t0), "s")
