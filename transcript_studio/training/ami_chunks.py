"""Cut AMI meetings into clips with styled targets.  python -I ami_chunks.py KIND OUTDIR NAME MEETING...
Clips break where nobody speaks for >= 0.4 s, last 1-20 s, and are skipped when speakers overlap for > 10% of the clip."""
import os, json, re, sys, html
from pathlib import Path
import numpy as np, soundfile as sf
S = Path(os.environ["AMI_DIR"])
kind, out, name, meetings = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
FILLER = {"um", "uh", "mm", "hmm", "mhm", "mmm", "mm-hmm", "hm", "er", "erm"}
W = re.compile(r'<w nite:id="[^"]*" starttime="([\d.]+)" endtime="([\d.]+)"([^>]*)>([^<]*)</w>')
def words(meeting):
    items = []
    for path in sorted((S / "ann" / "words").glob(f"{meeting}.*.words.xml")):
        spk = path.name.split(".")[1]; last = None
        for m in W.finditer(path.read_text(encoding="latin-1")):
            s, e, attrs, text = float(m.group(1)), float(m.group(2)), m.group(3), html.unescape(m.group(4)).strip()
            if 'punc="true"' in attrs:
                if last is not None and items[last][3][-1] not in ".?!,": items[last][3] += text
                continue
            if 'trunc="true"' in attrs or not text or text.lower().strip("-") in FILLER:
                continue
            items.append([s, e, spk, text]); last = len(items) - 1
    return sorted(items)
rows = []; (out / name).mkdir(parents=True, exist_ok=True)
for meeting in meetings:
    wav = S / "audio" / f"{meeting}.{kind}.wav"
    if not wav.is_file(): print("missing", wav); continue
    audio, sr = sf.read(wav, dtype="float32"); assert sr == 16000
    if audio.ndim > 1: audio = audio.mean(1)
    ws = words(meeting); i = 0
    while i < len(ws):
        j, end = i, ws[i][1]
        while j + 1 < len(ws) and ws[j + 1][0] - end < 0.4 and max(end, ws[j + 1][1]) - ws[i][0] <= 20: j += 1; end = max(end, ws[j][1])
        chunk = ws[i:j + 1]; start = ws[i][0]; i = j + 1
        if not 1.0 <= end - start <= 20: continue
        # overlap: time where two speakers' words overlap
        grid = np.zeros(int((end - start) * 100) + 2, dtype=np.int8); per = {}
        for s, e, spk, _ in chunk: per.setdefault(spk, np.zeros_like(grid))[int((s - start) * 100):int((e - start) * 100) + 1] = 1
        overlap = (sum(per.values()) > 1).mean() if per else 0
        if overlap > 0.10: continue
        # order by speaker turn: consecutive words of a speaker stay together
        runs = []
        for spk in sorted(per):
            mine = [w for w in chunk if w[2] == spk]
            for w in mine:
                if runs and runs[-1][0] == spk and w[0] - runs[-1][2] < 0.6: runs[-1][1].append(w[3]); runs[-1][2] = w[1]
                else: runs.append([spk, [w[3]], w[1], w[0]])
        runs.sort(key=lambda r: r[3])
        text = " ".join(" ".join(r[1]) for r in runs)
        text = text[:1].upper() + text[1:]
        a, b = max(0, int((start - 0.15) * sr)), min(len(audio), int((end + 0.15) * sr))
        path = out / name / f"{meeting}-{kind}-{start:08.2f}.flac"; sf.write(path, audio[a:b], sr)
        rows.append({"audio": str(path), "duration": (b - a) / sr, "ref": text, "text": text, "source": meeting})
with open(out / f"{name}.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(name, len(rows), "clips", round(sum(r["duration"] for r in rows) / 3600, 2), "hours from", len(meetings), "meetings")
