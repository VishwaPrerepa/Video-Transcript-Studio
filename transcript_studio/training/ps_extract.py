"""Extract People's Speech utterances to FLAC files plus a manifest.  python -I ps_extract.py SHARD.parquet OUTDIR NAME [MAX_HOURS] [EVERY]
Keeps 1-20 s utterances; EVERY=n keeps every n-th one (spreads a small sample over many recordings)."""
import json, sys
from pathlib import Path
import pyarrow.parquet as pq
shard, out, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
max_hours = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9; every = int(sys.argv[5]) if len(sys.argv) > 5 else 1
(out / name).mkdir(parents=True, exist_ok=True)
pf = pq.ParquetFile(shard); total = 0.0; rows = []; i = -1
for batch in pf.iter_batches(batch_size=256, columns=["id", "audio", "duration_ms", "text"]):
    for r in batch.to_pylist():
        i += 1
        d = r["duration_ms"] / 1000
        if not (1.0 <= d <= 20.0) or not r["text"].strip() or i % every: continue
        path = out / name / f"{i:06d}.flac"
        path.write_bytes(r["audio"]["bytes"])
        rows.append({"audio": str(path), "duration": d, "ref": r["text"].strip(), "source": r["id"].split("/")[0]})
        total += d
        if total > max_hours * 3600: break
    if total > max_hours * 3600: break
with open(out / f"{name}.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(name, len(rows), "utterances", round(total / 3600, 2), "hours from", len({r['source'] for r in rows}), "recordings")
