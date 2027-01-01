"""Is version B really better than version A? A paired bootstrap over recordings.

python compare.py SET_DIR SPLIT HYP_A HYP_B

Recordings are resampled with replacement 10,000 times; each time both versions are scored on
the same sample. A difference whose 95% range stays on one side of zero is unlikely to be chance.
"""
import json, sys
from pathlib import Path
import numpy as np
from score import score_item

root, split, a_dir, b_dir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
names = sorted(p.name for p in a_dir.glob("*.json") if (b_dir / p.name).exists())
rows = []
for name in names:
    ref = json.load(open(root / split / name))
    a, b = (score_item(ref, json.load(open(d / name))) for d in (a_dir, b_dir))
    rows.append([[x["sub"] + x["dele"] + x["ins"], x["ref_words"], x["miss"] + x["fa"] + x["conf"], x["speech_frames"],
                  x["hyp_speakers"] == x["ref_speakers"], x["ref_speakers"] > 0] for x in (a, b)])
data = np.array(rows, dtype=float)  # recording, version, measure
rng = np.random.default_rng(0)
samples = rng.integers(0, len(names), size=(10000, len(names)))


def measure(sample, version, top, bottom):
    picked = data[sample, version]
    return 100 * picked[..., top].sum(-1) / np.maximum(picked[..., bottom].sum(-1), 1)


print(f"{len(names)} recordings scored by both versions")
for label, top, bottom in (("word error rate", 0, 1), ("speaker time wrong (DER)", 2, 3)):
    full = np.arange(len(names))
    diff = measure(samples, 1, top, bottom) - measure(samples, 0, top, bottom)
    low, high = np.percentile(diff, [2.5, 97.5])
    print(f"{label:26s} A {measure(full, 0, top, bottom):5.1f}%  B {measure(full, 1, top, bottom):5.1f}%  "
          f"B-A {measure(full, 1, top, bottom) - measure(full, 0, top, bottom):+5.1f} points, 95% range {low:+.1f} to {high:+.1f}")
talk = data[:, 0, 5] > 0  # recordings with no speech have no speaker count to get right
right = data[talk, :, 4].sum(0)
print(f"right number of speakers   A {int(right[0])}/{int(talk.sum())}  B {int(right[1])}/{int(talk.sum())}")
