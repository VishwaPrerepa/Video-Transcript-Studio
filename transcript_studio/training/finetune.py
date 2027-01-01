"""Fine-tune Parakeet TDT 0.6B v2 on CPU.  python -I finetune.py CONFIG.json
CONFIG: {"out": dir, "layers": 4, "lr": 1e-5, "batch_seconds": 60, "steps": 1200, "eval_every": 200,
         "train": [[jsonl, weight, max_error_rate], ...], "eval": {"name": jsonl, ...}, "threads": 4, "seed": 1}
Writes OUT/log.txt, OUT/eval-STEP.json (per-utterance readings) and OUT/step-STEP.pt (trained layers only)."""
import json, math, os, random, resource, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch
cfg = json.load(open(sys.argv[1])); out = Path(cfg["out"]); out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(cfg.get("threads", 4)); torch.manual_seed(cfg.get("seed", 1)); rng = random.Random(cfg.get("seed", 1))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tdt_fast import TDTLossFast
from nemo.collections.asr.models import ASRModel
from whisper_normalizer.english import EnglishTextNormalizer
import jiwer
norm = EnglishTextNormalizer()
log = open(out / "log.txt", "a")
def say(*a):
    line = " ".join(str(x) for x in a); print(line, flush=True); log.write(line + "\n"); log.flush()
model = ASRModel.restore_from(os.environ["PARAKEET_NEMO"], map_location="cpu")
model.joint.set_fuse_loss_wer(False)
blank = model.joint.num_classes_with_blank - 1 - model.joint.num_extra_outputs
model.loss = TDTLossFast(blank, [0, 1, 2, 3, 4], 0.02)
for p in model.parameters(): p.requires_grad = False
for layer in model.encoder.layers[-cfg.get("layers", 4):]:
    for p in layer.parameters(): p.requires_grad = True
if cfg.get("train_decoder", True):
    for p in list(model.decoder.parameters()) + list(model.joint.parameters()): p.requires_grad = True
names = [n for n, p in model.named_parameters() if p.requires_grad]
params = [p for p in model.parameters() if p.requires_grad]
def train_mode():
    """Training mode for the trained layers only; the frozen part, and every batch norm, keep their statistics."""
    model.train()
    if cfg.get("bn_eval", False):
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.eval()
        model.encoder.pre_encode.eval()
        for layer in model.encoder.layers[:-cfg.get("layers", 4)]: layer.eval()
say("trainable", round(sum(p.numel() for p in params) / 1e6, 1), "M parameters; config", json.dumps(cfg))
if cfg.get("resume"):
    state = torch.load(cfg["resume"]); model.load_state_dict(state, strict=False); say("resumed", cfg["resume"])

def load(path):
    a, sr = sf.read(path, dtype="float32")
    if a.ndim > 1: a = a.mean(1)
    assert sr == 16000
    return a
# training rows (re-read every `reload_every` steps, so clips prepared later join in)
cache = {}
def load_pools():
    pools = []
    for path, weight, max_rate, *more in cfg["train"]:
        max_missing = more[0] if more else None  # most words Parakeet heard that the human text leaves out
        rows = []
        if not os.path.exists(path): continue
        for l in open(path):
            x = json.loads(l)
            n = x.get("words", len(x["text"].split()))
            if n < 2 or x.get("errors", 0) > max_rate * n: continue
            if max_missing is not None and x.get("hyp"):
                R, H = norm(x["text"]), norm(x["hyp"])
                if R.strip() and H.strip() and jiwer.process_words(R, H).insertions > max_missing: continue
            if x["audio"] not in cache: cache[x["audio"]] = model.tokenizer.text_to_ids(x["text"])
            if cache[x["audio"]]: rows.append((x["audio"], x["duration"], cache[x["audio"]]))
        if rows:
            pools.append((rows, weight))
            say("pool", path, len(rows), "rows", round(sum(r[1] for r in rows) / 3600, 2), "hours, weight", weight)
    return pools
pools = load_pools()
def batches():
    while True:
        pool = rng.choices(pools, weights=[w for _, w in pools])[0][0]
        group = sorted(rng.sample(pool, min(48, len(pool))), key=lambda r: r[1])
        cut = []
        for r in group:
            if cut and (len(cut) + 1) * max(r[1], cut[-1][1]) > cfg.get("batch_seconds", 60): yield cut; cut = []
            cut.append(r)
        if cut: yield cut
def evaluate(step):
    model.eval(); results = {}
    with torch.no_grad():
        for name, path in cfg["eval"].items():
            rows = [json.loads(l) for l in open(path)]
            hyps = model.transcribe([r["audio"] for r in rows], batch_size=8, verbose=False)
            texts = [h.text if hasattr(h, "text") else h for h in (hyps[0] if isinstance(hyps, tuple) else hyps)]
            errs = words = 0; per = []
            for r, h in zip(rows, texts):
                R, H = norm(r["ref"]), norm(h)
                m = jiwer.process_words(R or "-", H or "-") if R.strip() else None
                e = (m.substitutions + m.deletions + m.insertions) if m else len(H.split()); n = len(R.split())
                errs += e; words += n; per.append({"audio": r["audio"], "ref": r["ref"], "hyp": h, "errors": e, "words": n})
            results[name] = per
            say(f"eval step {step} {name}: {100 * errs / max(1, words):.2f}% words wrong ({len(rows)} clips)")
    json.dump(results, open(out / f"eval-{step}.json", "w"))
    train_mode()
opt = torch.optim.AdamW(params, lr=cfg.get("lr", 1e-5), weight_decay=0.0)
steps, warm = cfg.get("steps", 1200), cfg.get("warmup", 60)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.1, 1 - s / steps))
start = cfg.get("start_step", 0)
if cfg.get("eval_first", True): evaluate(start)
train_mode(); seen = 0.0; t0 = time.time(); losses = []
for step, batch in zip(range(start + 1, steps + 1), batches()):
    if step % cfg.get("reload_every", 50) == 0: pools[:] = load_pools()
    audio = [load(p) for p, _, _ in batch]; L = max(len(a) for a in audio); U = max(len(i) for _, _, i in batch)
    x = torch.zeros(len(batch), L); y = torch.zeros(len(batch), U, dtype=torch.long)
    for k, (a, (_, _, ids)) in enumerate(zip(audio, batch)): x[k, :len(a)] = torch.from_numpy(a); y[k, :len(ids)] = torch.tensor(ids)
    xl = torch.tensor([len(a) for a in audio]); yl = torch.tensor([len(i) for _, _, i in batch])
    enc, enc_len = model.forward(input_signal=x, input_signal_length=xl)
    dec, target_len, _ = model.decoder(targets=y, target_length=yl)
    joint = model.joint(encoder_outputs=enc, decoder_outputs=dec)
    loss = model.loss(log_probs=joint, targets=y, input_lengths=enc_len, target_lengths=target_len)
    loss = loss / max(1.0, float(yl.float().mean()))  # per token
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
    seen += sum(len(a) for a in audio) / 16000; losses.append(loss.item())
    if step % 10 == 0:
        el = time.time() - t0
        say(f"step {step} loss {np.mean(losses[-10:]):.3f} lr {sched.get_last_lr()[0]:.2e} audio {seen / 3600:.2f} h "
            f"compute {el / max(seen, 1):.2f} s per s, memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
    if step % cfg.get("eval_every", 200) == 0 or step == steps:
        torch.save({n: p.detach().clone() for n, p in model.named_parameters() if n in set(names)}, out / f"step-{step}.pt")
        evaluate(step)
say("finished")
