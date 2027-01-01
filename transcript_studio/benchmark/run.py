"""Transcribe every test item with the current Transcript Studio engine. Resumes where it stopped.

CONFIG='{"SPEAKER_THRESHOLD": 0.7}' overrides engine settings for an experiment;
CODE=/path/to/checkout runs another version of the code.

python run.py SET_DIR SPLIT OUT_DIR [whisper] [threads]
"""
import json, os, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, os.environ.get("CODE", str(Path(__file__).resolve().parents[2])))
from transcript_studio import transcribe as T
from transcript_studio.transcribe import Engine
for key, value in json.loads(os.environ.get("CONFIG", "{}")).items():
    assert hasattr(T, key), key
    setattr(T, key, value)
print("code", T.__file__, "config", {k: getattr(T, k, None) for k in ("VAD_THRESHOLD", "PAD", "MERGE_GAP", "MAX_REGION", "SPEAKER_THRESHOLD", "VOICE_SCORE", "EVEN_LEVELS", "SOUND_SCORE", "SOUND_BRIDGE", "MINOR_SPEAKER", "MINOR_ALIKE", "SPEAKER_MODEL", "PARAKEET_LEAD")}, flush=True)
from transcript_studio.media import MediaError

root, split, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
whisper = sys.argv[4] if len(sys.argv) > 4 else "turbo"
threads = int(sys.argv[5]) if len(sys.argv) > 5 else 4
english = {"parakeet": False} if os.environ.get("TRANSCRIPT_PARAKEET") == "0" else {}  # TRANSCRIPT_PARAKEET=0: Whisper for English too
engine = Engine(Path(os.environ.get("TRANSCRIPT_MODELS", Path(T.__file__).parent / ".models")), whisper, threads=threads, **english)
out.mkdir(parents=True, exist_ok=True)
items = sorted((root / split).glob("*.json"))
for n, ref_path in enumerate(items, 1):
    target = out / ref_path.name
    if target.exists():
        continue
    ref = json.loads(ref_path.read_text())
    started = time.time()
    with tempfile.TemporaryDirectory() as folder:
        try:
            tr = engine.transcribe(root / split / ref["file"], Path(folder), name=ref["id"])
            segments = [{"start": s.start, "end": s.end, "speaker": s.speaker, "text": s.text, "kind": s.kind,
                         "language": s.language} for s in tr.segments]
            error = ""
        except MediaError as exc:
            segments, error = [], str(exc)
    result = {"id": ref["id"], "segments": segments, "error": error, "seconds": round(time.time() - started, 1)}
    target.write_text(json.dumps(result, indent=1))
    print(f"[{n}/{len(items)}] {ref['id']} {result['seconds']}s {error}", flush=True)
