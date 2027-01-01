"""Export (fine-tuned) Parakeet to the sherpa-onnx int8 files the app reads.  python -I export.py OUTDIR [STATE.pt]
NeMo's part runs in a child process that exits before the int8 step: with the model still loaded, that step needs more than 16 GB of memory."""
import os, shutil, subprocess, sys
from pathlib import Path
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

def quantize(out):
    tmp = out / "fp32"
    quantize_dynamic(str(tmp / "encoder.meta.onnx"), str(tmp / "encoder.int8.onnx"), weight_type=QuantType.QUInt8, use_external_data_format=True)
    q = onnx.load(str(tmp / "encoder.int8.onnx"))
    onnx.save(q, str(out / "encoder.int8.onnx"), save_as_external_data=True, all_tensors_to_one_file=True, location="encoder.int8.weights", size_threshold=0)
    del q
    quantize_dynamic(str(tmp / "decoder.onnx"), str(out / "decoder.int8.onnx"), weight_type=QuantType.QInt8)
    quantize_dynamic(str(tmp / "joiner.onnx"), str(out / "joiner.int8.onnx"), weight_type=QuantType.QInt8)
    base = Path(os.environ.get("TRANSCRIPT_MODELS", ".models")) / "parakeet-tdt-0.6b-v2"
    for f in ["tokens.txt", "bpe.vocab", "ort.config"]: shutil.copy(base / f, out / f)
    shutil.rmtree(tmp)
    print("exported to", out, sorted(os.listdir(out)))

if sys.argv[1] != "--fp32":
    subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--fp32", *sys.argv[1:]], check=True)
    quantize(Path(sys.argv[1])); sys.exit()
sys.argv.pop(1)
import torch
from nemo.collections.asr.models import ASRModel
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); tmp = out / "fp32"; tmp.mkdir(exist_ok=True)
model = ASRModel.restore_from(os.environ["PARAKEET_NEMO"], map_location="cpu")
if len(sys.argv) > 2:
    state = torch.load(sys.argv[2]); missing = model.load_state_dict(state, strict=False); print("loaded", len(state), "tensors")
model.eval()
model.encoder.export(str(tmp / "encoder.onnx")); model.decoder.export(str(tmp / "decoder.onnx")); model.joint.export(str(tmp / "joiner.onnx"))
meta = {"vocab_size": "1024", "normalize_type": "per_feature", "pred_rnn_layers": "2", "pred_hidden": "640", "subsampling_factor": "8",
        "model_type": "EncDecRNNTBPEModel", "version": "2", "model_author": "NeMo", "url": "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2",
        "comment": "Only the transducer branch is exported; fine-tuned", "feat_dim": "128"}
enc = onnx.load(str(tmp / "encoder.onnx"))
for k, v in meta.items():
    p = enc.metadata_props.add(); p.key, p.value = k, v
onnx.save(enc, str(tmp / "encoder.meta.onnx"), save_as_external_data=True, all_tensors_to_one_file=True, location="encoder.meta.weights")
del enc
for f in tmp.iterdir():  # the first encoder copy is no longer needed: frees about 2.4 GB of disk
    if not f.name.startswith(("encoder.meta", "decoder", "joiner")): f.unlink()
