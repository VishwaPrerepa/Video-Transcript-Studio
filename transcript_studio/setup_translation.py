"""Install the free translation model: Meta's M2M100 1.2B (MIT licence) at a fixed commit, hash-checked, converted to CTranslate2 int8.

python -m transcript_studio.setup_translation

Only this step needs PyTorch and transformers, for the conversion (about 5.5 GB of downloads, 1.2 GB installed):
pip install ctranslate2==4.9.5 sentencepiece==0.2.3 transformers==5.27.1 torch==2.16.0 --extra-index-url https://download.pytorch.org/whl/cpu
The app itself only needs ctranslate2 and sentencepiece. The Docker image does this in a build stage of its own.
"""

import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .translate import MODEL, Translator

REPOSITORY = "https://huggingface.co/facebook/m2m100_1.2B/resolve/7b36184180524c1a1bbfa37f120a608046250b98/"
SOURCES = {
    "config.json": "13b5191c92371b2d587baac6c9a04de018a5264d7179020d379a276769051f95",
    "generation_config.json": "aed76366507333ddbb8bd49960f23c82fe6446b3319a46a54befdb45324ccf61",
    "pytorch_model.bin": "a58ef8f42362ef12adeddc600b3425f1e2bbd019cfa6aae6b0051e2e3e055cd4",
    "sentencepiece.bpe.model": "d8f7c76ed2a5e0822be39f0a4f95a55eb19c78f4593ce609e2edbc2aea4d380a",
    "special_tokens_map.json": "c1a4f86c3874d279ae1b2a05162858db5dd6c61665d84223ed886cbcff08fda6",
    "tokenizer_config.json": "1566a6cfa4f541a55594c9d5e090f530812d5de7c94882ea3af156962d9933ae",
    "vocab.json": "b6e77e474aeea8f441363aca7614317c06381f3eacfe10fb9856d5081d1074cc",
}


def fetch(folder: Path, name: str, expected: str) -> None:
    print(f"Downloading {name}...", flush=True)
    checksum = hashlib.sha256()
    with urlopen(REPOSITORY + name, timeout=120) as response, (folder / name).open("wb") as output:
        while block := response.read(1 << 20):
            checksum.update(block)
            output.write(block)
    if checksum.hexdigest() != expected:
        raise RuntimeError(f"Verification failed for {name}.")


def main() -> None:
    models = Path(os.environ.get("TRANSCRIPT_MODELS", Path(__file__).parent / ".models"))
    target = models / MODEL
    if not (target / "model.bin").is_file():
        from ctranslate2.converters import TransformersConverter
        models.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=models) as work:
            source = Path(work) / "source"
            source.mkdir()
            for name, expected in SOURCES.items():
                fetch(source, name, expected)
            print("Converting to int8...", flush=True)
            built = Path(work) / "built"
            TransformersConverter(str(source), copy_files=["sentencepiece.bpe.model"], low_cpu_mem_usage=True).convert(str(built), quantization="int8")
            shutil.rmtree(target, ignore_errors=True)
            built.replace(target)
    print("Checking the translation model...", flush=True)
    text = Translator(models, threads=2).translate([("Thank you very much.", "en")], "es")[0]
    if "gracias" not in text.lower():
        raise RuntimeError(f"The translation model gave an unexpected result: {text!r}")
    print(f"Translation model is ready in {target}.")


if __name__ == "__main__":
    main()
