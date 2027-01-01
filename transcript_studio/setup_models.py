"""Download the speech models from the sherpa-onnx GitHub releases (Telugu's from Hugging Face) and verify their SHA-256 hashes.

python -m transcript_studio.setup_models            # Whisper large-v3 (best accuracy)
TRANSCRIPT_WHISPER=turbo python -m transcript_studio.setup_models  # nearly as accurate, much faster
TRANSCRIPT_WHISPER=base python -m transcript_studio.setup_models   # small and fast
TRANSCRIPT_PARAKEET=0 ...    # no Parakeet: Whisper reads English too (set it for the app as well)
TRANSCRIPT_PARAKEET_STOCK=1 ...  # NVIDIA's Parakeet as released, instead of the fine-tuned one (training/README.md)
TRANSCRIPT_REVIEW=1 ...      # also Cohere Transcribe, for review (set it for the app as well)
TRANSCRIPT_TELUGU=0 ...      # no IndicConformer: Whisper reads Telugu too (set it for the app as well)
"""

import hashlib
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryFile
from urllib.request import urlopen

import numpy as np

from .media import SAMPLE_RATE
from .transcribe import COHERE, PARAKEET, TELUGU, local_engine

ROOT = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
TOKENS = "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126"

FILES = {
    "silero_vad.onnx": (ROOT + "asr-models/silero_vad.onnx",
                        "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"),
    "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx": (
        ROOT + "speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
        "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5"),
}

# archive name -> (release folder, archive digest, {member: (installed name, digest)})
ARCHIVES = {
    "sherpa-onnx-pyannote-segmentation-3-0": (
        "speaker-segmentation-models", "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
        {"model.int8.onnx": ("segmentation.onnx", "d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d")},
    ),
    "sherpa-onnx-ced-small-audio-tagging-2024-04-19": (
        "audio-tagging-models", "a3c9ef3e7f8dcf2720b148bb3c32a882a896a4abb00450a6c091772c54d11ef5",
        {
            "model.int8.onnx": ("ced-small.int8.onnx", "ccb9f661014c047e5878a140eda1d816b5579a9ac32a196f062240872e32f489"),
            "class_labels_indices.csv": ("sound-labels.csv", "cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429"),
        },
    ),
}

# English speech (NVIDIA Parakeet TDT 0.6B v2, CC BY 4.0). The encoder's weights sit beside it under
# their own name, so the files keep their names in a folder of their own.
ENGLISH = ("sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8", "32138e576b4f074155bb3c51f3a7c242c741948b5fce2c6e670cfbf43ccd4775", {
    member: (f"{PARAKEET}/{member}", checksum) for member, checksum in {
        "encoder.int8.onnx": "742e2e690c0e3c4196a7563c78152828e6c11a8c91f8c9152844ea8541355837",
        "encoder.int8.weights": "b6678f0e972a038eb45f0f891c3a6be4a810131570e1d4b4702112a7b5aacfbb",
        "decoder.int8.onnx": "4d097bae3bac5c96018d5293ba39f1b657296102b142affda40378f38b020f41",
        "joiner.int8.onnx": "77a29f3e5ac7d37074e0af465391b80f314015d5b97f0f90c6c7767f1d56f428",
        "tokens.txt": "ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d",
    }.items()})

# The same model fine-tuned on English talks and meetings (training/README.md: run 5), published on Hugging Face
# at a fixed commit. Fewer words wrong on held-out TED talks (3.00% against 3.39%) and AMI meetings (9.94% against 10.37%).
TUNED_URL = ("https://huggingface.co/VishwaPrerepa/transcript-studio-parakeet/resolve/"
             "f4ea607e01b2f17b96afb4f57a1b604c8c67c2d3/")
TUNED = {
    "encoder.int8.onnx": "32e8091c11fd53c98ed20bd337581f418c2182a4cb7cbf63874cfa20b90eb559",
    "encoder.int8.weights": "db60844d81efe3ae76a81a8845a22d281bb50ed819e19547f698a31d6a177736",
    "decoder.int8.onnx": "744bc24219613dd7494ce6cbbe612404c7a97507cd67056d5377aa935c679a2a",
    "joiner.int8.onnx": "9441f3b428ccb1fce0d257fe4a1e72644046ea82fe2e9d5fb3e8a581425be305",
    "tokens.txt": "ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d",
}

# Cohere Transcribe (Apache 2.0), the English reader Deaf 8 uses; only installed when review is on.
REVIEW = ("sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01", "bd582588d50685a795dcd2807ab77e11361b8312d96c53884682def45ab4206d", {
    member: (f"{COHERE}/{member}", checksum) for member, checksum in {
        "encoder.int8.onnx": "cf704f8cfa90e3f0a76f9ffc05998bdf00ba9ae983192c14a85a3a5eb008b367",
        "encoder.int8.onnx.data": "bcf1b7148c8518ae52df1ad2d2fc2b4e89261ea23e6c874eef1d9f55bcbaa4a3",
        "decoder.int8.onnx": "8372ca6c8ff4db8b916ca3592f5c757a715e691b9edec751ba19b29fc854baf9",
        "tokens.txt": "013ede043ae2480e3a9205cc34550d9686100cc682bacc90f702facdfbb93035",
    }.items()})

# Telugu speech (AI4Bharat IndicConformer, MIT), as exported to ONNX by OpenVoiceOS, at a fixed commit.
TELUGU_URL = ("https://huggingface.co/OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-te-onnx/resolve/"
              "d952dec2a1d256a1569cdfc9a9615cba05a1a2e3/")
TELUGU_TOKENS = "dc0b7bbb9eca8d3c8aebf1eb86e3144c90d692b4008cf5a32d46437b942b23ac"
TELUGU_DOWNLOAD = "d615acecbfcffca3fa04ed8bc62284ba30cf48f90f537d4d0040b1b0e75f0b1c"  # model.int8.onnx as published
TELUGU_MODEL = "f46d68c251dc49e0796f6bf92737717e99d636dc97c5f70f882d7059ed051914"  # with TELUGU_METADATA added
# sherpa-onnx reads these from the model's metadata, which the export leaves out.
TELUGU_METADATA = {"vocab_size": "257", "subsampling_factor": "4", "normalize_type": "per_feature",
                   "model_type": "EncDecHybridRNNTCTCBPEModel"}

WHISPER = {
    "large-v3": ("sherpa-onnx-whisper-large-v3", "2d0e134b3b5fc4a0533baf24a0c9d473b629aa47f030af0a165a05f461df7a03", {
        "large-v3-encoder.int8.onnx": ("large-v3-encoder.int8.onnx", "d531cf17248acc43e8c09b472a0877055e770877857a5332fc1304b36534ec85"),
        "large-v3-decoder.int8.onnx": ("large-v3-decoder.int8.onnx", "ebc6bfd88e162a46cb3edee8a7e727e1dcbc65cabecb19e2573695e4d495e1af"),
        "large-v3-tokens.txt": ("whisper-tokens.txt", TOKENS),
    }),
    "turbo": ("sherpa-onnx-whisper-turbo", "b11acbbcd660b44a8e0df33724feb5aaa709cf65668f2823d59f656312544f22", {
        "turbo-encoder.int8.onnx": ("turbo-encoder.int8.onnx", "b02dcdf54f348741e93fe732b67d933c8dcb6735655f710640143081db38878b"),
        "turbo-decoder.int8.onnx": ("turbo-decoder.int8.onnx", "20accd02388482eb3a46bd615631adfdc85e1eb2c7db9ea3f02a40ffe6b81547"),
        "turbo-tokens.txt": ("whisper-tokens.txt", TOKENS),
    }),
    "base": ("sherpa-onnx-whisper-base", "911b2083efd7c0dca2ac3b358b75222660dc09fb716d64fbfc417ba6c99ff3de", {
        "base-encoder.int8.onnx": ("base-encoder.int8.onnx", "0b8fb1304b6109976038efff5ace81720e00386f3ff6b54ee8c75291ca0a1e11"),
        "base-decoder.int8.onnx": ("base-decoder.int8.onnx", "9759d217388a01b3a4c7c15533201067b48ae819c4daafc8624e64b9409dc02d"),
        "base-tokens.txt": ("whisper-tokens.txt", TOKENS),
    }),
}


def digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download(url: str, output) -> str:
    checksum = hashlib.sha256()
    with urlopen(url, timeout=120) as response:
        while block := response.read(1 << 20):
            checksum.update(block)
            output.write(block)
    return checksum.hexdigest()


def install_file(folder: Path, name: str, url: str, expected: str) -> None:
    path = folder / name
    if digest(path) == expected:
        return
    print(f"Downloading {name}...", flush=True)
    temporary = path.with_suffix(path.suffix + ".download")
    with temporary.open("wb") as output:
        actual = download(url, output)
    if actual != expected:
        temporary.unlink()
        raise RuntimeError(f"Verification failed for {name}.")
    temporary.replace(path)


def with_metadata(model: bytes, metadata: dict[str, str]) -> bytes:
    """The ONNX model with metadata entries added. Each is a ModelProto field 14 (metadata_props) appended to
    the serialized model: protobuf merges a repeated field that appears again later in the message."""
    def varint(number: int) -> bytes:
        out = bytearray()
        while True:
            low, number = number & 0x7F, number >> 7
            out.append(low | (0x80 if number else 0))
            if not number:
                return bytes(out)

    def field(number: int, payload: bytes) -> bytes:
        return varint(number << 3 | 2) + varint(len(payload)) + payload

    return model + b"".join(field(14, field(1, key.encode()) + field(2, value.encode())) for key, value in metadata.items())


def install_telugu(folder: Path) -> None:
    (folder / TELUGU).mkdir(parents=True, exist_ok=True)
    install_file(folder, f"{TELUGU}/tokens.txt", TELUGU_URL + "vocab.txt", TELUGU_TOKENS)
    path = folder / TELUGU / "model.int8.onnx"
    if digest(path) == TELUGU_MODEL:
        return
    print(f"Downloading {TELUGU}...", flush=True)
    with TemporaryFile() as published:
        if download(TELUGU_URL + "model.int8.onnx", published) != TELUGU_DOWNLOAD:
            raise RuntimeError(f"Verification failed for {TELUGU}.")
        published.seek(0)
        model = with_metadata(published.read(), TELUGU_METADATA)
    if hashlib.sha256(model).hexdigest() != TELUGU_MODEL:
        raise RuntimeError(f"Verification failed for {TELUGU} with its metadata.")
    temporary = path.with_suffix(".download")
    temporary.write_bytes(model)
    temporary.replace(path)


def install_archive(folder: Path, name: str, release: str, expected: str, members: dict) -> None:
    if all(digest(folder / target) == checksum for target, checksum in members.values()):
        return
    print(f"Downloading {name}...", flush=True)
    with TemporaryFile() as archive_file:
        if download(f"{ROOT}{release}/{name}.tar.bz2", archive_file) != expected:
            raise RuntimeError(f"Archive verification failed for {name}.")
        archive_file.seek(0)
        remaining = {f"{name}/{member}": entry for member, entry in members.items()}
        with tarfile.open(fileobj=archive_file, mode="r|bz2") as archive:
            for member in archive:
                if member.name not in remaining:
                    continue
                target, checksum = remaining.pop(member.name)
                temporary = folder / (target + ".download")
                temporary.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, temporary.open("wb") as output:
                    while block := source.read(1 << 20):
                        output.write(block)
                if digest(temporary) != checksum:
                    temporary.unlink()
                    raise RuntimeError(f"Verification failed for {target}.")
                temporary.replace(folder / target)
                if not remaining:
                    break
    if remaining:
        raise RuntimeError(f"{name} did not contain the expected files.")


def main() -> None:
    engine = local_engine()
    engine.models.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        install_file(engine.models, name, url, expected)
    for name, (release, expected, members) in ARCHIVES.items():
        install_archive(engine.models, name, release, expected, members)
    name, expected, members = WHISPER[engine.whisper_name]
    install_archive(engine.models, name, "asr-models", expected, members)
    if engine.parakeet:
        if os.environ.get("TRANSCRIPT_PARAKEET_STOCK") == "1":
            name, expected, members = ENGLISH
            install_archive(engine.models, name, "asr-models", expected, members)
        else:
            (engine.models / PARAKEET).mkdir(exist_ok=True)
            for member, expected in TUNED.items():
                install_file(engine.models / PARAKEET, member, TUNED_URL + member, expected)
        if engine.whisper_name != "base":  # Whisper base also tells which language is spoken
            name, expected, members = WHISPER["base"]
            install_archive(engine.models, name, "asr-models", expected, members)
    if engine.review:
        name, expected, members = REVIEW
        install_archive(engine.models, name, "asr-models", expected, members)
    if engine.telugu:
        install_telugu(engine.models)
        if engine.whisper_name != "base" and not engine.parakeet:  # Whisper base tells which language is spoken
            name, expected, members = WHISPER["base"]
            install_archive(engine.models, name, "asr-models", expected, members)
    print("Checking models...", flush=True)
    engine.recognizer
    if engine.parakeet:
        engine.english_reader
        engine.identifier
    if engine.review:
        engine.checker
    if engine.telugu:
        engine.telugu_reader
        engine.identifier
    engine.diarizer.turns(np.zeros(SAMPLE_RATE, dtype=np.float32))  # loads the speaker models in their helper process
    engine.tagger
    print(f"Models are ready in {engine.models} (Whisper {engine.whisper_name}).")


if __name__ == "__main__":
    main()
