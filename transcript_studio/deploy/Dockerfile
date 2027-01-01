# Public Transcript Studio: transcription and free translation (no agent), fine-tuned Parakeet for English and Whisper turbo,
# models baked into the image.
# Build context: a folder holding this file and the transcript_studio package (make_space.py makes one).

# The translation model is converted in a stage of its own, so PyTorch and transformers stay out of the image.
FROM ubuntu:24.04 AS translation
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /venv \
    && /venv/bin/pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu \
    && /venv/bin/pip install --no-cache-dir ctranslate2==4.9.5 sentencepiece==0.2.3 transformers==5.27.1
COPY transcript_studio/__init__.py transcript_studio/translate.py \
     transcript_studio/setup_translation.py /build/transcript_studio/
RUN cd /build && TRANSCRIPT_MODELS=/models /venv/bin/python -m transcript_studio.setup_translation

FROM ubuntu:24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Ubuntu's built-in "ubuntu" account has user id 1000, which hosting services such as
# Hugging Face Spaces expect the app to run as.
USER ubuntu
WORKDIR /home/ubuntu/app
ENV PATH=/home/ubuntu/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    TRANSCRIPT_MODELS=/home/ubuntu/models \
    TRANSCRIPT_WHISPER=turbo \
    TRANSCRIPT_THREADS=2 \
    TRANSCRIPT_PUBLIC=1 \
    TRANSCRIPT_PRELOAD=1 \
    TRANSCRIPT_ENGLISH_ONLY=1 \
    TRANSCRIPT_PROXIES=1

COPY --chown=ubuntu transcript_studio/requirements.txt transcript_studio/
RUN python3 -m venv /home/ubuntu/venv \
    && pip install --no-cache-dir -r transcript_studio/requirements.txt gunicorn==27.0.1

# About 2.1 GB of models, downloaded and hash-checked once, while the image is built.
COPY --chown=ubuntu transcript_studio/__init__.py transcript_studio/media.py \
     transcript_studio/transcript.py transcript_studio/transcribe.py \
     transcript_studio/setup_models.py transcript_studio/
RUN python -m transcript_studio.setup_models
COPY --from=translation --chown=ubuntu /models /home/ubuntu/models

COPY --chown=ubuntu transcript_studio transcript_studio

EXPOSE 7860
# One process, so every request sees the same in-memory jobs. Threads serve uploads and polling.
CMD ["gunicorn", "--workers", "1", "--threads", "8", "--timeout", "120", "--bind", "0.0.0.0:7860", \
     "transcript_studio.app:app"]
