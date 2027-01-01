---
title: Transcript Studio
emoji: 📝
colorFrom: indigo
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
---

# Transcript Studio

Upload a video or recording and get a transcript with speakers, word timing and sound
tags. Edit it, cut clips and download subtitles (SRT, WebVTT), text, Markdown or JSON.

Transcription runs on this server with open models (Parakeet for English, Whisper turbo, Silero VAD,
pyannote, 3D-Speaker CAM++, CED). Recordings are not sent to any AI service and are deleted 30 minutes after
the visitor stops using them. Recordings are limited to 20 minutes and 500 MB, and each
visitor can transcribe one at a time.

Source: https://github.com/VishwaPrerepa/Video-Transcript-Studio
