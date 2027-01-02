# Video Transcript Studio

Upload a video or recording and get an editable transcript with speakers, word timing and sound tags, then translate it and download subtitles. Everything runs on the website's own server with open models: recordings are not sent to any AI service.

**Live site: [video-transcript-studio.vercel.app](https://video-transcript-studio.vercel.app)**. If the site is ever down, everything it does is described and measured here.

## What it does

* **Transcribes** English with NVIDIA's Parakeet, fine-tuned here on talks and meetings. The live site is English-only: it refuses other languages rather than risk a wrong transcript, because English is the only language tested to this standard. (The code also has Telugu with AI4Bharat's IndicConformer and about 99 languages with Whisper, off by default on the site.)
* **Separates speakers**, times every word and tags sounds such as laughter, applause and music.
* **Edits**: fix a line, rename, merge or reassign a speaker, undo, search, and cut clips.
* **Translates** the English transcript into 100 languages for free on the server (Meta's M2M100), shown under each line.
* **Exports** subtitles (SRT, WebVTT), text, Markdown or JSON, in the original language or a translation.

## Results

Measured on recordings the system was never tuned on (95% ranges and details in the linked READMEs):

| Test | Before | Now |
| --- | --- | --- |
| Whole app, 11 held-out TED talks: words wrong | 3.39% | **3.00%** |
| English speech model, 400 held-out meeting clips: words wrong | 10.37% | **9.94%** |
| Whole app, 92 held-out recordings with background noise: words wrong | 6.2% (first version) | **2.4%** |
| Same recordings: speaker time assigned wrongly | 32.2% | **9.4%** |
| 48 held-out VoxConverse recordings (debates, talk shows): speech given to the wrong person | 5.75% | **2.71%** |

The fine-tuned model is published at [VishwaPrerepa/transcript-studio-parakeet](https://huggingface.co/VishwaPrerepa/transcript-studio-parakeet).

## Where to read more

* [`transcript_studio/README.md`](transcript_studio/README.md): features, setup, accuracy measurements and limits.
* [`transcript_studio/training/`](transcript_studio/training/README.md): how the English model was fine-tuned on an ordinary 4-core computer with no GPU, including the runs that did not help.
* [`transcript_studio/benchmark/`](transcript_studio/benchmark/README.md): the test sets and how they are scored.

## Run it

```sh
pip install -r transcript_studio/requirements.txt
TRANSCRIPT_WHISPER=turbo python -m transcript_studio.setup_models
TRANSCRIPT_WHISPER=turbo python -m transcript_studio.app
```

Then open http://127.0.0.1:5070/. FFmpeg is needed. `transcript_studio/deploy/` builds the public website as a Docker image.
