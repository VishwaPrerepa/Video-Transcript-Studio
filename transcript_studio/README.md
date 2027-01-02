# Video Transcript Studio

Upload a video or recording and get a transcript with speaker labels, word timing and sound tags, all produced on your own server. A Claude agent then works on that transcript with you. It can answer questions about what was said and fix misheard names. It can also name speakers, write a summary and chapters, translate the subtitles and cut clips. Without the agent, a free translation model on the server translates transcripts between 100 languages.

## What it does

| | |
| --- | --- |
| **Transcription** | English: NVIDIA Parakeet TDT 0.6B v2, fine-tuned here on talks and meetings. Telugu: AI4Bharat IndicConformer. Other languages: Whisper large-v3, turbo (nearly as accurate, faster) or base (fastest), ~99 languages. Automatic language detection or a fixed language |
| **Speakers** | Automatic speaker separation (pyannote segmentation + 3D-Speaker CAM++ voice fingerprints, regrouped every quarter second so quick replies get the right speaker), renameable, reassignable per segment |
| **Word timing** | Every word is timed. English and Telugu words get their speech model's own times; other languages' times are estimated from the voiced audio (see Limits) |
| **Sound events** | Laughter, applause, music, cheering, dog barking, phone ringing, sirens and more, tagged between speech |
| **Editor** | Click any word to jump to it, the current word is highlighted during playback, double-click a line to edit, undo every change |
| **Agent** | Chat with Claude about the recording. Every change it makes shows up in the chat log and can be undone; changes the server's check is unsure about wait for your **Allow** |
| **Exports** | SRT and WebVTT (two lines of at most 42 characters, at most 7 seconds per cue), plain text, Markdown with summary and chapters, JSON with word timings, for the original or any translation track |
| **Translation** | Free, on the server: Meta's M2M100 1.2B translates between 100 languages (not Telugu). The translation shows under each line and exports as its own subtitle track. The agent can translate too, into any language |
| **Clips** | Frame-accurate MP4 (or M4A for audio) clips cut with FFmpeg, by hand or by the agent |

Audio and video never leave the server. The speech models run on the CPU through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).

## Set up

Install Python 3.12 or later and FFmpeg. From the folder that contains `transcript_studio`:

```sh
python -m venv .venv && . .venv/bin/activate
python -m pip install -r transcript_studio/requirements.txt
python -m transcript_studio.setup_models
```

`setup_models` downloads the models from the sherpa-onnx GitHub releases (the Telugu model from Hugging Face) and checks every file's SHA-256 hash. The Whisper large-v3 archive is several gigabytes. For a faster setup, set `TRANSCRIPT_WHISPER=turbo` (about 1 GB, nearly as accurate) or `TRANSCRIPT_WHISPER=base` (about 220 MB, less accurate) for both `setup_models` and the app. `TRANSCRIPT_MODELS` moves the model folder (default `transcript_studio/.models`), and `TRANSCRIPT_THREADS` sets how many CPU threads the speech models use (default 4). English is read by Parakeet (about 660 MB, plus Whisper base's 160 MB to tell which language is spoken), in the version fine-tuned here ([training](training/README.md)), published at [VishwaPrerepa/transcript-studio-parakeet](https://huggingface.co/VishwaPrerepa/transcript-studio-parakeet) and downloaded at a fixed commit; `TRANSCRIPT_PARAKEET_STOCK=1` installs NVIDIA's release instead; `TRANSCRIPT_PARAKEET=0`, for both `setup_models` and the app, leaves it out and reads English with Whisper too. Telugu is read by AI4Bharat's IndicConformer (MIT licence; about 140 MB, the int8 ONNX export published by OpenVoiceOS, at a fixed commit). sherpa-onnx needs four facts about the model that the export leaves out of its metadata (vocabulary size, frame step, feature normalisation, model type), so `setup_models` appends them to the downloaded file and checks the result's hash too. `TRANSCRIPT_TELUGU=0`, for both, leaves it out and sends Telugu to Whisper.

`TRANSCRIPT_REVIEW=1`, for both `setup_models` and the app, adds a review of English speech. Whisper and Cohere Transcribe (the English model Deaf 8 uses; about 1.7 GB more) also read every stretch Parakeet reads, and two rules use their readings:

1. **Missing words.** A word the other two have and Parakeet lacks is added only where Parakeet's own word times leave at least 0.25 s of silence per added word, so nothing is added where nobody spoke or where Parakeet heard nothing.
2. **Two readings of three.** Where Cohere has other words than Parakeet in the same place and Whisper has Cohere's words too, Cohere's words are used, timed across the words they replace. Otherwise Parakeet's words stand, names included.

It is off by default because it reads each stretch three times (about 7 times as long for English). Rule 1 was chosen on 8 practice meetings (word error 18.2% to 17.3%) and checked, unchanged, on meetings it had never seen: 7 more practice meetings, 23.9% to 22.9% (95% range of the gain: 0.3 to 1.5 points), and the first 15 held-out meetings in order, 22.5% to 21.5% (0.6 to 1.3). Rule 2 was chosen on the same practice meetings and the 38 practice recordings of clear speech, then checked once on the held-out sets:

| Word error | Parakeet | Rule 1 | Rules 1 and 2 | Gain of rule 2 (95% range) |
| --- | --- | --- | --- | --- |
| 8 practice meetings | 18.2% | 17.3% | 16.9% | 0.4 (0.2 to 0.6) |
| 38 practice recordings, clear speech | 2.5% | 2.6% | 2.4% | 0.2 (−0.1 to 0.4) |
| 15 held-out meetings | 22.5% | 21.5% | **21.2%** | 0.3 (0.1 to 0.5) |
| 92 held-out recordings, clear speech | 2.6% | 2.4% | **2.2%** | 0.2 (0.0 to 0.3) |
| 7 more practice meetings | 23.9% | 22.9% | 22.7% | 0.2 (−0.1 to 0.5) |

Cohere alone is better than Parakeet on clear speech (2.0% on the 92 held-out recordings; on 438 LibriSpeech sentences from 73 new speakers, 1.7% against 2.2%) but worse on meetings (23.4% against 22.5%), more than twice as slow and without word times, so it only takes part through these rules.

### Set up free translation

The Translate card appears once the translation model is installed. Converting it needs PyTorch and transformers once; the app itself only needs `ctranslate2` and `sentencepiece`, which are in `requirements.txt`:

```sh
python -m pip install transformers==5.27.1 torch==2.16.0 --extra-index-url https://download.pytorch.org/whl/cpu
python -m transcript_studio.setup_translation
```

It downloads Meta's M2M100 1.2B (MIT licence) from Hugging Face at a fixed commit, checks every file's hash, converts it to CTranslate2's int8 format (1.2 GB, about 7 GB of memory while converting) and checks that it translates. The transformers and PyTorch packages can be removed afterwards.

### Set up the agent

The agent runs on [Claude Managed Agents](https://platform.claude.com/docs/en/managed-agents/overview) (beta): Anthropic hosts the agent loop, and its tools are answered by this server against the in-memory transcript. The agent and its environment are defined in `agents/transcript-agent/` and synced with the [`ant` CLI](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart) (2.18.0 or later):

```sh
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
cd transcript_studio
ant apply agents/transcript-agent/agent.md agents/transcript-agent/environment.yaml
```

`ant apply` shows a plan and asks before it creates anything. It writes the IDs to `transcript_studio/claude-lock.json`, which the app reads on each request; commit it so later runs update the same agent instead of creating another. To change the prompt or tools, edit `agent.md` and run `ant apply` again. You can also set `TRANSCRIPT_AGENT_ID` and `TRANSCRIPT_ENVIRONMENT_ID` instead of using the lock file. The app finds Anthropic credentials the same way the `anthropic` SDK does: `ANTHROPIC_API_KEY`, or an `ant auth login` profile.

Without this step the app still transcribes, edits and exports; the chat panel explains that the agent is not set up.

### Run

```sh
python -m transcript_studio.app
```

Open `http://127.0.0.1:5070/`. `TRANSCRIPT_HOST` and `TRANSCRIPT_PORT` change the address. The app keeps jobs in memory in one process and is meant for one user or a small team on a trusted network; it has no login.

## How the agent works

Each uploaded recording gets its own agent session, created on your first chat message. The agent cannot hear the recording: it reads the transcript through ten tools that this server answers.

* **Read** (always allowed): `get_overview`, `read_transcript`, `search_transcript`
* **Change** (evaluated by the server's `auto` permission check): `edit_segments`, `rename_speaker`, `assign_speaker`, `set_chapters`, `set_summary`, `add_translation`, `create_clip`

Under `auto`, Anthropic's server allows a call, blocks it, or pauses it for you. A paused call shows a preview of the change in the chat with **Allow** and **Decline**. Every allowed change is recorded, and **Undo** in the header steps back through them. To have every change wait for you, set `permission_policy: {type: always_ask}` on those tools in `agent.md` and run `ant apply` again.

Sessions are created with **async tools** on, so the agent can keep working while one call waits for your approval. This can add session runtime cost. To turn it off, remove `async_tools` from `Conversation._ensure_session` in `agent.py`. The model is Claude Opus 5.6 at medium effort, set in `agent.md`. It needs your organization's 30-day data retention; with zero data retention, use `claude-opus-5-5`.

**Privacy and cost.** The agent reads transcript text, speaker names and timestamps through its tools, so that text is sent to Anthropic; audio and video are not. Managed Agents bills session runtime on top of tokens, and session history is kept by Anthropic until you delete it (Console → Managed Agents → Sessions). Each chat turn stops after 30 minutes, and unanswered approvals are declined after 15.

## HTTP interface

| Method and path | Purpose |
| --- | --- |
| `POST /api/jobs` | Multipart `media`, optional `language` (`en`, `es`…; empty detects) and `speakers` (`1`/`0`). Returns `{id}` |
| `GET /api/jobs/<id>[?since=<revision>]` | `state` (`queued`, `running`, `done`, `failed`), `progress`, `stage`, `error`, and the `transcript` when it changed since `revision` |
| `GET /api/jobs/<id>/media` | The original upload, with range requests for playback |
| `POST /api/jobs/<id>/segments/<n>` | JSON `{text}` and/or `{speaker}` |
| `POST /api/jobs/<id>/speakers/<S1>` | JSON `{name}`; another speaker's name merges the two |
| `POST /api/jobs/<id>/undo` | Undo the latest change |
| `GET /api/jobs/<id>/export/<srt\|vtt\|txt\|md\|json>` | Query `track` (`original` or a language code), `speakers`, `events` (`1`/`0`) |
| `POST /api/jobs/<id>/clips` · `GET …/clips/<clip>` | JSON `{start, end, title}`; download a clip |
| `GET`/`POST /api/jobs/<id>/chat` | Read the chat log, or send JSON `{message}` |
| `POST /api/jobs/<id>/chat/approvals/<call>` · `POST …/chat/stop` | JSON `{allow}`; interrupt the agent |
| `GET /api/translation/languages` | `available`, and the `languages` the server can translate into (`code`, `name`) |
| `POST /api/jobs/<id>/translations` | JSON `{language}`; translates every line on the server. Its `state` and `progress` are in the job's `translation` |
| `DELETE /api/jobs/<id>` | Discard the job and its files |

Jobs and their files are removed after two hours without activity.

## Publish it as a public website

Public mode is for a site anyone can open. Set `TRANSCRIPT_PUBLIC=1` and the app:

* turns the agent off, even if it is set up, because every visitor's chat would be billed to the site owner. The chat panel is hidden and the chat endpoints return 404;
* lets each visitor (by IP address) run one recording at a time, then wait 60 seconds after a transcript is ready before uploading the next (the page counts it down), keeps at most 5 recordings waiting or running, and shows visitors their place in the queue;
* limits uploads to 500 MB and 20 minutes, and deletes recordings 30 minutes after their last use;
* tells visitors on the upload page that their file stays on the server and is not sent to any AI service;
* keeps free translation on, since it runs on the server, with at most 3 languages per transcript (`TRANSCRIPT_MAX_TRANSLATIONS`).

`TRANSCRIPT_ENGLISH_ONLY=1` (set in the Docker image) transcribes English speech only. English is the only language measured to this app's standard on talks, meetings and noisy recordings, and a wrong transcript in another language is worse than none, so the upload page has no language menu and a recording that is not mostly English is refused with "No English speech was heard in this recording". See [The English-only check](#the-english-only-check) for how often it is right.

Each limit has a setting: `TRANSCRIPT_COOLDOWN_SECONDS`, `TRANSCRIPT_MAX_UPLOAD_MB`, `TRANSCRIPT_MAX_MINUTES`, `TRANSCRIPT_EXPIRY_MINUTES`, `TRANSCRIPT_MAX_WAITING` and `TRANSCRIPT_MAX_JOBS`. Behind a hosting proxy, set `TRANSCRIPT_PROXIES` to the number of proxies in front of the app (the image sets 1); if every visitor is told they already have a recording in progress, the number is too low.

`deploy/Dockerfile` builds a public, English-only image: Ubuntu 24.04, FFmpeg, Parakeet for English (Whisper turbo and IndicConformer are still installed, for `TRANSCRIPT_ENGLISH_ONLY=0`), and the translation model (converted in a build stage of its own, so PyTorch stays out of the image), with the models downloaded and hash-checked at build time, two speech-model threads, gunicorn with one process on port 7860, running as user id 1000. To make the folder a hosting service needs:

```sh
python transcript_studio/deploy/make_space.py
```

It writes `transcript_studio/dist/space/` (and a zip of it) with the Dockerfile, a `README.md` whose header configures a Hugging Face Docker Space (`sdk: docker`, `app_port: 7860`), and the app without its tests and agent files. Create a Docker Space, upload the folder's contents, and the Space builds and starts the site. Any host that builds a Dockerfile works the same way.

### Your own server

`deploy/server.sh` sets the site up on a fresh Ubuntu 24.04 server with at least 4 GB of memory (AWS EC2, Oracle Cloud or any other host). Open TCP ports 80 and 443 in the host's firewall, then run on the server:

```sh
curl -fsSL https://raw.githubusercontent.com/VishwaPrerepa/Video-Transcript-Studio/main/transcript_studio/deploy/server.sh | sudo bash
```

It adds swap (8 GB, or 2 GB on a machine with 8 GB of memory: the translation model's one-time conversion peaks at about 7 GB), installs Docker, builds the image, and serves the site with a free HTTPS certificate from [Caddy](https://caddyserver.com/) at an address made from the server's IP, such as `https://203-0-113-7.sslip.io`. Both restart with the server. Running it again updates the site (it needs about 10 GB of free disk, and stops without touching the running site if there is less); passing a front-door address (`... | sudo bash -s -- https://name.vercel.app`) lets that address use the site. The image sets `TRANSCRIPT_PRELOAD=1`, which loads the English, speaker, sound and translation models at start (about 2.4 GB), so the first visitor does not wait for them.

### Search engines

A public site (`TRANSCRIPT_PUBLIC=1`) tells search engines and AI assistants what it is: the page has a title, a description, link-preview tags, a short visible "what it does, how accurate it is, questions" section and matching schema.org data (`WebApplication` and `FAQPage`), and the server answers `/robots.txt` (everything but the API open to crawlers), `/sitemap.xml` and `/llms.txt` (a plain summary for AI assistants). The page names one address as the real one (`<link rel="canonical">`): `TRANSCRIPT_SITE_URL`, else the first front-door address in `TRANSCRIPT_ALLOW_ORIGINS`, so the server's own address does not compete with it. A private server asks search engines to stay away (`noindex`, and `robots.txt` closes everything).

To prove the site is yours in Google Search Console, choose the "HTML tag" method and put its code in `TRANSCRIPT_GOOGLE_VERIFICATION`. On a server set up with `deploy/server.sh`, add the line `TRANSCRIPT_GOOGLE_VERIFICATION=<code>` to `/etc/video-transcript-studio.env` and run the script again; settings in that file are kept through later updates.

### A Vercel address

Vercel can't run the server itself: its functions are capped well below the 2 to 3 GB of memory and the minutes of work a recording needs. It can be the site's front door, though, with the server running on a Space:

```sh
python transcript_studio/deploy/make_vercel.py https://<your-space>.hf.space
```

writes `transcript_studio/dist/vercel/vercel.json`, which forwards every request to the server. Deploy that folder as a Vercel project, then give the server two settings (Space settings, Variables) and restart it:

* `TRANSCRIPT_API_ORIGIN`: the server's own address (`https://<your-space>.hf.space`). The page then sends uploads and API calls straight to the server, so they don't pass through Vercel's forwarding, which must answer within two minutes.
* `TRANSCRIPT_ALLOW_ORIGINS`: the Vercel address (`https://<your-project>.vercel.app`; several are separated by spaces). Only pages from these addresses may call the API from another site. Jobs are reached by their random id, not by cookies, so no sign-in or cookie is shared.

The page and its files come through Vercel; everything else goes to the server. The server stays reachable at its own address too.

What was checked: the image was built and run with 2 CPUs and 16 GB of memory. It transcribed the 44-second test video (English, read by Parakeet) in 14 seconds and used about 1.4 GB of memory; after a French clip had loaded Whisper as well, it used about 3.1 GB. The image is about 4.2 GB. Check your host's current free-tier hardware and limits yourself: the site's speed depends on its CPUs. With Whisper turbo for English, a 20-minute recording took roughly 12 to 15 minutes on two CPU threads; with Parakeet the test video took about 60% as long as with Whisper turbo.

## Accuracy

Measured on the 92 held-out recordings of the [benchmark](benchmark/README.md): 81 minutes of real read English speech from speakers the settings were never tuned on, mixed with background noise and sounds. "Before" is the first published version (Whisper turbo); "Now" reads English with the fine-tuned Parakeet and regroups speakers by voice.

| | Before | Now |
| --- | --- | --- |
| Word error rate | 6.2% | **2.4%** |
| Words misheard | | **176** (Whisper turbo: 243) |
| Words dropped | 296 | **45** (Whisper turbo: 55) |
| Speaker time wrong (DER) | 32.2% | **9.4%** |
| Right number of speakers | 22 of 86 | **75 of 86** |
| Sounds tagged | 22 of 55 | **37 of 55** |
| Sound tags where no such sound plays | 0 | 0 |
| Words written over a sound | 1 | 5 (in 2 lines) |

Speaker time wrong counts every moment a line is shown without its speech, and this benchmark's reference lines end where a voice falls under 5% of its loudest level, a little before a soft last syllable fades. An earlier version ended lines earlier and scored 10.9% here; the version before regrouping scored 13.4%, almost all of the difference being lines that end about 0.2 s after those reference ends. Against human-labelled times in 15 held-out AMI meetings (1,077 lines), the same lines end 0.01 s early and start 0.02 s early, so that difference is in the reference, and the line times were left alone.

What changed, each step checked on the separate practice set first:

* **Fewer dropped words.** Speech detection is more sensitive, every region gets 0.25 s of audio on each side, and regions with short pauses between them are decoded together (up to 20 s), so Whisper has the whole sentence to work with. This fixed most deletions, such as first words cut off and short phrases lost between regions.
* **Quiet speakers.** Speech is found and read on a copy with evened-out loudness, so a speaker 12 to 18 dB quieter than the other is heard. Word error on those recordings went from 13.2% to 2.6%.
* **Speakers.** The voice clustering threshold went from 0.5 to 0.8, chosen by sweeping 0.5 to 1.0 on the practice set; 0.5 split one voice into several. Then any "speaker" with under 4% of the speech is merged into the main speaker whose voice it is most alike, which removes most of the extra speakers that one person's laugh, cough or turn away from the microphone used to create. That setting was chosen because it improved both practice sets, recordings and meetings. Last, the voice fingerprints come from 3D-Speaker's CAM++ instead of NeMo TitaNet-small (threshold 0.9, minor speakers under 6%): of five fingerprint models compared on the practice meetings it made the fewest speaker errors, and on the held-out recordings it cut speaker time wrong from 12.5% to 10.9% (95% range of the gain: 0.2 to 3.1 points) without changing a word. Separating speakers takes about 13% longer with it (67 against 59 seconds for a 10-minute meeting).
* **Sounds.** Related tagger classes add up (laughter, snicker, chuckle), short gaps inside one sound no longer split it, alarm clocks and more dog sounds are recognised, and text that is only laughter becomes a (laughter) tag.
* **Invented text.** Every region, not only short ones, must sound like a voice to keep its text. On the practice set this removed every invented line over silence and noise.
* **Parakeet for English.** NVIDIA's Parakeet TDT 0.6B v2 reads English instead of Whisper turbo. It writes more of what was said (repeats, false starts, fillers), mishears fewer words and is faster: the 44-second test video took 13 seconds instead of 23 on two threads, with 1.5 GB of memory instead of 2.1 GB, because Whisper is not loaded for English. It only knows English, so the app first asks Whisper base which language the five longest stretches of speech are in; Parakeet is used when at least three are English, and Whisper for everything else (it named the right language for all 160 Spanish, French, German and Mandarin test clips and 38 of 40 Hindi ones, and heard none of them as English). A language you choose skips this check. The text is built from Parakeet's word pieces rather than its text output, which glues a word starting with an apostrophe to the one before ("hard'cause"). Parakeet sometimes returned no text for a stretch that starts mid-speech, so each stretch gets 0.25 s of silence before and after it, chosen on the practice sets. Word error on these held-out recordings: 3.2% to 2.6% (95% range of the gain: 0.1 to 1.1 points); on held-out meetings, 25.0% to 23.6% (0.8 to 2.2).
* **Spelled-out letters.** Parakeet sometimes writes an abbreviation letter by letter ("open the P D F"). Runs of two or more single capital letters are joined ("PDF", "DVDs", "IT"), timed from the first letter to the last; "I I" and an "I" before a lower-case word ("the PDF I made") stay. The fine-tuned Parakeet already wrote "TV" and "LCD" whole in the practice meetings, so no score changed.

Still wrong, on the held-out set:

* About half of the remaining word substitutions are spellings of names and old words that differ from the book text ("Rudolfo" for "Rodolfo", "inquire" for "enquire"), or singular and plural. Real mishearings remain, mostly on rare names and on noisy and accented speech (5.7% word error on the accented recordings).
* Short sounds are often missed: sneezes (7 missed), knocks, coughs and some alarms. The sound tagger hears a sneeze or a knock as music or speech.
* The speaker count was off on 14 of 86 recordings, always by one: 5 times with too many speakers and 9 times with too few. Three-speaker recordings got worse with the new fingerprints (right on 5 of 8, against 7): two similar voices are now sometimes merged.
* Text was written over a sound twice: "Um" over a crying baby (which then went untagged) and "What is this for?" over a sneeze.
* Parakeet drops slightly more words than Whisper did (67 against 55). Most of the difference is one recording where it stopped a 9-second line where a second voice comes in, losing 20 words; Whisper kept that line.
* The benchmark is English read speech in composed scenes. Real conversations have more crosstalk and hesitation: see the meeting results below. The Claude agent was not tested.
* Speed: on the practice set the new version took about 30% longer (25 minutes against 19 for 33 minutes of audio on two threads, with other work sharing the CPU). On the held-out set both versions took about an hour for 81 minutes of audio.

### Quick replies: speakers regrouped by voice

sherpa-onnx's speaker separator first cuts speech into turns and then groups the turns by voice. When two people reply to each other within a few seconds ("Ready?" "Almost." "Okay, go."), one turn can hold both, its voice fingerprint is a blend, and a whole exchange goes to one speaker. So the app also fingerprints the speech in 1-second windows every 0.25 s, groups the windows by voice (average-linkage clustering of cosine distances, stopping at 0.78), drops groups with under 6% of the windows, and gives each window the closest group, smoothed with a cost of 0.1 per change so a label does not flicker (Viterbi), twice over. The speech is still read in the stretches the separator's turns give, so the speech model keeps its context and writes the same words; each line is then split by its words' times where the regrouped speaker changes (a run under 0.4 s joins its neighbour). It adds about 2.6 seconds per minute of audio on two threads.

It was chosen on [VoxConverse](https://github.com/joonson/voxconverse) (CC BY 4.0: debates, talk shows and news with human speaker labels): 60 practice recordings of 2 to 6 speakers, up to 6 minutes each, plus its 17 practice one-speaker recordings. Window length (1, 1.5, 2 s) and the stopping distance (0.5 to 0.85) were swept there, and the middle of the best range was taken. Two ideas lost on practice: relabelling windows against the separator's own speakers (4.17% to 3.23%, against 1.91%), because a blended turn gives a blended voice to compare with; and cutting the audio at every regrouped change before reading it, which gave the speech model shorter stretches and, on a real phone recording, worse words. "Wrong person" is the share of speech given to the wrong speaker; speaker time wrong (DER) also counts missed and extra speech. Then, once, on held-out data:

| Held out | Wrong person: before | Now | Gain (95% range) | Right speaker count |
| --- | --- | --- | --- | --- |
| 48 VoxConverse recordings, 2 to 6 speakers | 5.75% | **2.71%** | 3.0 points (1.4 to 4.7) | 22 → **27** of 48 |
| 9 VoxConverse recordings, one speaker | 6.0% | **0.0%** | | 7 → **9** of 9 |
| 30 AMI meetings (speakers only) | 9.34% | **3.28%** | 6.1 points (3.5 to 9.0) | 11 → **15** of 30 |
| 31 Simsamu phone calls (speakers only) | 8.56% | **5.62%** | 2.9 points (−1.9 to 7.0) | 20 → **27** of 31 |

On the app's own 92 held-out benchmark recordings, whole pipeline: speaker time wrong (DER) 13.4% → **9.4%** (gain 4.1 points, 95% range 2.1 to 6.2), right speaker count 72 → **75** of 86, word error rate 2.4% both times. On the first 15 held-out AMI meetings in order, whole pipeline: the same words (20.7% word error both times), right speaker count 5 → **9** of 15, speaker time wrong 21.1% → 19.2% (gain 1.9 points, 95% range −1.1 to 5.5, so within chance), and 14 laughter tags where the meetings' references mark none, against 9 before, as the short gaps between a split line's parts are now listened to for sounds.

A smaller share, 4%, was also tried after this: better on 60 practice VoxConverse recordings (right count 34 → 42 of 60) and no change on the app's practice recordings, but on the held-out recordings above it added extra speakers (right count 75 → 69 of 86, DER 9.4% → 9.8%). Those are the recordings most like what people upload, so the share stays at 6%. This one choice was made after looking at held-out numbers; 6% is the setting that practice data had picked first, so the held-out results above were measured before it.

[Simsamu](https://huggingface.co/datasets/diarizers-community/simsamu) (MIT) was added afterwards as a harder test, closer to a phone recording of friends: 61 simulated French emergency calls in which the caller, heard through a phone speaker, plays someone shy, angry or frightened. It was split at random into 30 practice and 31 held-out calls. On the practice calls regrouping took wrong-person speech from 13.2% to 4.8% (gain 8.3 points, 4.5 to 12.0); on the held-out calls the gain is likely but not proven, as the 95% range above includes zero (20 calls better, 4 worse). One more step lost on the practice calls: joining groups whose average voices are close, so that one person who shouts is not split in two. It helped at exactly one distance (0.3: 4.8% to 3.9%, 95% range of the gain 0.0 to 2.6), did nothing at 0.25 and hurt from 0.35 up, and from 0.5 it hurt the practice meetings badly (2.4% to 5.8%), so it is not used. Nor did other voice fingerprints help on the practice calls: at their best stopping distance WeSpeaker's ResNet34 scored 3.3% and WeSpeaker's CAM++ 8.7%, against 3.5% for the app's 3D-Speaker CAM++ at the same distance, and the stopping distance itself moves the result by more than that (3.5% to 5.1% between 0.80 and 0.82), so the app keeps its model and its 0.78.

When the count is wrong, it is usually too low: quiet people with little to say are merged into someone else. On the practice one-speaker recordings it split one voice once (0.06% of their speech); no held-out one-speaker recording was split. Two people talking at the same moment still get one speaker.

### Real meetings

Measured on 30 held-out ten-minute stretches of 16 real meetings from the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/), about 5 hours of unscripted English among four people, recorded with headset microphones mixed together (like a video call). The settings were tuned on 8 other AMI meetings with different people and rooms; the fingerprint change was also checked on 24 more practice meetings. "Before" is the version above without the minor-speaker merge and with TitaNet fingerprints. Each change was checked with a paired bootstrap over the recordings (`benchmark/compare.py`).

| | Before | Now |
| --- | --- | --- |
| Word error rate | 25.1% | **23.6%** |
| Speaker time wrong (DER) | 25.8% | **21.1%** |
| Right number of speakers | 1 of 30 | **11 of 30** |
| Speakers found, right or off by one | 1 of 30 | **26 of 30** (before: 8 to 17 speakers for 4 people) |
| Laughs tagged | 1 of 24 | 1 of 24 |

The minor-speaker merge cut speaker time wrong from 25.8% to 23.2% (95% range of the gain: 1.5 to 3.7 points). The CAM++ fingerprints cut it to 21.1%; on these 30 meetings alone that gain was not certain (95% range: 4.9 points better to 0.7 worse), but over these and the 24 untouched practice meetings together it was (2.2 points; 95% range 0.1 to 4.4), with the right speaker count on 23 of 54 meetings against 16. They now count too few speakers more often than too many (13 and 6 of 30, against 8 and 13). Parakeet for English cut word errors from 25.0% to 23.6% (95% range of the gain: 0.8 to 2.2 points), mostly by leaving out fewer words. Word error rates here use the scoring of [the benchmark](benchmark/README.md), which joins AMI's spelled-out letters (T_V_ is TV) and British -ise spellings; the earlier figures of this table (25.9% and 25.7%) did not.

What the meetings show:

* **Most word errors are words left out, not mishearings.** About 16% of the reference words are missing from the output (19% with Whisper), against 5% misheard. With Whisper, 98% of the missing words fell inside audio that was transcribed, and more than half were said while someone else was talking (the speech model writes the main speaker and drops the other); the rest are mostly false starts, repeated words ("the the") and short replies ("yeah", said 1,137 times among the missing words). The references keep all of those, so part of this error is a difference of style rather than a mistake. The hardest meetings (EN2002, four colleagues talking freely over each other) average 33% word error, and one of their stretches 47%; the easiest stretch is 9%.
* **Laughs in meetings are not found.** They are quiet, short and usually under someone's speech, and the sound tagger hears them as breathing or a sigh.
* **Whisper large-v3 helps little here.** On 4 of the held-out meetings it made about 1 point fewer word errors than turbo (26.5% against 25.5%, not certain), and took about 6 times as long (127 against 22 minutes for 40 minutes of audio on two threads, with other work sharing the CPU). Turbo stays the default for other languages; English now goes to Parakeet.
* **Tried and dropped:** shorter decoding regions (10 s instead of 20 s) were slightly worse; finding sounds on the level-evened copy found no more meeting laughs and added false tags on the recordings.
* **Voice separation, tried and dropped.** Where the speaker separator heard two people at once (12% of meeting speech), the audio was split into two voices with torchaudio's ConvTasNet (trained on pairs of clean read sentences, 8 kHz), and the voice missing from the transcript was transcribed and added. It recovered talked-over words (dropped words 1,823 to 1,562 on the practice meetings), but only about half of the added words had really been said, and some added lines were in other languages or repeated one word. Word error rose from 20.6% to 21.2%; with the strictest rule for adding a line it was 20.5%, a difference within chance. This one was not added.
* **Meeting-trained separation, tried and dropped.** pyannote's speech-separation-ami-1.0, trained on the AMI training meetings (none of the practice or held-out meetings), finds speakers and splits their voices in one pass. On the 8 practice meetings it was tried three ways. Its speaker labels on the app's words: speaker error 20.0% against the app's 19.0%, and the right speaker count on 3 meetings against 5, because it often merges two of four people (it was better on 2 meetings and worse on 4). Adding separated lines where words were missing: 20.55% word error against 20.56% with the best rule, no change. Rebuilding every line from its separated voices: 23.7% against 20.6%; the separation itself helped (the same speaker turns read from the original audio gave 28.8%), but its speaker turns are worse than the app's, and the separated voices are less clean than Whisper needs. It also took 11 to 19 minutes for each 10-minute meeting on a 4-core computer, against about 2 for the whole app. Not added; with no gain on the practice meetings, the held-out meetings were not used.

### A Parakeet trained further on talks and meetings

[`training/`](training/README.md) holds the scripts that fine-tuned Parakeet on this CPU, on 22.3 hours of People's Speech recordings and 2.8 hours of AMI meetings. Through the whole app, on 11 held-out TED talks, it got 3.00% of words wrong against 3.39% for the shipped model (95% range of the gain 0.11 to 0.65 points), and on 400 held-out meeting clips 9.94% against 10.37% (0.15 to 0.71). Held-out video clips and the 92 clear recordings moved the same way, within chance. The app now downloads the trained model, published at [VishwaPrerepa/transcript-studio-parakeet](https://huggingface.co/VishwaPrerepa/transcript-studio-parakeet) (CC BY 4.0).

### Telugu

Measured on Google's FLEURS Telugu recordings (read Wikipedia sentences, CC BY 4.0): 311 practice clips to choose the model, and held-out clips from other speakers to check it. Telugu words are long, so one wrong letter fails a whole word; the character error is the fairer measure.

| On 311 practice clips | Characters wrong | Words wrong | Speed |
| --- | --- | --- | --- |
| **AI4Bharat IndicConformer** (now) | **7.6%** | 24.8% | 0.13 × the audio's length |
| IndicASR, the wav2vec2 model Deaf 8 uses | 12.5% | 44.9% | 0.79 × |
| Whisper turbo and large-v3 | no text at all before the fix below (not measured since) | | 2.4 × and slower |
| Cohere Transcribe | cannot read Telugu (it knows 14 languages) | | |

IndicConformer's lead over IndicASR is 4.9 points of characters (95% range 4.4 to 5.5). Through the whole app, on 10 recordings of six held-out sentences each with pauses between them (12.6 minutes), it detected Telugu in all 10 and got 11.8% of characters wrong, against 11.7% for the same 60 sentences read one at a time, so the app's own steps add almost nothing. On the 44 sentences that are all Telugu it is 8.2%; the 16 with numbers or English words reach 20.7%, mostly because the speech says "ఇరవై తొమ్మిది" where the reference writes "29", and the model writes English words in Telugu script ("జార్జ్ బుష్") where the reference uses English letters.

The language check: Whisper base named Telugu for 66% of single practice clips (Malayalam 14%, never English). So when the five longest stretches are not mostly English, up to 12 vote, and Telugu wins when it has the most votes (a tie included).

### The English-only check

The check is Whisper base's language identification on the five longest stretches of speech; at least 60% must be heard as English. Measured by running the app's own steps up to the check, with practice sets to choose the rule and held-out sets to test it:

| Held-out recordings | Accepted as English |
| --- | --- |
| 87 full test recordings with speech (clear, noisy, several speakers; 5 had no speech and were already refused as silent) | **87 (100%)** |
| 435 People's Speech clips, mostly 2 to 15 seconds | 426 (97.9%) |
| 390 AMI meeting snippets, mostly 1 to 6 seconds, far-field and overlapping | 344 (88.2%) |
| 450 FLEURS clips in Telugu, Tamil, Kannada, Malayalam, Hindi, Spanish, French, German and Chinese (50 each) | 1 (0.2%, Telugu) |

On the practice sets the share needed (40% to 100%) changed nothing, because most short clips have a single stretch and so a single vote. The weak spot is very short, noisy English: a snippet of a few seconds has one vote, and a wrong vote refuses it. Recordings mixing English with another language (such as Telugu with English words) were not measured; one such 8-second video was refused.

### Whisper's letters in other scripts

sherpa-onnx returns each of Whisper's word pieces already turned into text, and a piece that holds only part of a letter comes back empty. In scripts whose letters take several bytes, letters went missing: Telugu came out blank, and Hindi lost most vowel signs ("से मंलार को काना" for "इसे मंगलवार को काटना"). sherpa-onnx also lets Whisper write only about 6 pieces per second of audio, so sentences in those scripts stopped early. Whisper is now given its pieces written as hex, the app joins their bytes before reading them as text, and a region that uses nearly all of its pieces is read again with up to 10 seconds of silence after it, which raises the limit (later regions of the same recording get the silence at once). Measured with Whisper turbo on FLEURS practice sentences:

| | Characters wrong before | After | Time |
| --- | --- | --- | --- |
| Hindi, 15 sentences | 62.3% | **14.7%** (95% range of the change: −52.5 to −42.5 points) | 1.7 times as long, for the longer text |
| Spanish, 10 sentences | 1.5% | 1.5% (the same text; it never reaches the limit) | the same |

With silence always added, Spanish was 1.3% (one sentence better, nine the same) but took 46% longer, which is why it is only added where the limit is reached.

### Translation

Measured on [NTREX-128](https://github.com/MicrosoftTranslator/NTREX) (CC BY-SA 4.0): news sentences translated by professionals from English into 128 languages. The model was chosen on sentences 1–300 and checked once on sentences 1001–1300. The score is chrF (0–100, higher is better; it counts matching letter sequences, so it runs low for Chinese). Both models ran in int8 with beam search 4.

| Held-out, 300 sentences | M2M100 418M | **M2M100 1.2B** | Change (95% range) |
| --- | --- | --- | --- |
| English to Spanish | 58.7 | 60.8 | +2.2 (+1.5 to +2.8) |
| English to French | 59.7 | 64.0 | +4.3 (+3.4 to +5.1) |
| English to Hindi | 55.8 | 56.7 | +0.9 (−0.2 to +1.9) |
| English to Chinese | 25.0 | 28.1 | +3.1 (+2.3 to +3.9) |
| English to Arabic | 52.0 | 43.7 | **−8.3** (−9.6 to −7.1) |
| Hindi to English | 60.3 | 62.4 | +2.2 (+1.5 to +2.9) |
| Spanish to English | 59.1 | 61.4 | +2.3 (+1.6 to +3.0) |
| Chinese to English | 46.7 | 49.7 | +3.0 (+2.3 to +3.9) |

The 1.2B model is better for 6 of the 8 pairs and takes about twice as long. It is much worse into Arabic, on the practice sentences too (−7.9): its Arabic is less accurate overall, and it once repeated one word to the length limit. Blocking repeated 4-word sequences did not help (39.6 against 39.4 on practice), so decoding is left as it was. Translations are literal; names and idioms are often kept in English.

Telugu is not among M2M100's 100 languages. IndicTrans2 (MIT licence) covers it, but its Hugging Face download asks each user to accept its terms, and Opus-MT's English–Dravidian model, which includes Telugu, scores chrF 36 on its own English–Telugu test.

Speed, on two CPU threads in the Docker image: a 3-minute English video (422 words) was translated into Spanish in 20 seconds, model loading included, with 3.3 GB of memory for the whole app.

## Limits

* The public site transcribes English only (see above). About one in ten very short (under ~6 seconds), noisy English clips is wrongly refused; longer recordings were all accepted.
* English word times come from Parakeet, in 80 ms steps. On the 30 held-out meetings, measured against AMI's own word times, a word's start was typically 0.055 s off (98% within 0.25 s), against 0.27 s (48%) for the earlier estimate, and 96% of highlighted words overlap the spoken word, against 51%. Whisper's ONNX export returns no timestamps, so in other languages each word gets a share of the voiced audio in its region (at most 20 seconds, cut at pauses) in proportion to its length: close enough for captions, not for frame-exact editing.
* Speaker separation can merge similar voices or split one voice, especially with crosstalk or music. In real four-person meetings it usually finds 3 or 5 speakers instead of 4. Reassign segments in the editor or ask the agent.
* Speaker labels follow the voice, so one person who shouts, whispers or moves away from the microphone can become a second "speaker", and two similar voices can become one. To merge two labels, click one and give it the other's name; to fix one line, change its speaker.
* The speech models can mishear names and rare terms, and occasionally write text for noise. Regions that the sound tagger does not hear as a voice, such as laughter, an animal or a noisy room, lose their text and can be tagged as a sound instead. Text that is only laughter ("Ha ha ha") becomes a (laughter) tag. The agent's "Fix misheard names and punctuation" works best when you tell it the correct names.
* Telugu comes without punctuation (the model writes none) and with numbers as words. Lines break at pauses.
* Free translation is literal and less fluent than the agent's. M2M100 has no Telugu, and it is weak into Arabic and Chinese (see Translation). Each line is translated on its own, without the lines around it.
* Processing is CPU-bound. With Whisper base, a 44-second test video took about 10 seconds on two CPU threads, speakers and sound tags included; with turbo it took about 28 seconds, and with Parakeet (English) about 13. Large-v3 is slower still (not timed here).

## Tests

```sh
python -m unittest discover -s transcript_studio -t .
```

The tests run offline: speech models are replaced with stubs, and the Managed Agents API with a scripted fake that checks the tool loop, approvals, reconnects and the async-tools fallback. FFmpeg is needed for the media tests.
