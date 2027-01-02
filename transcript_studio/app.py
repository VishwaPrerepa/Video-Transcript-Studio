"""Transcript Studio: upload a recording, get a speaker-labelled transcript, edit it with an agent."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock, Thread
import time
from uuid import uuid4

from flask import Flask, Response, abort, jsonify, render_template, request, send_file
from werkzeug.middleware.proxy_fix import ProxyFix

from .agent import AgentSettings, Conversation
from .media import SAMPLE_RATE, MediaError, cut_clip, describe_length
from .transcribe import local_engine
from .transcript import Transcript, TranscriptError
from .translate import LANGUAGES, TranslationError, Translator, code


def setting(name: str, private: int, public: int) -> int:
    return int(os.environ.get(name, public if PUBLIC else private))


# Public mode is for a website open to anyone: the agent is off (it would bill the site owner
# for every visitor's chat), and uploads, length, queue and retention are limited.
PUBLIC = os.environ.get("TRANSCRIPT_PUBLIC") == "1"
EXPIRY = setting("TRANSCRIPT_EXPIRY_MINUTES", 120, 30) * 60  # idle jobs and their files are then removed
MAX_JOBS = setting("TRANSCRIPT_MAX_JOBS", 8, 12)
MAX_WAITING = setting("TRANSCRIPT_MAX_WAITING", 3, 5)
MAX_UPLOAD_MB = setting("TRANSCRIPT_MAX_UPLOAD_MB", 4096, 500)
MAX_MINUTES = setting("TRANSCRIPT_MAX_MINUTES", 240, 20)
MAX_TRANSLATIONS = setting("TRANSCRIPT_MAX_TRANSLATIONS", 20, 3)  # target languages per transcript
COOLDOWN = setting("TRANSCRIPT_COOLDOWN_SECONDS", 0, 60)  # a visitor's wait after a transcript, before the next upload
LANGUAGE = re.compile(r"^(|[a-z]{2,3})$")
# When the page is served from another address (a front door such as Vercel that forwards to this server),
# TRANSCRIPT_API_ORIGIN is this server's own public address, so uploads and the API go straight here, and
# TRANSCRIPT_ALLOW_ORIGINS lists the front-door addresses whose pages may call the API.
API_ORIGIN = os.environ.get("TRANSCRIPT_API_ORIGIN", "").rstrip("/")
ALLOW_ORIGINS = {origin.rstrip("/") for origin in re.split(r"[\s,]+", os.environ.get("TRANSCRIPT_ALLOW_ORIGINS", "")) if origin}
# The address search engines should list: TRANSCRIPT_SITE_URL, else the first front-door address, else the
# address the page was asked for. The server's own address then points to it, so the two do not compete.
SITE_URL = (os.environ.get("TRANSCRIPT_SITE_URL")
            or next(iter(re.split(r"[\s,]+", os.environ.get("TRANSCRIPT_ALLOW_ORIGINS", "").strip())), "")).rstrip("/")
# Google Search Console's "HTML tag" code, which proves to Google that the site is yours (it is public).
GOOGLE_VERIFICATION = os.environ.get("TRANSCRIPT_GOOGLE_VERIFICATION", "").strip()
UPDATED = "2027-01-02"
REPOSITORY = "https://github.com/VishwaPrerepa/Video-Transcript-Studio"  # when the page's text last changed, for the sitemap
NO_AGENT = "The agent is not available on this site."

app = Flask(__name__, static_url_path="/assets", template_folder="static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 ** 2
# Behind a hosting proxy, set TRANSCRIPT_PROXIES to the number of proxies so client addresses are real.
if proxies := int(os.environ.get("TRANSCRIPT_PROXIES", "0")):
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=proxies, x_proto=proxies, x_host=proxies)
engine = local_engine()
engine.max_seconds = MAX_MINUTES * 60
translator = Translator(engine.models, engine.threads)
worker = ThreadPoolExecutor(max_workers=1)
jobs_lock = Lock()


def preload() -> None:
    """Load the models most recordings need (English, speakers, sounds, translation), so the first visitor
    does not wait for them. It runs on the job worker, so a recording uploaded meanwhile waits its turn."""
    import numpy as np
    try:
        if engine.parakeet:
            engine.english_reader
            engine.identifier
        engine.diarizer.turns(np.zeros(SAMPLE_RATE, dtype=np.float32))
        engine.tagger
        if translator.available:
            with translator.lock:
                translator._load()
    except Exception as error:  # a model that fails to load is reported again when a recording needs it
        app.logger.warning("Preloading the models failed: %s", error)


# TRANSCRIPT_PRELOAD=1 loads the models at start (the public image sets it).
if os.environ.get("TRANSCRIPT_PRELOAD") == "1":
    worker.submit(preload)


def anthropic_client():
    import anthropic
    return anthropic.Anthropic()


@dataclass
class Job:
    directory: TemporaryDirectory
    name: str
    language: str
    speakers: bool
    client: str = ""
    state: str = "queued"  # queued, running, done, failed
    progress: float = 0.0
    stage: str = "Waiting"
    error: str = ""
    cancelled: bool = False
    transcript: Transcript | None = None
    conversation: Conversation | None = None
    translation: dict | None = None  # the latest translation: language, state, progress, error
    touched: float = field(default_factory=time.monotonic)
    created: float = field(default_factory=time.monotonic)

    @property
    def folder(self) -> Path:
        return Path(self.directory.name)

    @property
    def source(self) -> Path:
        return self.folder / "media"


jobs: dict[str, Job] = {}
finished: dict[str, float] = {}  # when each visitor's last transcript was ready (monotonic seconds)


def wait_left(client: str) -> int:
    """Seconds this visitor must still wait before uploading again (call with jobs_lock held)."""
    if not COOLDOWN or client not in finished:
        return 0
    left = finished[client] + COOLDOWN - time.monotonic()
    if left <= 0:
        del finished[client]
        return 0
    return int(left) + 1


def find(job_id: str) -> Job:
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise LookupError
        job.touched = time.monotonic()
        return job


def ready(job_id: str) -> Job:
    job = find(job_id)
    if job.transcript is None:
        raise TranscriptError("The transcript is not ready yet.")
    return job


@app.errorhandler(LookupError)
def missing(_error):
    return jsonify(error="This recording has expired. Upload it again."), 404


@app.errorhandler(TranscriptError)
def bad_request(error):
    return jsonify(error=str(error)), 400


@app.errorhandler(413)
def too_large(_error):
    size = f"{MAX_UPLOAD_MB // 1024} GB" if MAX_UPLOAD_MB % 1024 == 0 else f"{MAX_UPLOAD_MB} MB"
    return jsonify(error=f"This file exceeds the {size} upload limit."), 413


def agent_enabled() -> bool:
    return not PUBLIC and AgentSettings.load() is not None


@app.after_request
def allow_front_door(response):
    """Let pages from the listed front-door addresses call the API. Jobs are reached by their random id, not
    cookies, so no credentials are allowed."""
    origin = request.headers.get("Origin", "").rstrip("/")
    if request.path.startswith("/api/") and origin and origin in ALLOW_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Max-Age"] = "600"
        response.headers.add("Vary", "Origin")
    return response


def site_url() -> str:
    return SITE_URL or request.url_root.rstrip("/")


@app.get("/")
def index():
    upload = f"{MAX_UPLOAD_MB // 1024} GB" if MAX_UPLOAD_MB % 1024 == 0 else f"{MAX_UPLOAD_MB} MB"
    page = render_template("index.html", public=PUBLIC, english_only=engine.english_only,
                           max_length=describe_length(MAX_MINUTES * 60),
                           max_upload=upload, expiry=describe_length(EXPIRY), api=API_ORIGIN, site=site_url(),
                           google_verification=GOOGLE_VERIFICATION)
    return page, 200, {"Cache-Control": "no-store"}


def text(body: str, mimetype: str = "text/plain"):
    return Response(body, mimetype=f"{mimetype}; charset=utf-8", headers={"Cache-Control": "public, max-age=3600"})


@app.get("/robots.txt")
def robots():
    """A public site is open to search engines and AI crawlers, except its API; a private one is closed."""
    if not PUBLIC:
        return text("User-agent: *\nDisallow: /\n")
    return text(f"User-agent: *\nAllow: /\nDisallow: /api/\n\nSitemap: {site_url()}/sitemap.xml\n")


@app.get("/sitemap.xml")
def sitemap():
    if not PUBLIC:
        abort(404)
    return text('<?xml version="1.0" encoding="UTF-8"?>\n'
                '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                f"  <url><loc>{site_url()}/</loc><lastmod>{UPDATED}</lastmod></url>\n"
                "</urlset>\n", "application/xml")


@app.get("/llms.txt")
def llms():
    """A plain summary for AI assistants and answer engines (the proposed llms.txt convention)."""
    if not PUBLIC:
        abort(404)
    site = site_url()
    language = ("English speech only (other languages are refused with a message, because only English has been "
                "tested)" if engine.english_only else "English, plus other languages through Whisper")
    return text(f"""# Video Transcript Studio

> A free website that turns a video or audio recording into an editable transcript with speaker labels, word
> timing and sound tags, then translates it and exports subtitles. It runs open speech models on its own server;
> recordings are not sent to any AI service.

- Website: {site}/
- Source code and accuracy measurements: {REPOSITORY}

## What it does

- Transcribes {language}.
- Labels who is speaking (Speaker 1, Speaker 2, ...), checking the voice every quarter second.
- Times every word, and tags sounds such as laughter, applause and music.
- Lets you edit lines, rename or merge speakers, undo, search and cut clips.
- Translates the transcript into 100 languages with an open model (M2M100), on the same server.
- Exports SRT and WebVTT subtitles, plain text, Markdown and JSON with word timings.
- Accepts files up to {describe_length(MAX_MINUTES * 60)} long; files are deleted {describe_length(EXPIRY)} after last use.
- Free, with no account.

## How accurate it is

Measured on recordings its settings were never tuned on (details in the repository's README):

- 2.4% of words wrong on 92 recordings of read English speech with background noise and sounds.
- About 20% of words wrong on real AMI business meetings, where people talk over each other.
- Speaker labels: 9.4% of speech time wrong on the 92 recordings; 2.7% of speech given to the wrong person on
  48 VoxConverse debates and talk shows.

## Limits

- One person who shouts or moves away from the microphone can get a second speaker label; merge them in the editor.
- Words spoken over another speaker are often missed.
- Processing runs on one CPU server, so a long recording takes minutes.

## Models

NVIDIA Parakeet TDT 0.6B v2 (fine-tuned by the project on People's Speech and AMI, published on Hugging Face as
VishwaPrerepa/transcript-studio-parakeet), Whisper base for language checks, pyannote segmentation and
3D-Speaker CAM++ for speakers, CED for sounds, M2M100 1.2B for translation, all through sherpa-onnx and
CTranslate2.
""", "text/markdown")


class Cancelled(Exception):
    pass


def process(job: Job) -> None:
    def progress(fraction, stage):
        if job.cancelled:
            raise Cancelled  # stop at the next step, so the worker is free for the next upload
        job.progress, job.stage = round(fraction, 3), stage

    if job.cancelled:
        job.state = "failed"
        return
    job.state = "running"
    try:
        job.transcript = engine.transcribe(job.source, job.folder, name=job.name, language=job.language,
                                           speakers=job.speakers, progress=progress)
        job.state = "done"
        with jobs_lock:
            finished[job.client] = time.monotonic()
    except Cancelled:
        job.state, job.error = "failed", "Cancelled."
    except MediaError as error:
        job.state, job.error = "failed", str(error)
    except Exception:
        app.logger.exception("Transcription failed")
        job.state, job.error = "failed", "Transcription failed. Check the server log and try again."
    finally:
        for name in ("audio.f32", "even.f32"):
            (job.folder / name).unlink(missing_ok=True)


@app.post("/api/jobs")
def create_job():
    media = request.files.get("media")
    if media is None or not media.filename:
        return jsonify(error="Choose a video or audio file."), 400
    language = request.form.get("language", "")
    if not LANGUAGE.match(language):
        return jsonify(error="Choose a language from the list, or automatic detection."), 400
    client = request.remote_addr or ""
    with jobs_lock:
        active = [job for job in jobs.values() if job.state in ("queued", "running")]
        if PUBLIC and any(job.client == client for job in active):
            return jsonify(error="You already have a recording in progress. Wait for it to finish."), 429
        if left := wait_left(client):
            return (jsonify(error=f"You can upload your next recording in {left} seconds.", retry_after=left), 429,
                    {"Retry-After": str(left)})
        if len(active) >= MAX_WAITING or len(jobs) >= MAX_JOBS:
            return jsonify(error="Transcript Studio is busy. Try again in a few minutes."), 429
        job_id = uuid4().hex
        name = Path(media.filename).stem[:120] or "Recording"
        job = Job(TemporaryDirectory(prefix="transcript-"), name, language, request.form.get("speakers", "1") == "1",
                  client)
        jobs[job_id] = job
    try:
        media.save(job.source)
    except Exception:
        discard(job_id)
        app.logger.exception("Could not save upload")
        return jsonify(error="Could not save the upload."), 500
    worker.submit(process, job)
    return jsonify(id=job_id), 202


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    job = find(job_id)
    stage = job.stage
    if job.state == "queued":
        with jobs_lock:
            ahead = sum(other.state in ("queued", "running") and other.created < job.created
                        for other in jobs.values())
        if ahead:
            stage = f"Waiting for {ahead} recording{'s' if ahead > 1 else ''} ahead of yours"
    response = {"state": job.state, "progress": job.progress, "stage": stage, "error": job.error,
                "agent": agent_enabled(), "translate": translator.available, "translation": job.translation}
    since = request.args.get("since", type=int)
    if job.transcript is not None and since != job.transcript.revision:
        response["transcript"] = job.transcript.to_dict()
    elif job.transcript is not None:
        response["revision"] = job.transcript.revision
    return jsonify(response), 200, {"Cache-Control": "no-store"}


@app.get("/api/jobs/<job_id>/media")
def job_media(job_id):
    job = find(job_id)
    if not job.source.is_file():
        raise LookupError
    return send_file(job.source, conditional=True, download_name=job.name, max_age=0)


def translate(job: Job) -> None:
    task = job.translation
    if job.cancelled:
        task["state"] = "failed"
        return
    task["state"] = "running"

    def progress(fraction):
        if job.cancelled:
            raise Cancelled
        task["progress"] = round(fraction, 3)

    try:
        transcript = job.transcript
        main = (transcript.languages() or ["en"])[0]
        with transcript.lock:
            speech = [(segment.id, segment.text, segment.language or main)
                      for segment in transcript.segments if segment.kind == "speech" and segment.text.strip()]
        texts = translator.translate([(text, language) for _, text, language in speech], task["language"], progress)
        transcript.add_translation(task["language"], [(segment_id, text) for (segment_id, _, _), text in zip(speech, texts)
                                                      if text.strip()])
        task["state"], task["progress"] = "done", 1.0
    except Cancelled:
        task["state"], task["error"] = "failed", "Cancelled."
    except (TranslationError, TranscriptError) as error:
        task["state"], task["error"] = "failed", str(error)
    except Exception:
        app.logger.exception("Translation failed")
        task["state"], task["error"] = "failed", "Translation failed. Check the server log and try again."


@app.get("/api/translation/languages")
def translation_languages():
    return jsonify(available=translator.available,
                   languages=sorted(({"code": key, "name": name} for key, name in LANGUAGES.items()),
                                    key=lambda language: language["name"]))


@app.post("/api/jobs/<job_id>/translations")
def create_translation(job_id):
    job = ready(job_id)
    language = code(str(json_body().get("language", "")))
    if not translator.available:
        return jsonify(error="Translation is not set up on this server."), 400
    if language not in LANGUAGES:
        return jsonify(error="Choose a language from the list."), 400
    with jobs_lock:
        if job.translation and job.translation["state"] in ("queued", "running"):
            return jsonify(error="A translation is already in progress. Wait for it to finish."), 409
        if language not in job.transcript.translations and len(job.transcript.translations) >= MAX_TRANSLATIONS:
            return jsonify(error=f"This transcript already has {MAX_TRANSLATIONS} translations."), 429
        job.translation = {"language": language, "name": LANGUAGES[language], "state": "queued", "progress": 0.0,
                           "error": ""}
    worker.submit(translate, job)
    return jsonify(job.translation), 202


def json_body() -> dict:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise TranscriptError("Send a JSON object.")
    return data


@app.post("/api/jobs/<job_id>/segments/<int:segment_id>")
def edit_segment(job_id, segment_id):
    job = ready(job_id)
    data = json_body()
    if "text" in data:
        job.transcript.edit_segments([(segment_id, data["text"])], f"Edit #{segment_id}")
    if "speaker" in data:
        job.transcript.assign_speaker(segment_id, str(data["speaker"]))
    return jsonify(transcript=job.transcript.to_dict())


@app.post("/api/jobs/<job_id>/speakers/<speaker>")
def rename(job_id, speaker):
    job = ready(job_id)
    job.transcript.rename_speaker(speaker, json_body().get("name", ""))
    return jsonify(transcript=job.transcript.to_dict())


@app.post("/api/jobs/<job_id>/undo")
def undo(job_id):
    job = ready(job_id)
    label = job.transcript.undo()
    return jsonify(undone=label, transcript=job.transcript.to_dict())


EXPORT_TYPES = {"srt": "application/x-subrip", "vtt": "text/vtt", "txt": "text/plain",
                "md": "text/markdown", "json": "application/json"}


@app.get("/api/jobs/<job_id>/export/<fmt>")
def export(job_id, fmt):
    job = ready(job_id)
    if fmt not in EXPORT_TYPES:
        raise TranscriptError("Choose srt, vtt, txt, md or json.")
    track = request.args.get("track", "original")
    body = job.transcript.export(fmt, track, speakers=request.args.get("speakers", "1") == "1",
                                 events=request.args.get("events", "1") == "1")
    suffix = "" if track == "original" else f".{track}"
    filename = re.sub(r"[^\w.-]+", "_", job.name) + suffix + "." + fmt
    disposition = "inline" if request.args.get("inline") else f'attachment; filename="{filename}"'
    return Response(body, mimetype=EXPORT_TYPES[fmt] + "; charset=utf-8",
                    headers={"Content-Disposition": disposition, "Cache-Control": "no-store"})


def clip_maker(job: Job):
    def make(start: float, end: float, title: str) -> dict:
        clip_id = "c" + uuid4().hex[:8]
        path = cut_clip(job.source, start, end, job.folder / clip_id, video=job.transcript.has_video)
        clip = {"id": clip_id, "start": round(start, 2), "end": round(end, 2), "title": title, "file": str(path)}
        job.transcript.add_clip(clip)
        return clip
    return make


@app.post("/api/jobs/<job_id>/clips")
def create_clip(job_id):
    job = ready(job_id)
    data = json_body()
    try:
        start, end = float(data.get("start")), float(data.get("end"))
    except (TypeError, ValueError):
        raise TranscriptError("Give the clip a start and end time.")
    title = " ".join(str(data.get("title") or "Clip").split())[:100]
    if not 1 <= end - start <= 600 or start < 0 or end > job.transcript.duration + 0.5:
        raise TranscriptError("Clips must be 1 second to 10 minutes long, inside the recording.")
    try:
        clip_maker(job)(start, end, title)
    except MediaError as error:
        raise TranscriptError(str(error))
    return jsonify(transcript=job.transcript.to_dict())


@app.get("/api/jobs/<job_id>/clips/<clip_id>")
def download_clip(job_id, clip_id):
    job = ready(job_id)
    clip = next((clip for clip in job.transcript.clips if clip["id"] == clip_id), None)
    if clip is None:
        raise LookupError
    path = Path(clip["file"])
    name = re.sub(r"[^\w.-]+", "_", clip["title"]) + path.suffix
    return send_file(path, as_attachment=request.args.get("inline") is None, download_name=name,
                     conditional=True, max_age=0)


def conversation(job: Job) -> Conversation:
    if PUBLIC:
        raise LookupError
    if job.conversation is None:
        settings = AgentSettings.load()
        if settings is None:
            raise TranscriptError("The agent is not set up. Run `ant apply` as described in the README, then restart.")
        job.conversation = Conversation(anthropic_client(), settings, job.transcript, clip_maker(job))
    return job.conversation


@app.route("/api/jobs/<job_id>/chat", methods=["GET", "POST"])
def chat(job_id):
    if PUBLIC:
        return jsonify(error=NO_AGENT), 404
    job = ready(job_id)
    if request.method == "POST":
        try:
            conversation(job).send(str(json_body().get("message", "")))
        except ValueError as error:
            raise TranscriptError(str(error))
        except RuntimeError as error:
            return jsonify(error=str(error)), 409
    if job.conversation is None:
        return jsonify(items=[], busy=False, revision=job.transcript.revision)
    return jsonify(**job.conversation.snapshot(), revision=job.transcript.revision), 200, {"Cache-Control": "no-store"}


@app.post("/api/jobs/<job_id>/chat/approvals/<call_id>")
def approve(job_id, call_id):
    if PUBLIC:
        return jsonify(error=NO_AGENT), 404
    job = ready(job_id)
    if job.conversation is None:
        raise LookupError
    try:
        job.conversation.decide(call_id, bool(json_body().get("allow")))
    except KeyError:
        return jsonify(error="This request has already been answered."), 409
    return jsonify(ok=True)


@app.post("/api/jobs/<job_id>/chat/stop")
def stop(job_id):
    if PUBLIC:
        return jsonify(error=NO_AGENT), 404
    job = ready(job_id)
    if job.conversation is not None:
        job.conversation.stop()
    return jsonify(ok=True)


def discard(job_id: str) -> None:
    with jobs_lock:
        job = jobs.pop(job_id, None)
    if job is None:
        return
    job.cancelled = True
    if job.conversation is not None:
        job.conversation.close()
    if job.state in ("queued", "running"):
        # Let the worker finish with the files, then remove them.
        def later():
            while job.state in ("queued", "running"):
                time.sleep(2)
            job.directory.cleanup()
        Thread(target=later, daemon=True).start()
    else:
        job.directory.cleanup()


@app.delete("/api/jobs/<job_id>")
def delete_job(job_id):
    discard(job_id)
    return "", 204


def sweep() -> None:
    while True:
        time.sleep(min(300, EXPIRY / 4))
        now = time.monotonic()
        with jobs_lock:
            stale = [job_id for job_id, job in jobs.items()
                     if now - job.touched > EXPIRY and job.state not in ("queued", "running")
                     and not (job.conversation and job.conversation.busy)]
        for job_id in stale:
            discard(job_id)


Thread(target=sweep, daemon=True).start()

if __name__ == "__main__":
    app.run(host=os.environ.get("TRANSCRIPT_HOST", "127.0.0.1"), port=int(os.environ.get("TRANSCRIPT_PORT", "5070")),
            threaded=True)
