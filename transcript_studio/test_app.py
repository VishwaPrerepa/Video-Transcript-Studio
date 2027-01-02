"""HTTP tests with the speech engine replaced by a stub."""

import io
import json
import threading
import shutil
import time
import unittest
from unittest.mock import patch

from . import app as server
from .transcript import Segment, Transcript, spread_words


def fake_transcribe(source, workdir, *, name, language, speakers, progress, **_options):
    progress(0.5, "Transcribing 1 of 2")
    text = "Hello and welcome to the demo."
    return Transcript(name, 12.0, [
        Segment(0, 0.5, 4.0, text, "S1", language or "en", words=spread_words(text, 0.5, 4.0)),
        Segment(0, 5.0, 9.0, "Thanks for watching.", "S2", "en", words=spread_words("Thanks for watching.", 5.0, 9.0)),
    ])


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = server.app.test_client()
        patcher = patch.object(server.engine, "transcribe", side_effect=fake_transcribe)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(lambda: [server.discard(job_id) for job_id in list(server.jobs)])

    def upload(self, **form) -> str:
        data = {"media": (io.BytesIO(b"fake media"), "demo clip.mp4"), **form}
        response = self.client.post("/api/jobs", data=data, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 202, response.json)
        job_id = response.json["id"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = self.client.get(f"/api/jobs/{job_id}").json
            if status["state"] in ("done", "failed"):
                return job_id
            time.sleep(0.02)
        self.fail("job did not finish")

    def test_index(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Transcript Studio", response.data)
        with self.client.get("/assets/app.js") as script:
            self.assertEqual(script.status_code, 200)

    def test_english_only_page_has_no_language_menu(self):
        self.assertIn(b'id="language"', self.client.get("/").data)
        with patch.object(server.engine, "english_only", True):
            page = self.client.get("/").data
        self.assertNotIn(b'id="language"', page)
        self.assertIn(b"English speech only", page)

    def test_front_door_pages_reach_the_api(self):
        front, server_address = "https://studio.example.app", "https://transcripts.example.space"
        with patch.object(server, "ALLOW_ORIGINS", {front}), patch.object(server, "API_ORIGIN", server_address):
            self.assertIn(f'data-api="{server_address}"'.encode(), self.client.get("/").data)
            check = self.client.options("/api/jobs", headers={"Origin": front, "Access-Control-Request-Method": "POST"})
            self.assertEqual(check.status_code, 200)
            self.assertEqual(check.headers["Access-Control-Allow-Origin"], front)
            self.assertIn("POST", check.headers["Access-Control-Allow-Methods"])
            self.assertNotIn("Access-Control-Allow-Credentials", check.headers)
            other = self.client.get("/api/jobs/unknown", headers={"Origin": "https://elsewhere.example"})
            self.assertNotIn("Access-Control-Allow-Origin", other.headers)
        alone = self.client.get("/api/jobs/unknown", headers={"Origin": front})
        self.assertNotIn("Access-Control-Allow-Origin", alone.headers)
        self.assertIn(b'data-api=""', self.client.get("/").data)

    def test_vercel_project_forwards_to_the_server(self):
        import importlib.util
        from pathlib import Path
        spec = importlib.util.spec_from_file_location("make_vercel", Path(__file__).parent / "deploy" / "make_vercel.py")
        make_vercel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(make_vercel)
        config = make_vercel.project("https://someone-transcripts.hf.space/")
        self.assertEqual(config["rewrites"], [{"source": "/(.*)", "destination": "https://someone-transcripts.hf.space/$1"}])
        for wrong in ("http://someone.hf.space", "https://someone.hf.space/app", "someone.hf.space"):
            with self.assertRaises(ValueError):
                make_vercel.project(wrong)

    def test_upload_validation(self):
        self.assertEqual(self.client.post("/api/jobs", data={}).status_code, 400)
        response = self.client.post("/api/jobs", data={"media": (io.BytesIO(b"x"), "a.mp4"), "language": "english!"},
                                    content_type="multipart/form-data")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.client.get("/api/jobs/unknown").status_code, 404)

    def test_transcribe_edit_undo_and_export(self):
        job_id = self.upload(language="en")
        status = self.client.get(f"/api/jobs/{job_id}").json
        transcript = status["transcript"]
        self.assertEqual(transcript["name"], "demo clip")
        self.assertEqual(len(transcript["segments"]), 2)
        revision = transcript["revision"]
        self.assertNotIn("transcript", self.client.get(f"/api/jobs/{job_id}?since={revision}").json)

        edited = self.client.post(f"/api/jobs/{job_id}/segments/1", json={"text": "Hello and welcome to our demo."}).json
        self.assertEqual(edited["transcript"]["segments"][0]["text"], "Hello and welcome to our demo.")
        renamed = self.client.post(f"/api/jobs/{job_id}/speakers/S1", json={"name": "Ada"}).json
        self.assertEqual(renamed["transcript"]["speakers"]["S1"], "Ada")
        self.assertEqual(self.client.post(f"/api/jobs/{job_id}/speakers/S9", json={"name": "X"}).status_code, 400)

        srt = self.client.get(f"/api/jobs/{job_id}/export/srt")
        self.assertEqual(srt.status_code, 200)
        self.assertIn("attachment; filename=\"demo_clip.srt\"", srt.headers["Content-Disposition"])
        self.assertIn("Ada: Hello and welcome to our demo.", srt.get_data(as_text=True))
        self.assertNotIn("Ada", self.client.get(f"/api/jobs/{job_id}/export/txt?speakers=0").get_data(as_text=True))
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}/export/pdf").status_code, 400)
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}/export/srt?track=fr").status_code, 400)

        undone = self.client.post(f"/api/jobs/{job_id}/undo", json={}).json
        self.assertEqual(undone["undone"], "Rename Speaker 1")
        self.assertEqual(undone["transcript"]["speakers"]["S1"], "Speaker 1")

    def wait_for_translation(self, job_id) -> dict:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            task = self.client.get(f"/api/jobs/{job_id}").json["translation"]
            if task["state"] in ("done", "failed"):
                return task
            time.sleep(0.02)
        self.fail("translation did not finish")

    def test_translation_adds_a_track_shown_and_exported(self):
        job_id = self.upload(language="en")
        seen = []

        def fake_translate(lines, target, progress):
            seen.append((lines, target))
            progress(1.0)
            return [f"[{target}] {text}" for text, _language in lines]

        with patch.object(server.Translator, "available", new=True), \
                patch.object(server.translator, "translate", side_effect=fake_translate):
            self.assertTrue(self.client.get(f"/api/jobs/{job_id}").json["translate"])
            languages = self.client.get("/api/translation/languages").json
            self.assertIn({"code": "es", "name": "Spanish"}, languages["languages"])
            self.assertNotIn("te", [language["code"] for language in languages["languages"]])
            started = self.client.post(f"/api/jobs/{job_id}/translations", json={"language": "es"})
            self.assertEqual(started.status_code, 202, started.json)
            self.assertEqual(started.json["name"], "Spanish")
            task = self.wait_for_translation(job_id)
        self.assertEqual(task["state"], "done", task)
        self.assertEqual(seen, [([("Hello and welcome to the demo.", "en"), ("Thanks for watching.", "en")], "es")])
        transcript = self.client.get(f"/api/jobs/{job_id}").json["transcript"]
        self.assertEqual(transcript["translations"]["es"], {"1": "[es] Hello and welcome to the demo.",
                                                            "2": "[es] Thanks for watching."})
        srt = self.client.get(f"/api/jobs/{job_id}/export/srt?track=es").get_data(as_text=True)
        self.assertIn("[es] Thanks for watching.", srt)
        self.assertEqual(self.client.post(f"/api/jobs/{job_id}/undo", json={}).json["undone"], "Translate to es")

    def test_translation_requests_are_checked(self):
        job_id = self.upload(language="en")
        with patch.object(server.Translator, "available", new=False):
            missing = self.client.post(f"/api/jobs/{job_id}/translations", json={"language": "es"})
            self.assertEqual(missing.status_code, 400)
            self.assertIn("not set up", missing.json["error"])
        release = threading.Event()

        def slow_translate(lines, target, progress):
            release.wait(5)
            return [text for text, _language in lines]

        with patch.object(server.Translator, "available", new=True), \
                patch.object(server.translator, "translate", side_effect=slow_translate):
            for wrong in ("te", "klingon", ""):
                self.assertEqual(self.client.post(f"/api/jobs/{job_id}/translations", json={"language": wrong}).status_code, 400)
            self.assertEqual(self.client.post(f"/api/jobs/{job_id}/translations", json={"language": "fr"}).status_code, 202)
            busy = self.client.post(f"/api/jobs/{job_id}/translations", json={"language": "de"})
            self.assertEqual(busy.status_code, 409)
            release.set()
            self.assertEqual(self.wait_for_translation(job_id)["state"], "done")
            with patch.object(server, "MAX_TRANSLATIONS", 1):
                self.assertEqual(self.client.post(f"/api/jobs/{job_id}/translations", json={"language": "de"}).status_code, 429)
                self.assertEqual(self.client.post(f"/api/jobs/{job_id}/translations", json={"language": "fr"}).status_code, 202)
                self.assertEqual(self.wait_for_translation(job_id)["state"], "done")

    def test_a_failed_translation_reports_the_reason(self):
        job_id = self.upload(language="en")
        with patch.object(server.Translator, "available", new=True), \
                patch.object(server.translator, "translate", side_effect=server.TranslationError("Translation from 'te' is not available.")):
            self.client.post(f"/api/jobs/{job_id}/translations", json={"language": "es"})
            task = self.wait_for_translation(job_id)
        self.assertEqual((task["state"], task["error"]), ("failed", "Translation from 'te' is not available."))
        self.assertNotIn("es", self.client.get(f"/api/jobs/{job_id}").json["transcript"]["translations"])

    def test_media_is_served_with_ranges(self):
        job_id = self.upload()
        with self.client.get(f"/api/jobs/{job_id}/media", headers={"Range": "bytes=0-3"}) as response:
            self.assertEqual(response.status_code, 206)
            self.assertEqual(response.data, b"fake")

    def test_chat_without_agent_setup_explains_what_to_do(self):
        job_id = self.upload()
        with patch.object(server.AgentSettings, "load", return_value=None):
            self.assertFalse(self.client.get(f"/api/jobs/{job_id}").json["agent"])
            response = self.client.post(f"/api/jobs/{job_id}/chat", json={"message": "Summarise"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("ant apply", response.json["error"])
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}/chat").json["items"], [])

    def test_failed_transcription_reports_the_reason(self):
        from .media import MediaError
        with patch.object(server.engine, "transcribe", side_effect=MediaError("The audio track is empty.")):
            job_id = self.upload()
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}").json["error"], "The audio track is empty.")

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required")
    def test_clip_validation(self):
        job_id = self.upload()
        self.assertEqual(self.client.post(f"/api/jobs/{job_id}/clips", json={"start": 0, "end": 0.5}).status_code, 400)
        # The stub upload is not real media, so FFmpeg reports it cannot cut it.
        response = self.client.post(f"/api/jobs/{job_id}/clips", json={"start": 0, "end": 3, "title": "Intro"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("clip", response.json["error"])

    def test_delete(self):
        job_id = self.upload()
        self.assertEqual(self.client.delete(f"/api/jobs/{job_id}").status_code, 204)
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}").status_code, 404)

    def test_cancel_stops_the_running_transcription(self):
        started, release, steps = threading.Event(), threading.Event(), []

        def slow_transcribe(source, workdir, *, progress, **_options):
            started.set()
            release.wait(5)
            for number in range(1, 4):
                progress(number / 4, f"Transcribing {number} of 3")
                steps.append(number)
            return fake_transcribe(source, workdir, progress=progress, name="", language="", speakers=False)

        server.engine.transcribe.side_effect = slow_transcribe

        def post():
            data = {"media": (io.BytesIO(b"fake media"), "demo clip.mp4")}
            return self.client.post("/api/jobs", data=data, content_type="multipart/form-data").json["id"]

        running = post()
        self.assertTrue(started.wait(5))
        waiting = post()
        self.assertEqual(self.client.delete(f"/api/jobs/{waiting}").status_code, 204)
        self.assertEqual(self.client.delete(f"/api/jobs/{running}").status_code, 204)
        release.set()
        server.worker.submit(lambda: None).result(5)  # both jobs have left the worker
        self.assertEqual(steps, [])  # the running job stopped at its first step; the waiting one never started

if __name__ == "__main__":
    unittest.main()


class PrivateSiteTests(unittest.TestCase):
    def test_a_private_server_asks_search_engines_to_stay_away(self):
        client = server.app.test_client()
        self.assertIn("Disallow: /\n", client.get("/robots.txt").get_data(as_text=True))
        self.assertIn('<meta name="robots" content="noindex">', client.get("/").get_data(as_text=True))
        self.assertEqual(client.get("/sitemap.xml").status_code, 404)
        self.assertEqual(client.get("/llms.txt").status_code, 404)


class PreloadTests(unittest.TestCase):
    def test_preload_touches_each_model_and_survives_a_failure(self):
        loaded = []

        class Engine:
            parakeet = True
            english_reader = property(lambda self: loaded.append("english"))
            identifier = property(lambda self: loaded.append("identifier"))
            tagger = property(lambda self: loaded.append("tagger"))

            class diarizer:
                @staticmethod
                def turns(audio):
                    loaded.append("speakers")

        with patch.object(server, "engine", Engine()), \
                patch.object(server.Translator, "available", new=True), \
                patch.object(server.translator, "_load", side_effect=lambda: loaded.append("translation")):
            server.preload()
        self.assertEqual(loaded, ["english", "identifier", "speakers", "tagger", "translation"])
        with patch.object(server, "engine", Engine()), \
                patch.object(server.Translator, "available", new=True), \
                patch.object(server.translator, "_load", side_effect=RuntimeError("broken")), \
                self.assertLogs(server.app.logger, "WARNING"):
            server.preload()


class PublicModeTests(unittest.TestCase):
    """A public site never runs the agent and holds each visitor to one recording at a time."""

    def setUp(self):
        self.client = server.app.test_client()
        self.release = threading.Event()

        def slow_transcribe(*args, **kwargs):
            self.release.wait(5)
            return fake_transcribe(*args, **kwargs)

        for patcher in (patch.object(server, "PUBLIC", True), patch.object(server, "COOLDOWN", 60),
                        patch.dict(server.finished, clear=True),
                        patch.object(server.engine, "transcribe", side_effect=slow_transcribe),
                        patch.object(server.AgentSettings, "load", return_value=object())):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(lambda: [server.discard(job_id) for job_id in list(server.jobs)])
        self.addCleanup(self.release.set)

    def post(self, address="203.0.113.5"):
        return self.client.post("/api/jobs", data={"media": (io.BytesIO(b"fake media"), "clip.mp4")},
                                content_type="multipart/form-data", environ_base={"REMOTE_ADDR": address})

    def test_page_hides_the_agent_and_states_the_limits(self):
        page = self.client.get("/").get_data(as_text=True)
        self.assertIn('class="public"', page)
        self.assertIn("not sent to any AI service", page)

    def test_search_engines_get_one_address_and_a_readable_summary(self):
        with patch.object(server, "SITE_URL", "https://front.example"):
            page = self.client.get("/", base_url="https://203-0-113-5.sslip.io").get_data(as_text=True)
            self.assertIn('<link rel="canonical" href="https://front.example/">', page)
            self.assertIn('"@type": "WebApplication"', page)
            self.assertIn("How accurate it is", page)
            self.assertNotIn("google-site-verification", page)
            with patch.object(server, "GOOGLE_VERIFICATION", "abc123"):
                self.assertIn('<meta name="google-site-verification" content="abc123">', self.client.get("/").get_data(as_text=True))
            data = json.loads(page.split('<script type="application/ld+json">')[1].split("</script>")[0])
            self.assertEqual(data["@graph"][0]["url"], "https://front.example/")
            robots = self.client.get("/robots.txt").get_data(as_text=True)
            self.assertIn("Disallow: /api/", robots)
            self.assertIn("Sitemap: https://front.example/sitemap.xml", robots)
            self.assertIn("<loc>https://front.example/</loc>", self.client.get("/sitemap.xml").get_data(as_text=True))
            summary = self.client.get("/llms.txt")
            self.assertEqual(summary.mimetype, "text/markdown")
            self.assertIn("# Video Transcript Studio", summary.get_data(as_text=True))
        self.assertEqual(self.client.get("/assets/social.png").status_code, 200)

    def test_agent_is_off_even_when_configured(self):
        job_id = self.post().json["id"]
        self.assertFalse(self.client.get(f"/api/jobs/{job_id}").json["agent"])
        self.release.set()
        deadline = time.monotonic() + 5
        while self.client.get(f"/api/jobs/{job_id}").json["state"] != "done" and time.monotonic() < deadline:
            time.sleep(0.02)
        response = self.client.post(f"/api/jobs/{job_id}/chat", json={"message": "Summarise this"})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}/chat").status_code, 404)
        self.assertEqual(self.client.post(f"/api/jobs/{job_id}/chat/approvals/x", json={"allow": True}).status_code, 404)
        with self.client.get(f"/api/jobs/{job_id}/export/srt") as export:
            self.assertEqual(export.status_code, 200)

    def test_next_upload_waits_a_minute_after_a_transcript(self):
        job_id = self.post().json["id"]
        self.release.set()
        deadline = time.monotonic() + 5
        while self.client.get(f"/api/jobs/{job_id}").json["state"] != "done" and time.monotonic() < deadline:
            time.sleep(0.02)
        again = self.post()
        self.assertEqual(again.status_code, 429)
        self.assertTrue(50 < again.json["retry_after"] <= 61)
        self.assertEqual(again.headers["Retry-After"], str(again.json["retry_after"]))
        self.assertIn("next recording in", again.json["error"])
        self.assertEqual(self.post("198.51.100.7").status_code, 202)  # other visitors are not held up
        server.finished["203.0.113.5"] -= 61  # a minute later
        self.assertEqual(self.post().status_code, 202)

    def test_one_recording_at_a_time_per_visitor_with_a_queue_position(self):
        first = self.post().json["id"]
        self.assertEqual(self.post().status_code, 429)
        second = self.post("198.51.100.7").json["id"]
        deadline = time.monotonic() + 5
        while self.client.get(f"/api/jobs/{first}").json["state"] != "running" and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(self.client.get(f"/api/jobs/{second}").json["stage"],
                         "Waiting for 1 recording ahead of yours")
