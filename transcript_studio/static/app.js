"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  job: null, transcript: null, revision: -1, agent: false, chatItems: new Map(), chatBusy: false,
  player: null, clipStart: 0, clipEnd: 0, activeSegment: null, activeWord: null, wordNodes: [],
  editing: false, polling: null, chatTimer: null, waitTimer: null,
  translate: false, languageNames: {}, translating: null,
};

function clock(seconds) {
  const total = Math.max(0, Math.floor(seconds || 0));
  const h = Math.floor(total / 3600), m = Math.floor((total % 3600) / 60), s = total % 60;
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}` : `${m}:${String(s).padStart(2, "0")}`;
}

function parseClock(text) {
  const parts = text.split(":").map(Number);
  return parts.reduce((total, part) => total * 60 + part, 0);
}

// The server's address when this page is served from another one (a front door); empty on the server itself.
const API = document.body.dataset.api || "";

async function api(path, options = {}) {
  const init = { ...options };
  if (init.json !== undefined) {
    init.method = init.method || "POST";
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(init.json);
    delete init.json;
  }
  const response = await fetch(path, init);
  const data = response.status === 204 ? {} : await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status}).`);
  return data;
}

function flash(message) {
  const toast = document.createElement("div");
  toast.className = "toast";
  toast.textContent = message;
  document.body.append(toast);
  setTimeout(() => toast.remove(), 4000);
}

// ---------- upload ----------
const mediaInput = $("media");
mediaInput.addEventListener("change", () => {
  const file = mediaInput.files[0];
  $("drop-label").textContent = file ? file.name : "Drop a file here or browse";
  $("start").disabled = !file;
});
for (const type of ["dragenter", "dragover"]) {
  $("drop").addEventListener(type, (event) => { event.preventDefault(); $("drop").classList.add("over"); });
}
for (const type of ["dragleave", "drop"]) {
  $("drop").addEventListener(type, () => $("drop").classList.remove("over"));
}
$("drop").addEventListener("drop", (event) => {
  event.preventDefault();
  if (event.dataTransfer.files.length) {
    mediaInput.files = event.dataTransfer.files;
    mediaInput.dispatchEvent(new Event("change"));
  }
});

$("upload-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const file = mediaInput.files[0];
  if (!file) return;
  $("upload-error").textContent = "";
  const form = new FormData();
  form.append("media", file);
  form.append("language", $("language") ? $("language").value : "");
  form.append("speakers", $("speakers").checked ? "1" : "0");
  $("upload-form").hidden = true;
  $("progress").hidden = false;
  const request = new XMLHttpRequest();
  state.upload = request;
  request.upload.onprogress = (progress) => {
    if (progress.lengthComputable) showProgress(progress.loaded / progress.total * 0.1, `Uploading ${Math.round(progress.loaded / progress.total * 100)}%`);
  };
  request.onload = () => {
    state.upload = null;
    const data = JSON.parse(request.responseText || "{}");
    if (request.status === 429 && data.retry_after) return waitToUpload(data.retry_after);
    if (request.status !== 202) return uploadFailed(data.error || "Upload failed.");
    state.job = data.id;
    state.mediaFile = file;
    pollJob();
  };
  request.onerror = () => uploadFailed("The upload was interrupted.");
  request.open("POST", API + "/api/jobs");
  request.send(form);
});

function showProgress(fraction, label) {
  $("progress-fill").style.width = `${Math.round(fraction * 100)}%`;
  $("progress-label").textContent = label;
}

// After a transcript, a visitor on a public site waits a little before the next upload; count it down.
function waitToUpload(seconds) {
  const until = Date.now() + seconds * 1000;
  clearTimeout(state.waitTimer);
  const tick = () => {
    const left = Math.ceil((until - Date.now()) / 1000);
    if (left <= 0) return uploadFailed("You can upload your next recording now.");
    uploadFailed(`You can upload your next recording in ${left} second${left === 1 ? "" : "s"}.`);
    state.waitTimer = setTimeout(tick, 1000);
  };
  tick();
}

function uploadFailed(message) {
  $("progress").hidden = true;
  $("upload-form").hidden = false;
  $("upload-error").textContent = message;
}

$("cancel").addEventListener("click", () => {
  if (state.upload) state.upload.abort();
  clearTimeout(state.polling);
  // Return to the form at once; the server stops the job at its next step.
  if (state.job) api(`${API}/api/jobs/${state.job}`, { method: "DELETE" }).catch(() => {});
  state.job = null;
  uploadFailed("");
});

async function pollJob() {
  const job = state.job;
  try {
    const data = await api(`${API}/api/jobs/${job}`);
    if (state.job !== job) return;  // cancelled while this check was on its way
    if (data.state === "failed") return uploadFailed(data.error);
    if (data.state !== "done") {
      showProgress(0.1 + data.progress * 0.9, data.stage + "…");
      state.polling = setTimeout(pollJob, 1000);
      return;
    }
    state.agent = data.agent;
    state.translate = data.translate;
    openWorkspace(data.transcript);
  } catch (error) {
    if (state.job === job) uploadFailed(error.message);
  }
}

// ---------- workspace ----------
function openWorkspace(transcript) {
  $("upload-view").hidden = true;
  $("workspace").hidden = false;
  $("bar-actions").hidden = false;
  $("file-name").textContent = transcript.name;
  $("agent-missing").hidden = state.agent;
  $("chat-input").disabled = $("chat-send").disabled = !state.agent;
  const video = transcript.has_video;
  state.player = video ? $("video") : $("audio");
  state.player.hidden = false;
  state.player.src = `${API}/api/jobs/${state.job}/media`;
  state.player.addEventListener("play", tick);
  state.player.addEventListener("seeked", () => highlight(true));
  applyTranscript(transcript);
  setupTranslate();
}

function applyTranscript(transcript) {
  state.transcript = transcript;
  state.revision = transcript.revision;
  renderSpeakers();
  renderSegments();
  renderSummary();
  renderChapters();
  renderClips();
  renderTracks();
  renderStats();
  $("undo").disabled = !transcript.undo;
  $("undo").title = transcript.undo ? `Undo: ${transcript.undo}` : "Nothing to undo";
}

async function refreshTranscript() {
  const data = await api(`${API}/api/jobs/${state.job}?since=${state.revision}`);
  if (data.transcript && !state.editing) applyTranscript(data.transcript);
}

const SPEAKER_COLORS = 8;
function speakerIndex(key) {
  return Object.keys(state.transcript.speakers).indexOf(key) % SPEAKER_COLORS;
}

function renderSpeakers() {
  const list = $("speakers-list");
  list.replaceChildren();
  for (const [key, name] of Object.entries(state.transcript.speakers)) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `speaker-chip c${speakerIndex(key)}`;
    chip.textContent = name;
    chip.title = "Rename speaker (give another speaker's name to merge the two)";
    chip.addEventListener("click", async () => {
      const next = prompt(`Rename ${name}. To merge, type another speaker's name.`, name);
      if (!next || next.trim() === name) return;
      try {
        applyTranscript((await api(`${API}/api/jobs/${state.job}/speakers/${key}`, { json: { name: next } })).transcript);
      } catch (error) { flash(error.message); }
    });
    list.append(chip);
  }
}

function renderStats() {
  const stats = [];
  const t = state.transcript;
  const words = t.segments.reduce((total, segment) => total + (segment.kind === "speech" ? segment.text.split(/\s+/).length : 0), 0);
  stats.push(clock(t.duration), `${words.toLocaleString()} words`);
  if (t.languages.length) stats.push(t.languages.join(", "));
  $("stats").textContent = stats.join(" · ");
}

function renderSegments() {
  const list = $("segments");
  const template = $("segment-template");
  const speakers = Object.entries(state.transcript.speakers);
  const query = $("search").value.trim().toLowerCase();
  list.replaceChildren();
  state.wordNodes = [];
  for (const segment of state.transcript.segments) {
    const node = template.content.firstElementChild.cloneNode(true);
    node.dataset.id = segment.id;
    node.classList.toggle("event", segment.kind === "event");
    node.classList.toggle("edited", segment.edited);
    const time = node.querySelector(".time");
    time.textContent = clock(segment.start);
    time.addEventListener("click", () => seek(segment.start));
    const select = node.querySelector(".speaker-select");
    if (segment.kind === "speech" && speakers.length) {
      for (const [key, name] of speakers) select.add(new Option(name, key, false, key === segment.speaker));
      select.className = `speaker-select c${speakerIndex(segment.speaker)}`;
      select.addEventListener("change", () => updateSegment(segment.id, { speaker: select.value }));
    } else {
      select.remove();
    }
    const text = node.querySelector(".segment-text");
    if (segment.kind === "speech" && segment.words.length) {
      segment.words.forEach((word, index) => {
        const span = document.createElement("span");
        span.textContent = word.text;
        span.dataset.start = word.start;
        span.addEventListener("click", () => { if (!state.editing) seek(word.start); });
        text.append(span, index < segment.words.length - 1 ? " " : "");
        state.wordNodes.push({ start: word.start, end: word.end, node: span, segment: node });
      });
    } else {
      text.textContent = segment.text;
    }
    if (segment.kind === "speech") {
      text.title = "Double-click to edit";
      text.addEventListener("dblclick", () => editSegment(segment, text));
    }
    const shown = $("show-track").value;
    const translated = shown && shown !== "original" ? state.transcript.translations[shown]?.[segment.id] : "";
    if (translated) {
      const line = node.querySelector(".segment-translation");
      line.textContent = translated;
      line.hidden = false;
    }
    if (query && !segment.text.toLowerCase().includes(query) && !(translated || "").toLowerCase().includes(query)) node.hidden = true;
    list.append(node);
  }
  highlight(true);
}

function editSegment(segment, element) {
  if (state.editing) return;
  state.editing = true;
  element.textContent = segment.text;
  element.contentEditable = "true";
  element.classList.add("editing");
  element.focus();
  const finish = async (save) => {
    element.removeEventListener("blur", onBlur);
    element.removeEventListener("keydown", onKey);
    element.contentEditable = "false";
    element.classList.remove("editing");
    state.editing = false;
    const value = element.textContent.trim();
    if (save && value && value !== segment.text) await updateSegment(segment.id, { text: value });
    else renderSegments();
  };
  const onBlur = () => finish(true);
  const onKey = (event) => {
    if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); element.blur(); }
    if (event.key === "Escape") { element.removeEventListener("blur", onBlur); finish(false); }
  };
  element.addEventListener("blur", onBlur);
  element.addEventListener("keydown", onKey);
}

async function updateSegment(id, change) {
  try {
    applyTranscript((await api(`${API}/api/jobs/${state.job}/segments/${id}`, { json: change })).transcript);
  } catch (error) {
    flash(error.message);
    renderSegments();
  }
}

$("search").addEventListener("input", () => {
  const query = $("search").value.trim().toLowerCase();
  for (const node of $("segments").children) {
    const segment = state.transcript.segments[Number(node.dataset.id) - 1];
    const translated = node.querySelector(".segment-translation");
    const extra = translated && !translated.hidden ? translated.textContent.toLowerCase() : "";
    node.hidden = Boolean(query) && !segment.text.toLowerCase().includes(query) && !extra.includes(query);
  }
});

function renderSummary() {
  $("summary-card").hidden = !state.transcript.summary;
  renderRich($("summary"), state.transcript.summary || "");
}

function renderChapters() {
  const list = $("chapters");
  list.replaceChildren();
  $("chapters-card").hidden = !state.transcript.chapters.length;
  for (const chapter of state.transcript.chapters) {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    const time = document.createElement("span");
    time.className = "chapter-time";
    time.textContent = clock(chapter.start);
    button.append(time, document.createTextNode(chapter.title));
    button.addEventListener("click", () => seek(chapter.start));
    item.append(button);
    list.append(item);
  }
}

function renderClips() {
  const list = $("clips");
  list.replaceChildren();
  for (const clip of state.transcript.clips) {
    const item = document.createElement("li");
    const play = document.createElement("button");
    play.type = "button";
    play.className = "link";
    play.textContent = `${clip.title} (${clock(clip.start)}–${clock(clip.end)})`;
    play.addEventListener("click", () => seek(clip.start));
    const download = document.createElement("a");
    download.href = `${API}/api/jobs/${state.job}/clips/${clip.id}`;
    download.textContent = "Download";
    download.className = "button small";
    item.append(play, download);
    list.append(item);
  }
  $("clip-hint").hidden = state.transcript.clips.length > 0;
}

function languageName(code) { return state.languageNames[code] || code; }

function renderTracks() {
  const languages = Object.keys(state.transcript.translations);
  for (const [id, prefix] of [["export-track", "Translation: "], ["show-track", ""]]) {
    const select = $(id);
    const current = select.value;
    select.replaceChildren(new Option(id === "show-track" ? "Original only" : "Original", "original"));
    for (const language of languages) select.add(new Option(prefix + languageName(language), language));
    if ([...select.options].some((option) => option.value === current)) select.value = current;
  }
  $("show-track-label").hidden = languages.length === 0;
}

// ---------- free translation on the server ----------
async function setupTranslate() {
  $("translate-card").hidden = !state.translate;
  if (!state.translate) return;
  try {
    const data = await api(`${API}/api/translation/languages`);
    const select = $("translate-language");
    select.replaceChildren();
    for (const language of data.languages) {
      state.languageNames[language.code] = language.name;
      select.add(new Option(language.name, language.code));
    }
    const spoken = state.transcript.languages[0] || "en";
    select.value = spoken === "en" ? "es" : "en";
    renderTracks();
    if (!state.languageNames[spoken]) {
      $("translate-start").disabled = true;
      translateStatus("The free translator does not know this recording's language yet, so it cannot translate it.");
    }
  } catch (error) {
    $("translate-card").hidden = true;
  }
}

function translateStatus(text) { $("translate-status").textContent = text; }

async function pollTranslation() {
  const job = state.job;
  try {
    const data = await api(`${API}/api/jobs/${job}?since=${state.revision}`);
    if (state.job !== job) return;
    const task = data.translation;
    if (task && (task.state === "queued" || task.state === "running")) {
      translateStatus(task.state === "queued" ? `Waiting to translate into ${task.name}…`
        : `Translating into ${task.name}… ${Math.round(task.progress * 100)}%`);
      state.translating = setTimeout(pollTranslation, 1000);
      return;
    }
    state.translating = null;
    $("translate-start").disabled = false;
    if (!task || task.state === "failed") {
      translateStatus(task ? task.error : "The translation stopped.");
      return;
    }
    if (data.transcript && !state.editing) applyTranscript(data.transcript);
    $("show-track").value = task.language;
    renderSegments();
    translateStatus(`${task.name} is ready. It is shown under each line, and you can download it under Export, Track.`);
  } catch (error) {
    state.translating = null;
    $("translate-start").disabled = false;
    translateStatus(error.message);
  }
}

$("translate-start").addEventListener("click", async () => {
  if (state.translating) return;
  $("translate-start").disabled = true;
  try {
    const task = await api(`${API}/api/jobs/${state.job}/translations`, { json: { language: $("translate-language").value } });
    translateStatus(`Waiting to translate into ${task.name}…`);
    state.translating = setTimeout(pollTranslation, 1000);
  } catch (error) {
    $("translate-start").disabled = false;
    translateStatus(error.message);
  }
});

$("show-track").addEventListener("change", renderSegments);

$("export-download").addEventListener("click", () => {
  const params = new URLSearchParams({
    track: $("export-track").value,
    speakers: $("export-speakers").checked ? "1" : "0",
    events: $("export-events").checked ? "1" : "0",
  });
  window.location.href = `${API}/api/jobs/${state.job}/export/${$("export-format").value}?${params}`;
  $("export-menu").open = false;
});

$("undo").addEventListener("click", async () => {
  try {
    const data = await api(`${API}/api/jobs/${state.job}/undo`, { json: {} });
    applyTranscript(data.transcript);
    flash(`Undid: ${data.undone}`);
  } catch (error) { flash(error.message); }
});

$("new-recording").addEventListener("click", async () => {
  if (!confirm("Start over with a new recording? This transcript and chat will be discarded.")) return;
  await api(`${API}/api/jobs/${state.job}`, { method: "DELETE" }).catch(() => {});
  window.location.reload();
});

// ---------- playback ----------
function seek(seconds) {
  if (!state.player) return;
  state.player.currentTime = seconds;
  state.player.play().catch(() => {});
}

function tick() {
  highlight(false);
  if (state.player && !state.player.paused) requestAnimationFrame(tick);
}

function highlight(scroll) {
  if (!state.player || !state.transcript) return;
  const now = state.player.currentTime;
  const words = state.wordNodes;
  let low = 0, high = words.length - 1, found = -1;
  while (low <= high) {
    const middle = (low + high) >> 1;
    if (words[middle].start <= now) { found = middle; low = middle + 1; } else high = middle - 1;
  }
  const word = found >= 0 && now < words[found].end + 0.6 ? words[found] : null;
  if (word?.node !== state.activeWord) {
    state.activeWord?.classList.remove("active");
    word?.node.classList.add("active");
    state.activeWord = word?.node || null;
  }
  const segment = word?.segment || null;
  if (segment !== state.activeSegment) {
    state.activeSegment?.classList.remove("current");
    segment?.classList.add("current");
    state.activeSegment = segment;
    if (segment && !state.editing) {
      const box = $("segments").getBoundingClientRect(), rect = segment.getBoundingClientRect();
      if (scroll || rect.top < box.top || rect.bottom > box.bottom) segment.scrollIntoView({ block: "center", behavior: scroll ? "auto" : "smooth" });
    }
  }
  const cue = state.transcript.segments.find((item) => item.start <= now && now < item.end + 0.3);
  $("live-caption").textContent = cue ? cue.text : "";
}

$("clip-start").addEventListener("click", () => { state.clipStart = state.player.currentTime; showClipRange(); });
$("clip-end").addEventListener("click", () => { state.clipEnd = state.player.currentTime; showClipRange(); });
function showClipRange() { $("clip-range").textContent = `${clock(state.clipStart)} – ${clock(state.clipEnd)}`; }
$("clip-make").addEventListener("click", async () => {
  const title = prompt("Clip title", "Clip");
  if (title === null) return;
  $("clip-make").disabled = true;
  try {
    applyTranscript((await api(`${API}/api/jobs/${state.job}/clips`, { json: { start: state.clipStart, end: state.clipEnd, title } })).transcript);
  } catch (error) { flash(error.message); }
  $("clip-make").disabled = false;
});

// ---------- rich text (safe: builds DOM nodes, never parses HTML) ----------
function inline(parent, text) {
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`|\b\d{1,2}:\d{2}(?::\d{2})?\b|#\d+\b)/g;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    if (match.index > last) parent.append(text.slice(last, match.index));
    const token = match[0];
    if (token.startsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      parent.append(strong);
    } else if (token.startsWith("`")) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      parent.append(code);
    } else {
      const link = document.createElement("button");
      link.type = "button";
      link.className = "seek";
      link.textContent = token;
      const segment = token.startsWith("#") ? state.transcript?.segments[Number(token.slice(1)) - 1] : null;
      const target = token.startsWith("#") ? segment?.start : parseClock(token);
      if (target === undefined || target > (state.transcript?.duration ?? 0) + 1) { parent.append(token); last = match.index + token.length; continue; }
      link.addEventListener("click", () => seek(target));
      parent.append(link);
    }
    last = match.index + token.length;
  }
  if (last < text.length) parent.append(text.slice(last));
}

function renderRich(container, text) {
  container.replaceChildren();
  let list = null;
  for (const raw of text.split("\n")) {
    const line = raw.trimEnd();
    const bullet = line.match(/^\s*(?:[-*•]|\d+[.)])\s+(.*)$/);
    if (bullet) {
      if (!list) { list = document.createElement(/^\s*\d/.test(line) ? "ol" : "ul"); container.append(list); }
      const item = document.createElement("li");
      inline(item, bullet[1]);
      list.append(item);
      continue;
    }
    list = null;
    if (!line.trim()) continue;
    const heading = line.match(/^#{1,4}\s+(.*)$/);
    const block = document.createElement(heading ? "h3" : "p");
    inline(block, heading ? heading[1] : line);
    container.append(block);
  }
}

// ---------- agent chat ----------
const TOOL_LABELS = {
  get_overview: "Read the overview", read_transcript: "Read the transcript", search_transcript: "Searched",
  edit_segments: "Edit text", rename_speaker: "Rename speaker", assign_speaker: "Change speaker",
  set_chapters: "Write chapters", set_summary: "Write summary", add_translation: "Translate",
  create_clip: "Cut clip",
};

function describeCall(item) {
  const input = item.input || {};
  if (item.name === "search_transcript") return `Searched for “${input.query}”`;
  if (item.name === "edit_segments") return `Edit ${input.edits?.length || 0} segment(s): ${input.reason || ""}`;
  if (item.name === "rename_speaker") return `Rename ${state.transcript.speakers[input.speaker_id] || input.speaker_id} to ${input.name}`;
  if (item.name === "add_translation") return `Translate ${input.lines?.length || 0} segments to ${input.language}`;
  if (item.name === "create_clip") return `Cut “${input.title}” (${clock(input.start_seconds)}–${clock(input.end_seconds)})`;
  if (item.name === "set_chapters") return `Write ${input.chapters?.length || 0} chapters`;
  return TOOL_LABELS[item.name] || item.name;
}

function renderChatItem(item) {
  let node = document.querySelector(`[data-chat="${item.id}"]`);
  const fresh = !node;
  if (fresh) {
    node = document.createElement("div");
    node.dataset.chat = item.id;
  }
  node.className = `chat-item ${item.kind}`;
  node.replaceChildren();
  if (item.kind === "user") node.textContent = item.text;
  else if (item.kind === "agent") renderRich(node, item.text);
  else if (item.kind === "tool") {
    node.classList.add(item.status);
    const line = document.createElement("div");
    line.className = "tool-line";
    const dot = document.createElement("span");
    dot.className = "dot";
    const label = document.createElement("span");
    label.textContent = item.status === "done" && item.note ? item.note : describeCall(item);
    line.append(dot, label);
    node.append(line);
    if (item.status === "approval") {
      const text = document.createElement("p");
      text.textContent = "The agent wants to make this change.";
      const actions = document.createElement("div");
      actions.className = "approval-actions";
      for (const [title, allow] of [["Allow", true], ["Decline", false]]) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = allow ? "small" : "ghost small";
        button.textContent = title;
        button.addEventListener("click", async () => {
          actions.querySelectorAll("button").forEach((b) => (b.disabled = true));
          await api(`${API}/api/jobs/${state.job}/chat/approvals/${item.call_id}`, { json: { allow } }).catch((error) => flash(error.message));
          pollChat();
        });
        actions.append(button);
      }
      const details = document.createElement("pre");
      details.textContent = previewInput(item);
      node.append(text, details, actions);
    } else if (item.status === "error" || item.status === "denied") {
      const note = document.createElement("p");
      note.className = "tool-note";
      note.textContent = item.note || "";
      node.append(note);
    }
  } else {
    node.textContent = item.text;
  }
  if (fresh) $("chat-log").append(node);
  return fresh;
}

function previewInput(item) {
  const input = item.input || {};
  if (item.name === "edit_segments") {
    return (input.edits || []).slice(0, 12).map((edit) => {
      const before = state.transcript.segments[edit.segment_id - 1]?.text || "";
      return `#${edit.segment_id}\n− ${before}\n+ ${edit.text}`;
    }).join("\n\n") + ((input.edits || []).length > 12 ? `\n\n…and ${input.edits.length - 12} more` : "");
  }
  if (item.name === "set_summary") return input.summary || "";
  if (item.name === "set_chapters") return (input.chapters || []).map((c) => `${clock(c.start_seconds)}  ${c.title}`).join("\n");
  if (item.name === "add_translation") return (input.lines || []).slice(0, 8).map((l) => `#${l.segment_id}  ${l.text}`).join("\n");
  return JSON.stringify(input, null, 2);
}

async function pollChat() {
  clearTimeout(state.chatTimer);
  try {
    const data = await api(`${API}/api/jobs/${state.job}/chat`);
    applyChat(data);
  } catch (error) {
    flash(error.message);
  }
}

function applyChat(data) {
  let added = false;
  for (const item of data.items) {
    const known = state.chatItems.get(item.id);
    if (!known || known.version !== item.version || known.status !== item.status) {
      added = renderChatItem(item) || added;
      state.chatItems.set(item.id, item);
    }
  }
  $("chat-empty").hidden = data.items.length > 0;
  state.chatBusy = data.busy;
  $("chat-stop").hidden = !data.busy;
  $("chat-send").disabled = data.busy || !state.agent;
  $("chat-log").classList.toggle("thinking", data.busy);
  if (added) $("chat-log").scrollTop = $("chat-log").scrollHeight;
  if (data.revision !== state.revision) refreshTranscript().catch(() => {});
  if (data.busy) state.chatTimer = setTimeout(pollChat, 1200);
}

async function sendChat(message) {
  if (!message.trim() || state.chatBusy) return;
  $("chat-input").value = "";
  try {
    applyChat(await api(`${API}/api/jobs/${state.job}/chat`, { json: { message } }));
  } catch (error) {
    flash(error.message);
    $("chat-input").value = message;
  }
}

$("chat-form").addEventListener("submit", (event) => { event.preventDefault(); sendChat($("chat-input").value); });
$("chat-input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); sendChat($("chat-input").value); }
});
for (const chip of document.querySelectorAll(".suggestions .chip")) {
  chip.addEventListener("click", () => { if (state.agent) sendChat(chip.textContent); });
}
$("chat-stop").addEventListener("click", () => api(`${API}/api/jobs/${state.job}/chat/stop`, { json: {} }).catch(() => {}));
