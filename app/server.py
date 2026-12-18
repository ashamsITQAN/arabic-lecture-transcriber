# -*- coding: utf-8 -*-
"""Arabic lecture transcriber: local web UI around faster-whisper large-v3.

Made by Ahmad Shams (صنعة أحمد شمس) - itcmahmad@gmail.com

Runs entirely from its own folder: portable Python in ../python, the model in
../models/large-v3, the interface in index.html next to this file.

Recognition runs in a child process so that pause (suspend the process) and
cancel (kill it) take effect at once instead of after the current window.

Optional speaker diarization (pyannote/speaker-diarization-3.1) runs in the same
child process after transcription. Its libraries are installed only when the
user enables the feature, and it needs a Hugging Face token (HF_TOKEN in the
environment or in a .env file next to Start.bat).
"""
import base64
import bisect
import ctypes
import gc
import importlib
import importlib.util
import json
import multiprocessing
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
MODEL_DIR = ROOT / "models" / "large-v3"
SITE = ROOT / "python" / "Lib" / "site-packages"
APP_ID = "arabic-transcriber"
FIRST_PORT = int(os.environ.get("TRANSCRIBER_PORT") or 8765)
DIAR_MODEL = "pyannote/speaker-diarization-3.1"

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# Hugging Face downloads (only the pyannote models) stay inside the program folder.
os.environ["HF_HOME"] = str(ROOT / "models" / "hf-cache")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"

# Make the NVIDIA DLLs that ship inside the folder findable before ctranslate2 loads.
for _sub in ("cublas", "cudnn", "cuda_nvrtc"):
    _d = SITE / "nvidia" / _sub / "bin"
    if _d.is_dir():
        os.environ["PATH"] = str(_d) + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(str(_d))
        except Exception:
            pass

import ctranslate2  # noqa: E402

SR = 16000
MEDIA_EXTS = {
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".flac", ".wma", ".amr", ".aiff", ".aif",
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv", ".flv", ".3gp", ".m4v", ".mpg", ".mpeg", ".ts", ".mts",
}
CREATE_NO_WINDOW = 0x08000000

# Share of the progress bar given to each pyannote step (they run in this order).
DIAR_STEPS = [("loading", 0.05), ("segmentation", 0.30), ("speaker_counting", 0.05),
              ("embeddings", 0.55), ("discrete_diarization", 0.05)]
TRANSCRIBE_SHARE = 0.8  # with diarization on: 80% transcription, 20% diarization


def hf_token():
    """HF_TOKEN from the environment, else from .env next to Start.bat. Never logged."""
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    for name in (".env", ".env.txt"):  # .env.txt: Notepad's habit of adding .txt
        f = ROOT / name
        if not f.is_file():
            continue
        try:
            from dotenv import dotenv_values
            tok = (dotenv_values(f, encoding="utf-8-sig").get("HF_TOKEN") or "").strip()
        except ImportError:
            for line in f.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                key, sep, val = line.partition("=")
                if sep and key.strip().removeprefix("export ").strip() == "HF_TOKEN":
                    tok = val.strip().strip('"').strip("'")
        if not tok:  # a file holding just the bare key (hf_...) is accepted too
            lines = [x.strip() for x in f.read_text(encoding="utf-8-sig", errors="replace").splitlines()
                     if x.strip()]
            if len(lines) == 1 and lines[0].startswith("hf_") and "=" not in lines[0]:
                tok = lines[0]
        if tok:
            return tok
    return ""


def diarization_installed():
    importlib.invalidate_caches()
    try:
        return (importlib.util.find_spec("torch") is not None
                and importlib.util.find_spec("pyannote.audio") is not None)
    except Exception:
        return False


# =====================================================================
# Child process: holds the models and does the recognition.
# =====================================================================
_DIAR = {"pipe": None, "device": None}


def _diarize(model, device, audio, cfg, resp_q):
    """Run pyannote on the decoded audio. Returns [(start, end, raw_label), ...]."""
    import numpy as np  # noqa: F401
    if device == "cuda":
        # Free the graphics card for pyannote: Whisper waits in normal memory.
        model.model.unload_model(to_cpu=True)
        gc.collect()
    resp_q.put(("dstep", "loading", 0, 1))
    try:
        import torch
        # Measured on an RTX 3070 Laptop: cuDNN made the speaker-embedding step ~6x slower
        # (38 s vs 6 s for 86 s of audio). Whisper uses CTranslate2, so it is not affected.
        torch.backends.cudnn.enabled = False
        try:
            from pyannote.audio.telemetry import set_telemetry_metrics
            set_telemetry_metrics(False)
        except Exception:
            pass
        from pyannote.audio import Pipeline

        want = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        if _DIAR["pipe"] is None or _DIAR["device"] != want:
            try:
                pipe = Pipeline.from_pretrained(DIAR_MODEL, token=cfg["token"])
            except Exception as e:
                text = f"{type(e).__name__}: {e}"
                gated = re.search(r"Access to model (\S+) is restricted", text)
                if gated:
                    repo = gated.group(1).rstrip(".")
                    raise RuntimeError(
                        f"يلزم قبول شروط النموذج {repo} على Hugging Face بنفس الحساب الذي أنشأت منه المفتاح: "
                        f"افتح https://huggingface.co/{repo} واضغط زر الموافقة، ثم أعد المحاولة.")
                if "401" in text or "Unauthorized" in text or "Invalid credentials" in text:
                    raise RuntimeError("مفتاح Hugging Face (HF_TOKEN) غير صحيح أو منتهي. أنشئ مفتاحاً جديداً من نوع Read.")
                if any(k in text for k in ("403", "Gated", "gated")):
                    raise RuntimeError(
                        "رفض Hugging Face الوصول إلى نماذج تمييز المتحدثين. تأكد من قبول شروط النماذج "
                        "pyannote/speaker-diarization-3.1 وpyannote/segmentation-3.0 "
                        "وpyannote/speaker-diarization-community-1 بنفس الحساب.")
                if any(k in text for k in ("Connection", "connect", "resolve", "Timeout", "offline")):
                    raise RuntimeError("تعذّر الاتصال بـ Hugging Face لتنزيل نماذج تمييز المتحدثين أول مرة. تحقق من الإنترنت.")
                raise
            if pipe is None:
                raise RuntimeError("لم يُحمَّل نموذج تمييز المتحدثين. تأكد من قبول شروط النموذجين على Hugging Face.")
            pipe.to(torch.device(want))
            _DIAR["pipe"], _DIAR["device"] = pipe, want
        resp_q.put(("dstep", "loading", 1, 1))

        def hook(step_name, *args, **kwargs):
            resp_q.put(("dstep", str(step_name), kwargs.get("completed") or 0, kwargs.get("total") or 0))

        n = cfg["speakers"]
        waveform = torch.from_numpy(audio).unsqueeze(0)  # (channel, time) float32, in memory: no FFmpeg needed
        out = _DIAR["pipe"]({"waveform": waveform, "sample_rate": SR}, min_speakers=n, max_speakers=n, hook=hook)
        ann = getattr(out, "exclusive_speaker_diarization", None)  # no overlaps: best for transcripts
        if ann is None:
            ann = getattr(out, "speaker_diarization", None)
        if ann is None:
            ann = out
        return [(float(t.start), float(t.end), str(spk)) for t, _, spk in ann.itertracks(yield_label=True)]
    finally:
        if device == "cuda":
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            model.model.load_model()


def worker_main(req_q, resp_q):
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio
    import numpy as np

    model, device = None, None
    while True:
        msg = req_q.get()
        kind = msg[0]
        if kind == "load":
            _, want, cpu_threads, cuda_count = msg
            model, device, note = None, None, ""
            if want in ("auto", "cuda"):
                if cuda_count == 0:
                    if want == "cuda":
                        resp_q.put(("load_error", "لا يوجد كرت شاشة NVIDIA متاح. اختر «تلقائي» أو «المعالج فقط»."))
                        continue
                    note = "لم يُعثر على كرت شاشة NVIDIA، فاستُخدم المعالج."
                else:
                    try:
                        print("Loading large-v3 on GPU (float16)...", flush=True)
                        model = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="float16")
                        warm = np.random.RandomState(0).randn(SR).astype("float32") * 0.01
                        segs, _ = model.transcribe(warm, language="ar", beam_size=1, vad_filter=False,
                                                   without_timestamps=True)
                        list(segs)  # runs the encoder: proves cuBLAS / cuDNN really work
                        device = "cuda"
                    except Exception as e:
                        model = None
                        gc.collect()
                        print("GPU failed: " + repr(e), flush=True)
                        if want == "cuda":
                            resp_q.put(("load_error", "تعذّر التشغيل على كرت الشاشة: " + str(e)))
                            continue
                        note = "تعذّر التشغيل على كرت الشاشة، فاستُخدم المعالج. السبب: " + str(e)[:200]
            if model is None:
                try:
                    print(f"Loading large-v3 on CPU (int8, {cpu_threads} threads)...", flush=True)
                    model = WhisperModel(str(MODEL_DIR), device="cpu", compute_type="int8",
                                         cpu_threads=cpu_threads)
                    device = "cpu"
                except Exception as e:
                    resp_q.put(("load_error", "تعذّر تحميل النموذج: " + str(e)))
                    continue
            resp_q.put(("loaded", device, note))

        elif kind == "run":
            _, path, lang, diar = msg
            audio = None
            try:
                with open(path, "rb") as fh:  # file object: safe with Arabic paths
                    audio = decode_audio(fh, sampling_rate=SR)
                duration = len(audio) / SR
                resp_q.put(("duration", duration))
                if duration < 0.5:
                    raise RuntimeError("لا يحتوي الملف على صوت يمكن قراءته")
                segments, info = model.transcribe(
                    audio,
                    language=lang,
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 500},
                    condition_on_previous_text=False,
                    word_timestamps=bool(diar),  # speakers are assigned word by word
                )
                resp_q.put(("stage", "transcribing"))
                for seg in segments:
                    words = None
                    if diar:
                        words = [(float(w.start), float(w.end), w.word) for w in (seg.words or [])]
                    resp_q.put(("seg", seg.start, seg.end, seg.text.strip(), words))
                if diar:
                    resp_q.put(("stage", "diarizing"))
                    if diar["speakers"] == 1:
                        turns = [(0.0, duration, "SPEAKER_00")]
                    else:
                        turns = _diarize(model, device, audio, diar, resp_q)
                    resp_q.put(("turns", turns))
                resp_q.put(("done", info.language))
            except Exception as e:
                traceback.print_exc()
                resp_q.put(("error", str(e) or repr(e)))
            finally:
                audio = None
                gc.collect()


# =====================================================================
# Speaker alignment (main process)
# =====================================================================
def speaker_label(n):
    return f"المتحدث رقم {n}"


def assign_speakers(words, turns):
    """Give each word (start, end, text) the diarization speaker it overlaps most.

    Returns a list of raw speaker labels, one per word.
    """
    if not turns:
        return ["SPEAKER_00"] * len(words)
    turns = sorted(turns)
    starts = [t[0] for t in turns]
    labels = []
    for ws, we, _ in words:
        i = bisect.bisect_left(starts, we)  # turns[:i] start before the word ends
        best, best_ov = None, 0.0
        for j in range(i - 1, max(-1, i - 40), -1):
            ts, te, spk = turns[j]
            ov = min(we, te) - max(ws, ts)
            if ov > best_ov:
                best, best_ov = spk, ov
            if te < ws - 30:  # far behind: nothing earlier can overlap
                break
        if best is None:  # word falls in a gap: take the nearest turn
            mid = (ws + we) / 2
            cands = []
            if i - 1 >= 0:
                cands.append((abs(mid - turns[i - 1][1]), turns[i - 1][2]))
            if i < len(turns):
                cands.append((abs(turns[i][0] - mid), turns[i][2]))
            best = min(cands)[1]
        labels.append(best)
    # Smoothing: a flip of at most 2 short words between the same speaker is noise.
    n = len(labels)
    k = 0
    while k < n:
        m = k
        while m + 1 < n and labels[m + 1] == labels[k]:
            m += 1
        if 0 < k and m < n - 1 and labels[k - 1] == labels[m + 1] and (m - k + 1) <= 2 \
                and (words[m][1] - words[k][0]) < 1.0:
            for x in range(k, m + 1):
                labels[x] = labels[k - 1]
        k = m + 1
    return labels


def build_speaker_view(segs, turns):
    """segs: [(start, end, text, words)], turns: diarization output.

    Returns (paragraphs, segments_with_speakers, cues, ordered labels).
    """
    words = []
    for s, e, text, ws in segs:
        if ws:
            words.extend((a, b, w) for a, b, w in ws if w.strip())
        elif text:
            words.append((s, e, " " + text))
    raw = assign_speakers(words, turns)
    # Number speakers by first appearance: the first voice heard is «المتحدث رقم 1».
    order = {}
    for r in raw:
        if r not in order:
            order[r] = speaker_label(len(order) + 1)
    lab = [order[r] for r in raw]

    paragraphs = []
    for (ws, we, w), sp in zip(words, lab):
        if paragraphs and paragraphs[-1]["speaker"] == sp:
            p = paragraphs[-1]
            p["end"] = we
            p["text"] += w
        else:
            paragraphs.append({"speaker": sp, "start": ws, "end": we, "text": w})
    for p in paragraphs:
        p["text"] = re.sub(r"\s+", " ", p["text"]).strip()

    # SRT cues: one speaker per cue, short enough to read.
    cues = []
    for (ws, we, w), sp in zip(words, lab):
        c = cues[-1] if cues else None
        if c and c["speaker"] == sp and we - c["start"] <= 6.0 and len(c["text"]) + len(w) <= 84 \
                and ws - c["end"] <= 1.0:
            c["end"] = we
            c["text"] += w
        else:
            cues.append({"speaker": sp, "start": ws, "end": we, "text": w})
    for c in cues:
        c["text"] = re.sub(r"\s+", " ", c["text"]).strip()

    # Whole segments get the speaker holding most of their words' time.
    seg_out, k = [], 0
    for s, e, text, ws in segs:
        nw = len([1 for a, b, w in ws if w.strip()]) if ws else (1 if text else 0)
        share = {}
        for (a, b, _), sp in zip(words[k:k + nw], lab[k:k + nw]):
            share[sp] = share.get(sp, 0.0) + (b - a)
        k += nw
        seg_out.append({"start": round(s, 2), "end": round(e, 2), "text": text,
                        "speaker": max(share, key=share.get) if share else None})
    turn_out = [{"speaker": order.get(spk, spk), "start": round(s, 2), "end": round(e, 2)}
                for s, e, spk in sorted(turns)]
    word_out = [{"start": round(a, 2), "end": round(b, 2), "word": w.strip(), "speaker": sp}
                for (a, b, w), sp in zip(words, lab)]
    return paragraphs, seg_out, cues, list(order.values()), turn_out, word_out


# =====================================================================
# Windows helpers
# =====================================================================
_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_ntdll = ctypes.WinDLL("ntdll")
_k32.OpenProcess.restype = ctypes.c_void_p
_k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
_k32.CloseHandle.argtypes = [ctypes.c_void_p]
_ntdll.NtSuspendProcess.argtypes = [ctypes.c_void_p]
_ntdll.NtResumeProcess.argtypes = [ctypes.c_void_p]


def _suspend(pid, resume=False):
    h = _k32.OpenProcess(0x0800, 0, pid)  # PROCESS_SUSPEND_RESUME
    if not h:
        return
    try:
        (_ntdll.NtResumeProcess if resume else _ntdll.NtSuspendProcess)(h)
    finally:
        _k32.CloseHandle(h)


def gpu_name():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, timeout=10, creationflags=CREATE_NO_WINDOW,
        )
        return r.stdout.decode("utf-8", "replace").strip().splitlines()[0]
    except Exception:
        return ""


# =====================================================================
# Main process
# =====================================================================
class Cancelled(Exception):
    pass


def log(msg):
    line = time.strftime("%H:%M:%S ") + str(msg)
    print(line, flush=True)
    if ENGINE is not None:
        with ENGINE.lock:
            ENGINE.logs.append(line)
            del ENGINE.logs[:-80]


def natural_key(p):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(p))]


def hms(sec):
    sec = int(max(0, sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def srt_time(sec):
    ms = int(round(max(0.0, sec) * 1000))
    return f"{ms // 3600000:02d}:{ms % 3600000 // 60000:02d}:{ms % 60000 // 1000:02d},{ms % 1000:03d}"


def diar_progress(step, completed, total):
    base = 0.0
    for name, share in DIAR_STEPS:
        if name == step:
            frac = (completed / total) if total else 0.0
            return min(1.0, base + share * max(0.0, min(1.0, frac)))
        base += share
    return None


class Engine:
    def __init__(self):
        self.lock = threading.RLock()
        self.cv = threading.Condition(self.lock)
        self.jobs = []
        self.next_id = 1
        self.logs = []
        self.settings = {
            "language": "ar",
            "device": "auto",
            "timestamps": False,
            "srt": False,
            "json": False,
            "skip_existing": True,
            "recursive": True,
            "diarize": False,
            "speakers": 3,
        }
        self.paused = False
        self.pause_t0 = 0.0
        self.paused_total = 0.0
        self.cancel_flag = False
        self.proc = None
        self.req_q = self.resp_q = None
        self.model_request = None  # device setting the running child was loaded for
        self.active_device = None  # "cuda" or "cpu"
        self.model_note = ""
        self.cuda_count = 0
        try:
            self.cuda_count = ctranslate2.get_cuda_device_count()
        except Exception:
            pass
        self.gpu = gpu_name() if self.cuda_count else ""
        self.cpu_threads = max(1, (os.cpu_count() or 2) // 2)
        self.ctx = multiprocessing.get_context("spawn")
        self.diar_installed = diarization_installed()
        self.install = {"running": False, "line": "", "pct": None, "error": "", "done": False}
        threading.Thread(target=self._worker, daemon=True).start()

    # ---------- queue ----------
    def add_paths(self, paths, recursive):
        added, ignored = 0, 0
        files = []
        for raw in paths:
            p = Path(str(raw).strip().strip('"'))
            if not str(raw).strip():
                continue
            if p.is_dir():
                it = p.rglob("*") if recursive else p.glob("*")
                found = sorted((f for f in it if f.is_file() and f.suffix.lower() in MEDIA_EXTS), key=natural_key)
                files.extend(found)
                if not found:
                    ignored += 1
            elif p.is_file() and p.suffix.lower() in MEDIA_EXTS:
                files.append(p)
            else:
                ignored += 1
        with self.cv:
            pending = {j["path"] for j in self.jobs if j["status"] in ("queued", "running")}
            for f in files:
                if str(f) in pending:
                    continue
                self.jobs.append({
                    "id": self.next_id, "path": str(f), "name": f.name, "folder": str(f.parent),
                    "status": "queued", "stage": "", "progress": 0.0, "duration": 0.0, "processed": 0.0,
                    "elapsed": 0.0, "eta": None, "speed": None, "error": "", "out": "", "live": "",
                    "device": "", "diarize": False, "speakers_found": 0,
                })
                self.next_id += 1
                added += 1
            self.cv.notify_all()
        return added, ignored

    def _next_queued(self):
        for j in self.jobs:
            if j["status"] == "queued":
                return j
        return None

    def _worker(self):
        while True:
            with self.cv:
                job = self._next_queued()
                while job is None:
                    self.cv.wait()
                    job = self._next_queued()
            if self.paused:
                time.sleep(0.3)
                continue
            with self.lock:
                if job["status"] != "queued":
                    continue
                job["status"] = "running"
                self.cancel_flag = False
            self._run(job)

    # ---------- child process ----------
    def _start_proc(self):
        self.req_q, self.resp_q = self.ctx.Queue(), self.ctx.Queue()
        p = self.ctx.Process(target=worker_main, args=(self.req_q, self.resp_q), daemon=True)
        p.start()
        with self.lock:
            self.proc = p
            if self.paused:  # paused while it was starting
                _suspend(p.pid)

    def kill_proc(self):
        with self.lock:
            p, self.proc = self.proc, None
            self.model_request = None
        if p is not None:
            try:
                p.kill()
                p.join(5)
            except Exception:
                pass

    def _recv(self):
        while True:
            if self.cancel_flag:
                self.kill_proc()
                raise Cancelled()
            try:
                return self.resp_q.get(timeout=0.2)
            except queue.Empty:
                p = self.proc
                if self.cancel_flag:
                    continue
                if p is None or not p.is_alive():
                    raise RuntimeError("توقفت عملية التعرّف على الكلام بشكل غير متوقع")

    def _ensure_model(self, job):
        want = self.settings["device"]
        p = self.proc
        if p is not None and p.is_alive() and self.model_request == want:
            return
        self.kill_proc()
        if not (MODEL_DIR / "model.bin").is_file():
            raise RuntimeError("ملف النموذج غير موجود في مجلد models\\large-v3")
        job["stage"] = "loading_model"
        self._start_proc()
        self.req_q.put(("load", want, self.cpu_threads, self.cuda_count))
        msg = self._recv()
        if msg[0] == "load_error":
            self.kill_proc()
            raise RuntimeError(msg[1])
        _, device, note = msg
        with self.lock:
            self.model_request, self.active_device, self.model_note = want, device, note
        log(f"Model ready on {device}")

    # ---------- timing that leaves out paused time ----------
    def _paused_now(self):
        with self.lock:
            return self.paused_total + (time.monotonic() - self.pause_t0 if self.paused else 0.0)

    # ---------- one file ----------
    def _diar_config(self):
        if not self.settings["diarize"]:
            return None
        if not diarization_installed():
            raise RuntimeError("ميزة تمييز المتحدثين غير مثبتة. ثبّتها من قسم «تمييز المتحدثين» في الإعدادات، "
                               "أو ألغِ اختيارها.")
        tok = hf_token()
        if not tok:
            raise RuntimeError("لم يُعثر على مفتاح Hugging Face (HF_TOKEN). ضعه في ملف ‎.env‎ بجوار ملف التشغيل "
                               "بهذا الشكل: HF_TOKEN=hf_... ثم أعد المحاولة. التفاصيل في قسم «تمييز المتحدثين».")
        return {"speakers": int(self.settings["speakers"]), "token": tok}

    def _run(self, job):
        p = Path(job["path"])
        out_txt = p.with_suffix(".txt")
        try:
            if self.settings["skip_existing"] and out_txt.exists():
                job.update(status="skipped", out=str(out_txt), progress=1.0)
                log(f"Skipped (text exists): {p.name}")
                return
            diar = self._diar_config()
            job["diarize"] = bool(diar)
            self._ensure_model(job)
            job["device"] = self.active_device
            log(f"Start: {p}" + (f"  [speakers: {diar['speakers']}]" if diar else ""))
            lang = self.settings["language"]
            lang = None if lang in ("", "auto") else lang
            start, paused0 = time.monotonic(), self._paused_now()
            share = TRANSCRIBE_SHARE if diar else 1.0
            job["stage"] = "decoding"
            self.req_q.put(("run", str(p), lang, diar))
            duration, collected, live, turns, detected = 0.0, [], [], None, lang
            while True:
                msg = self._recv()
                kind = msg[0]
                if kind == "duration":
                    duration = msg[1]
                    job.update(duration=duration, stage="preparing")
                elif kind == "stage":
                    job["stage"] = msg[1]
                    if msg[1] == "diarizing":
                        job.update(progress=share, eta=None, processed=duration, stage="diar_loading")
                elif kind == "seg":
                    _, s, e, text, words = msg
                    if text or words:
                        collected.append((s, e, text, words))
                    if text:
                        live.append(f"[{hms(s)}] {text}")
                    active = (time.monotonic() - start) - (self._paused_now() - paused0)
                    processed = min(duration, e)
                    speed = processed / active if active > 0 else None
                    job.update(
                        processed=processed,
                        progress=share * (min(0.999, processed / duration) if duration else 0.0),
                        elapsed=active,
                        speed=speed,
                        eta=((duration - processed) / speed) if speed else None,
                        live="\n".join(live[-12:]),
                    )
                elif kind == "dstep":
                    _, step, done_n, total_n = msg
                    frac = diar_progress(step, done_n, total_n)
                    if frac is not None:
                        job.update(stage="diar_" + step, progress=share + (1 - share) * frac,
                                   elapsed=(time.monotonic() - start) - (self._paused_now() - paused0))
                elif kind == "turns":
                    turns = msg[1]
                elif kind == "error":
                    raise RuntimeError(msg[1])
                elif kind == "done":
                    detected = msg[1] or detected
                    break
            job["stage"] = "writing"
            n_spk = self._write_outputs(p, collected, turns if diar else None, duration, detected)
            active = (time.monotonic() - start) - (self._paused_now() - paused0)
            job.update(status="done", progress=1.0, processed=duration, elapsed=active, eta=0,
                       speed=duration / active if active > 0 else None, out=str(out_txt), stage="",
                       speakers_found=n_spk)
            log(f"Done in {hms(active)}: {out_txt}" + (f"  [{n_spk} speakers]" if diar else ""))
        except Cancelled:
            job.update(status="cancelled", stage="", eta=None)
            log(f"Cancelled: {p.name}")
        except Exception as e:
            job.update(status="error", stage="", eta=None, error=str(e) or repr(e))
            log(f"Error in {p.name}: {e!r}")

    @staticmethod
    def _atomic_write(path, text):
        tmp = path.with_name(path.name + ".part")
        tmp.write_text(text, encoding="utf-8-sig")
        os.replace(tmp, path)

    def _write_outputs(self, src, segs, turns, duration, language):
        """Write .txt (and .srt / .json if chosen). Returns the number of speakers labelled."""
        st = self.settings
        out_txt = src.with_suffix(".txt")
        n_spk = 0
        if turns is not None:
            paragraphs, seg_out, cues, speakers, turn_out, word_out = build_speaker_view(segs, turns)
            n_spk = len(speakers)
            if st["timestamps"]:
                body = "\n\n".join(f"[{hms(p['start'])}] {p['speaker']}: {p['text']}" for p in paragraphs)
            else:
                body = "\n\n".join(f"{p['speaker']}: {p['text']}" for p in paragraphs)
            srt_items = [(c["start"], c["end"], f"{c['speaker']}: {c['text']}") for c in cues]
        else:
            paragraphs, speakers, turn_out, word_out = None, [], None, None
            seg_out = [{"start": round(s, 2), "end": round(e, 2), "text": t} for s, e, t, _ in segs if t]
            if st["timestamps"]:
                body = "\n".join(f"[{hms(s)}] {t}" for s, e, t, _ in segs if t)
            else:
                paras, cur, last_end = [], [], None
                for s, e, t, _ in segs:
                    if not t:
                        continue
                    if cur and (s - last_end > 2.0 or sum(len(x) for x in cur) > 700):
                        paras.append(" ".join(cur))
                        cur = []
                    cur.append(t)
                    last_end = e
                if cur:
                    paras.append(" ".join(cur))
                body = "\n\n".join(paras)
            srt_items = [(s, e, t) for s, e, t, _ in segs if t]
        self._atomic_write(out_txt, body + "\n")
        if st["srt"]:
            blocks = [f"{i}\n{srt_time(s)} --> {srt_time(e)}\n{t}\n" for i, (s, e, t) in enumerate(srt_items, 1)]
            self._atomic_write(src.with_suffix(".srt"), "\n".join(blocks))
        if st["json"]:
            data = {
                "file": src.name,
                "duration": round(duration, 2),
                "language": language,
                "model": "whisper-large-v3",
                "diarization": turns is not None,
                "speakers": speakers,
                "segments": seg_out,
            }
            if paragraphs is not None:
                data["paragraphs"] = [{**p, "start": round(p["start"], 2), "end": round(p["end"], 2)}
                                      for p in paragraphs]
                data["speaker_turns"] = turn_out
                data["words"] = word_out
            self._atomic_write(src.with_suffix(".json"), json.dumps(data, ensure_ascii=False, indent=2))
        return n_spk

    # ---------- diarization install ----------
    def start_install(self):
        with self.lock:
            if self.install["running"]:
                return
            self.install = {"running": True, "line": "بدء التثبيت…", "pct": None, "error": "", "done": False}
        threading.Thread(target=self._install, daemon=True).start()

    def _install(self):
        req = ROOT / ("requirements-diarization-gpu.txt" if self.cuda_count else "requirements-diarization-cpu.txt")
        cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-warn-script-location",
               "--no-cache-dir", "--only-binary=:all:", "--progress-bar", "raw", "-r", str(req)]
        log("Installing speaker diarization: " + req.name)
        current = ""
        try:
            if not req.is_file():
                raise RuntimeError(f"الملف {req.name} غير موجود في مجلد البرنامج")
            pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  creationflags=CREATE_NO_WINDOW)
            tail = []
            for raw in pr.stdout:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                m = re.match(r"Progress (\d+) of (\d+)", line)
                if m:
                    done_b, total_b = int(m.group(1)), int(m.group(2))
                    with self.lock:
                        self.install["pct"] = done_b / total_b if total_b else None
                        self.install["line"] = f"تنزيل {current} ({done_b / 2**20:,.0f} من {total_b / 2**20:,.0f} MB)"
                    continue
                tail.append(line)
                del tail[:-15]
                m = re.match(r"Downloading (\S+)", line)
                if m:
                    current = m.group(1).split("/")[-1]
                    if current.endswith(".whl"):
                        current = current.split("-")[0]
                with self.lock:
                    if line.startswith("Installing collected packages"):
                        self.install.update(line="تثبيت الحزم… (قد يستغرق دقائق)", pct=None)
                    elif line.startswith("Collecting"):
                        self.install.update(line="تجهيز: " + line.split()[1], pct=None)
            rc = pr.wait()
            if rc != 0:
                raise RuntimeError("فشل التثبيت. تحقق من الإنترنت ثم أعد المحاولة.\n" + "\n".join(tail[-5:]))
            self.diar_installed = diarization_installed()
            if not self.diar_installed:
                raise RuntimeError("انتهى التثبيت لكن تعذّر العثور على pyannote.audio")
            with self.lock:
                self.install.update(running=False, done=True, line="تم التثبيت.", pct=1.0)
                idle = not any(j["status"] == "running" for j in self.jobs)
            if idle:
                self.kill_proc()  # next file starts a fresh child that sees the new packages
            log("Speaker diarization installed.")
        except Exception as e:
            with self.lock:
                self.install.update(running=False, error=str(e), pct=None)
            log(f"Diarization install failed: {e!r}")

    # ---------- controls ----------
    def state(self):
        with self.lock:
            return {
                "app": APP_ID,
                "jobs": [dict(j) for j in self.jobs],
                "settings": dict(self.settings),
                "paused": self.paused,
                "gpu": self.gpu,
                "cuda": self.cuda_count > 0,
                "active_device": self.active_device,
                "model_note": self.model_note,
                "model_present": (MODEL_DIR / "model.bin").is_file(),
                "cpu_threads": self.cpu_threads,
                "logs": self.logs[-30:],
                "root": str(ROOT),
                "diar": {
                    "installed": self.diar_installed,
                    "token": bool(hf_token()),
                    "install": dict(self.install),
                    "size": "2.5 GB" if self.cuda_count else "250 MB",
                },
            }

    def pause(self):
        with self.lock:
            if self.paused:
                return
            self.paused, self.pause_t0 = True, time.monotonic()
            if self.proc is not None and self.proc.is_alive():
                _suspend(self.proc.pid)
        log("Paused")

    def resume(self):
        with self.lock:
            if not self.paused:
                return
            if self.proc is not None and self.proc.is_alive():
                _suspend(self.proc.pid, resume=True)
            self.paused_total += time.monotonic() - self.pause_t0
            self.paused = False
        log("Resumed")

    def cancel_current(self):
        with self.lock:
            running = any(j["status"] == "running" for j in self.jobs)
            self.cancel_flag = True
        if running:
            self.kill_proc()  # instant: the model reloads for the next file

    def cancel_all(self):
        with self.lock:
            for j in self.jobs:
                if j["status"] == "queued":
                    j["status"] = "cancelled"
        self.cancel_current()

    def remove(self, jid):
        with self.lock:
            self.jobs = [j for j in self.jobs if not (j["id"] == jid and j["status"] != "running")]

    def clear_finished(self):
        with self.lock:
            self.jobs = [j for j in self.jobs if j["status"] in ("queued", "running")]

    def retry(self, jid):
        with self.cv:
            for j in self.jobs:
                if j["id"] == jid and j["status"] in ("error", "cancelled", "done", "skipped"):
                    j.update(status="queued", progress=0.0, error="", live="", eta=None, stage="",
                             processed=0.0, elapsed=0.0, speed=None, speakers_found=0)
            self.cv.notify_all()

    def update_settings(self, new):
        with self.lock:
            for k, v in new.items():
                if k == "language" and v in ("ar", "auto", "en"):
                    self.settings[k] = v
                elif k == "device" and v in ("auto", "cuda", "cpu"):
                    self.settings[k] = v
                elif k in ("timestamps", "srt", "json", "skip_existing", "recursive", "diarize"):
                    self.settings[k] = bool(v)
                elif k == "speakers":
                    try:
                        self.settings[k] = max(1, min(10, int(v)))
                    except (TypeError, ValueError):
                        pass


ENGINE = None
DIALOG_LOCK = threading.Lock()


def run_dialog(script):
    """Show a native Windows dialog through PowerShell and return its stdout."""
    full = (
        "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false\n"
        "Add-Type -AssemblyName System.Windows.Forms\n"
        "[System.Windows.Forms.Application]::EnableVisualStyles()\n"
        "$owner = New-Object System.Windows.Forms.Form -Property @{TopMost = $true}\n" + script
    )
    enc = base64.b64encode(full.encode("utf-16-le")).decode("ascii")
    with DIALOG_LOCK:
        r = subprocess.run(
            ["powershell.exe", "-NoProfile", "-STA", "-ExecutionPolicy", "Bypass", "-EncodedCommand", enc],
            capture_output=True, creationflags=CREATE_NO_WINDOW,
        )
    return r.stdout.decode("utf-8", "replace").replace("\ufeff", "").strip()


def pick_files():
    exts = ";".join("*" + e for e in sorted(MEDIA_EXTS))
    out = run_dialog(
        "$d = New-Object System.Windows.Forms.OpenFileDialog\n"
        "$d.Title = 'اختر المحاضرة أو المحاضرات المراد تفريغها'\n"
        f"$d.Filter = 'ملفات الصوت والفيديو|{exts}|كل الملفات|*.*'\n"
        "$d.Multiselect = $true\n"
        "if ($d.ShowDialog($owner) -eq 'OK') { ConvertTo-Json -InputObject @($d.FileNames) -Compress }\n"
    )
    if not out:
        return []
    data = json.loads(out)
    return data if isinstance(data, list) else [data]


def pick_folder():
    out = run_dialog(
        "$d = New-Object System.Windows.Forms.FolderBrowserDialog\n"
        "$d.Description = 'اختر المجلد الذي فيه المحاضرات'\n"
        "$d.ShowNewFolderButton = $false\n"
        "if ($d.ShowDialog($owner) -eq 'OK') { $d.SelectedPath }\n"
    )
    return [out] if out else []


class Handler(BaseHTTPRequestHandler):
    server_version = "ArabicTranscriber/1.0"

    def log_message(self, fmt, *args):
        pass

    def _host_ok(self):
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, {"error": "forbidden"})
        if self.path in ("/", "/index.html"):
            return self._send(200, (APP_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/ping":
            return self._send(200, {"app": APP_ID})
        if self.path == "/api/state":
            return self._send(200, ENGINE.state())
        self._send(404, {"error": "not found"})

    def do_POST(self):
        # Custom header + host check keep other web pages from driving this local server.
        if not self._host_ok() or self.headers.get("X-Requested-With") != "transcriber":
            return self._send(403, {"error": "forbidden"})
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        except Exception:
            body = {}
        path = self.path
        E = ENGINE
        try:
            if path == "/api/pick_files":
                a, i = E.add_paths(pick_files(), False)
                return self._send(200, {"added": a, "ignored": i})
            if path == "/api/pick_folder":
                a, i = E.add_paths(pick_folder(), E.settings["recursive"])
                return self._send(200, {"added": a, "ignored": i})
            if path == "/api/add_path":
                a, i = E.add_paths([body.get("path", "")], E.settings["recursive"])
                return self._send(200, {"added": a, "ignored": i})
            if path == "/api/pause":
                E.pause()
            elif path == "/api/resume":
                E.resume()
            elif path == "/api/cancel_current":
                E.cancel_current()
            elif path == "/api/cancel_all":
                E.cancel_all()
            elif path == "/api/clear_finished":
                E.clear_finished()
            elif path == "/api/remove":
                E.remove(int(body.get("id", 0)))
            elif path == "/api/retry":
                E.retry(int(body.get("id", 0)))
            elif path == "/api/settings":
                E.update_settings(body)
            elif path == "/api/install_diarization":
                E.start_install()
            elif path == "/api/open_folder":
                os.startfile(str(ROOT))
            elif path in ("/api/open", "/api/reveal"):
                target = next((j for j in E.jobs if j["id"] == int(body.get("id", 0))), None)
                if target:
                    f = target["out"] or target["path"]
                    if path == "/api/open" and target["out"] and Path(f).exists():
                        os.startfile(f)
                    else:
                        subprocess.Popen(f'explorer /select,"{f}"')
            elif path == "/api/shutdown":
                self._send(200, {"ok": True})
                log("Shutting down.")

                def _quit():
                    time.sleep(0.3)
                    E.kill_proc()
                    os._exit(0)
                threading.Thread(target=_quit, daemon=True).start()
                return
            else:
                return self._send(404, {"error": "not found"})
            self._send(200, {"ok": True})
        except Exception as e:
            traceback.print_exc()
            self._send(500, {"error": str(e)})


def already_running():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{FIRST_PORT}/api/ping", timeout=1) as r:
            return json.loads(r.read()).get("app") == APP_ID
    except Exception:
        return False


def main():
    global ENGINE
    if already_running():
        print("Already running; opening the browser.")
        if os.environ.get("TRANSCRIBER_NO_BROWSER") != "1":
            webbrowser.open(f"http://127.0.0.1:{FIRST_PORT}/")
        return
    if not str(ROOT).isascii():
        print("WARNING: the program folder path contains non-English characters; "
              "move it to a path with English letters only if the model fails to load.")
    ENGINE = Engine()
    server = None
    for port in range(FIRST_PORT, FIRST_PORT + 30):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if server is None:
        print("No free port found.")
        sys.exit(1)
    server.daemon_threads = True
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print("=" * 60)
    print(" Arabic Lecture Transcriber - Whisper large-v3")
    print(" Made by Ahmad Shams - itcmahmad@gmail.com")
    print(f" GPU: {ENGINE.gpu or 'none (CPU mode)'}")
    print(f" Speaker diarization: {'installed' if ENGINE.diar_installed else 'not installed'}")
    print(f" Open: {url}")
    print(" Keep this window open while transcribing. Close it to quit.")
    print("=" * 60, flush=True)
    if os.environ.get("TRANSCRIBER_NO_BROWSER") != "1":
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ENGINE.kill_proc()


if __name__ == "__main__":
    main()
