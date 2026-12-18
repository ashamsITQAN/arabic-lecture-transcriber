# -*- coding: utf-8 -*-
"""Arabic lecture transcriber: local web UI around faster-whisper large-v3.

Made by Ahmad Shams (صنعة أحمد شمس) - itcmahmad@gmail.com

Runs entirely from its own folder: portable Python in ../python, the model in
../models/large-v3, the interface in index.html next to this file.

Recognition runs in a child process so that pause (suspend the process) and
cancel (kill it) take effect at once instead of after the current window.
"""
import base64
import ctypes
import gc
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

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# Offline only: the model is already in the folder.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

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


# =====================================================================
# Child process: holds the model and does the recognition.
# =====================================================================
def worker_main(req_q, resp_q):
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio
    import numpy as np

    model = None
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
            _, path, lang = msg
            audio = None
            try:
                with open(path, "rb") as fh:  # file object: safe with Arabic paths
                    audio = decode_audio(fh, sampling_rate=SR)
                duration = len(audio) / SR
                resp_q.put(("duration", duration))
                if duration < 0.5:
                    raise RuntimeError("لا يحتوي الملف على صوت يمكن قراءته")
                segments, _info = model.transcribe(
                    audio,
                    language=lang,
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 500},
                    condition_on_previous_text=False,
                )
                resp_q.put(("stage", "transcribing"))
                for seg in segments:
                    resp_q.put(("seg", seg.start, seg.end, seg.text.strip()))
                resp_q.put(("done",))
            except Exception as e:
                traceback.print_exc()
                resp_q.put(("error", str(e) or repr(e)))
            finally:
                audio = None
                gc.collect()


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
            "skip_existing": True,
            "recursive": True,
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
                    "device": "",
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
    def _run(self, job):
        p = Path(job["path"])
        out_txt = p.with_suffix(".txt")
        try:
            if self.settings["skip_existing"] and out_txt.exists():
                job.update(status="skipped", out=str(out_txt), progress=1.0)
                log(f"Skipped (text exists): {p.name}")
                return
            self._ensure_model(job)
            job["device"] = self.active_device
            log(f"Start: {p}")
            lang = self.settings["language"]
            lang = None if lang in ("", "auto") else lang
            start, paused0 = time.monotonic(), self._paused_now()
            job["stage"] = "decoding"
            self.req_q.put(("run", str(p), lang))
            duration, collected, live = 0.0, [], []
            while True:
                msg = self._recv()
                kind = msg[0]
                if kind == "duration":
                    duration = msg[1]
                    job.update(duration=duration, stage="preparing")
                elif kind == "stage":
                    job["stage"] = msg[1]
                elif kind == "seg":
                    _, s, e, text = msg
                    if text:
                        collected.append((s, e, text))
                        live.append(f"[{hms(s)}] {text}")
                    active = (time.monotonic() - start) - (self._paused_now() - paused0)
                    processed = min(duration, e)
                    speed = processed / active if active > 0 else None
                    job.update(
                        processed=processed,
                        progress=min(0.999, processed / duration) if duration else 0.0,
                        elapsed=active,
                        speed=speed,
                        eta=((duration - processed) / speed) if speed else None,
                        live="\n".join(live[-12:]),
                    )
                elif kind == "error":
                    raise RuntimeError(msg[1])
                elif kind == "done":
                    break
            job["stage"] = "writing"
            self._write_outputs(p, collected)
            active = (time.monotonic() - start) - (self._paused_now() - paused0)
            job.update(status="done", progress=1.0, processed=duration, elapsed=active, eta=0,
                       speed=duration / active if active > 0 else None, out=str(out_txt), stage="")
            log(f"Done in {hms(active)}: {out_txt}")
        except Cancelled:
            job.update(status="cancelled", stage="", eta=None)
            log(f"Cancelled: {p.name}")
        except Exception as e:
            job.update(status="error", stage="", eta=None, error=str(e) or repr(e))
            log(f"Error in {p.name}: {e!r}")

    def _write_outputs(self, src, segs):
        out_txt = src.with_suffix(".txt")
        if self.settings["timestamps"]:
            body = "\n".join(f"[{hms(s)}] {t}" for s, e, t in segs)
        else:
            paras, cur, last_end = [], [], None
            for s, e, t in segs:
                if cur and (s - last_end > 2.0 or sum(len(x) for x in cur) > 700):
                    paras.append(" ".join(cur))
                    cur = []
                cur.append(t)
                last_end = e
            if cur:
                paras.append(" ".join(cur))
            body = "\n\n".join(paras)
        tmp = out_txt.with_name(out_txt.name + ".part")
        tmp.write_text(body + "\n", encoding="utf-8-sig")
        os.replace(tmp, out_txt)
        if self.settings["srt"]:
            out_srt = src.with_suffix(".srt")
            blocks = [f"{i}\n{srt_time(s)} --> {srt_time(e)}\n{t}\n" for i, (s, e, t) in enumerate(segs, 1)]
            tmp = out_srt.with_name(out_srt.name + ".part")
            tmp.write_text("\n".join(blocks), encoding="utf-8-sig")
            os.replace(tmp, out_srt)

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
                             processed=0.0, elapsed=0.0, speed=None)
            self.cv.notify_all()

    def update_settings(self, new):
        with self.lock:
            for k, v in new.items():
                if k == "language" and v in ("ar", "auto", "en"):
                    self.settings[k] = v
                elif k == "device" and v in ("auto", "cuda", "cpu"):
                    self.settings[k] = v
                elif k in ("timestamps", "srt", "skip_existing", "recursive"):
                    self.settings[k] = bool(v)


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
