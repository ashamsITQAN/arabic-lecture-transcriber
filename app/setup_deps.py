# -*- coding: utf-8 -*-
"""Second half of the first-run setup: packages and the Whisper model.

Made by Ahmad Shams (صنعة أحمد شمس) - itcmahmad@gmail.com

Run by setup/bootstrap.ps1 with the portable Python. Safe to run again:
finished steps are skipped and the model download resumes.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_REPO = "Systran/faster-whisper-large-v3"
MODEL_DIR = ROOT / "models" / "large-v3"
MODEL_DONE = MODEL_DIR / ".complete"
SETUP_DONE = ROOT / ".setup-complete"
HF_TMP = ROOT / ".hf-download"
CREATE_NO_WINDOW = 0x08000000

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def has_nvidia_gpu():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        r = subprocess.run([exe, "-L"], capture_output=True, timeout=20, creationflags=CREATE_NO_WINDOW)
        return r.returncode == 0 and b"GPU" in r.stdout
    except Exception:
        return False


def pip_install(req_file):
    cmd = [sys.executable, "-m", "pip", "install", "--no-warn-script-location", "--disable-pip-version-check",
           "--no-cache-dir", "--only-binary=:all:", "-r", str(req_file)]
    subprocess.check_call(cmd)


def free_gb(path):
    return shutil.disk_usage(path).free / 1024 ** 3


def main():
    gpu = has_nvidia_gpu()
    need = (2.5 if gpu else 0.5) + (0 if MODEL_DONE.exists() else 3.2)
    if free_gb(ROOT) < need:
        print(f"\nNot enough free disk space: about {need:.0f} GB is needed on this drive.")
        return 1

    print("\n[3/4] Installing packages" + (" + NVIDIA GPU libraries (about 1.5 GB download)" if gpu else
                                           " (no NVIDIA card found: CPU mode)") + "...")
    pip_install(ROOT / "requirements.txt")
    if gpu:
        pip_install(ROOT / "requirements-gpu.txt")

    if MODEL_DONE.exists():
        print("\n[4/4] Whisper large-v3 model already present.")
    else:
        print("\n[4/4] Downloading the Whisper large-v3 model (about 3 GB)...")
        os.environ["HF_HOME"] = str(HF_TMP)  # keep the download cache inside this folder
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        from huggingface_hub import snapshot_download
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        snapshot_download(MODEL_REPO, local_dir=str(MODEL_DIR))
        if not (MODEL_DIR / "model.bin").is_file():
            print("The model download did not complete. Run Start.bat again.")
            return 1
        MODEL_DONE.write_text("ok\n", encoding="ascii")
        shutil.rmtree(HF_TMP, ignore_errors=True)

    SETUP_DONE.write_text("gpu\n" if gpu else "cpu\n", encoding="ascii")
    print("\nSetup complete. Starting the program...\n")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError:
        print("\nPackage installation failed. Check the internet connection and run Start.bat again.")
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(1)
    except Exception as e:
        print(f"\nSetup error: {e!r}\nRun Start.bat again to continue.")
        sys.exit(1)
