"""Speech out through macOS `say`, without blocking."""

from __future__ import annotations

import platform
import shutil
import subprocess

_active_proc: subprocess.Popen[bytes] | None = None


def say(text: str) -> None:
    """Speak `text` asynchronously without blocking the robot control loop."""
    global _active_proc
    if not text or not text.strip():
        return

    if _active_proc is not None and _active_proc.poll() is None:
        _active_proc.terminate()

    system = platform.system()
    cmd: list[str] | None = None
    if system == "Darwin" and shutil.which("say"):
        cmd = ["say", text]
    elif system == "Windows":
        safe_text = text.replace("'", "''")
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            f"Add-Type -AssemblyName System.Speech; "
            f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe_text}')",
        ]
    elif shutil.which("spd-say"):
        cmd = ["spd-say", text]
    elif shutil.which("espeak"):
        cmd = ["espeak", text]

    print(f"[TTS] {text}", flush=True)
    if cmd is not None:
        _active_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
