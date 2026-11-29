"""Speech out through macOS `say`, without blocking."""

import shutil
import subprocess

_active: subprocess.Popen[bytes] | None = None


def say(text: str) -> None:
    """Speak `text` using macOS `say` without blocking; prints the line too."""
    global _active
    print(f"[say] {text}")
    if not text:
        return
    binary = shutil.which("say")
    if binary is None:
        return
    if _active is not None and _active.poll() is None:
        _active.terminate()
    _active = subprocess.Popen([binary, text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
