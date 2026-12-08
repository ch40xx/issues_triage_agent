"""Pause a local eval between rows while the GPU is hot (ADR 0013).

M3's 20-minute dev runs overheated the machine; checking between rows costs one nvidia-smi
call and never interrupts a model call half-way.
"""

import subprocess
import sys
import time
from collections.abc import Callable

PAUSE_AT_C = 80
RESUME_AT_C = 70
POLL_S = 15.0


def _num(token: str) -> float | None:
    try:
        return float(token)
    except ValueError:
        return None  # "[N/A]" on some boards


def read_nvidia_temp() -> float | None:
    """Hottest GPU in °C; None when nvidia-smi is missing or says nothing usable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    # some drivers print decimals ("46.24"): an int-only parse left the guard blind for a whole run
    temps = [t for tok in out.split() if (t := _num(tok)) is not None]
    return max(temps) if temps else None


class GpuGuard:
    def __init__(
        self,
        read_temp: Callable[[], float | None] = read_nvidia_temp,
        sleep: Callable[[float], None] = time.sleep,
        pause_at: int = PAUSE_AT_C,
        resume_at: int = RESUME_AT_C,
        poll_s: float = POLL_S,
    ):
        self.read_temp, self.sleep = read_temp, sleep
        self.pause_at, self.resume_at, self.poll_s = pause_at, resume_at, poll_s
        self.paused_s = 0.0
        self.pauses = 0
        self.max_temp: float | None = None

    def _read(self) -> float | None:
        t = self.read_temp()
        if t is not None:
            self.max_temp = t if self.max_temp is None else max(self.max_temp, t)
        return t

    def wait(self) -> None:
        """Return at once unless hot; then block until cooled to resume_at (hysteresis, so it
        doesn't flap around one threshold)."""
        t = self._read()
        if t is None or t < self.pause_at:
            return
        self.pauses += 1
        print(f"gpu {t} °C: pausing until {self.resume_at} °C", file=sys.stderr, flush=True)
        while t is not None and t > self.resume_at:
            self.sleep(self.poll_s)
            self.paused_s += self.poll_s
            t = self._read()
        print(f"gpu {t} °C: resuming", file=sys.stderr, flush=True)

    def summary(self) -> dict[str, float | int | None]:
        return {
            "pause_at_c": self.pause_at,
            "resume_at_c": self.resume_at,
            "pauses": self.pauses,
            "paused_s": self.paused_s,
            "max_temp_c": self.max_temp,
        }
