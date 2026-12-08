import subprocess

from triage_agent.evals import gpu_guard
from triage_agent.evals.gpu_guard import GpuGuard


def make_guard(temps: list[int | None]) -> tuple[GpuGuard, list[float]]:
    it = iter(temps)
    slept: list[float] = []
    return GpuGuard(read_temp=lambda: next(it), sleep=slept.append, poll_s=10), slept


def test_cool_gpu_does_not_wait():
    guard, slept = make_guard([65])
    guard.wait()
    assert slept == [] and guard.pauses == 0 and guard.max_temp == 65


def test_hot_gpu_waits_until_resume_threshold():
    # 75 is under the pause threshold but over the resume one: still waits (hysteresis)
    guard, slept = make_guard([85, 75, 69])
    guard.wait()
    assert slept == [10, 10]
    assert guard.summary()["paused_s"] == 20
    assert guard.pauses == 1 and guard.max_temp == 85


def test_unknown_temperature_is_a_noop():
    guard, slept = make_guard([None])
    guard.wait()
    assert slept == [] and guard.max_temp is None


def test_missing_nvidia_smi_reads_none(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", boom)
    assert gpu_guard.read_nvidia_temp() is None


def test_reads_hottest_gpu(monkeypatch):
    out = subprocess.CompletedProcess([], 0, stdout="54\n71\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: out)
    assert gpu_guard.read_nvidia_temp() == 71


def test_reads_decimal_temperatures(monkeypatch):
    # what this machine's driver prints
    out = subprocess.CompletedProcess([], 0, stdout="46.24\n[N/A]\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: out)
    assert gpu_guard.read_nvidia_temp() == 46.24
