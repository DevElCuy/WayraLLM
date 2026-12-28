"""Fail-closed, sampled VRAM supervision for the Colab server subprocess."""
import threading
import time


class VramWatchdog:
    """Watch from process start through serving, independently of readiness/network waits."""

    def __init__(self, server, budget_mib, sample, *, interval_s=0.25):
        self.server = server
        self.budget_mib = budget_mib
        self.sample = sample  # Must time out; close joins this worker before process cleanup.
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._failure = None
        self._thread = None

    def __enter__(self):
        if self.budget_mib is not None:
            self._thread = threading.Thread(target=self._watch, name="wayra-vram-watchdog")
            self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.check()

    def check(self):
        if self._failure is not None:
            raise RuntimeError(f"VRAM watchdog stopped inference: {self._failure}") from self._failure

    def _watch(self):
        while not self._stop.is_set() and self.server.poll() is None:
            started = time.monotonic()
            try:
                self.sample(self.budget_mib)
            except Exception as exc:
                if not self._stop.is_set():
                    self._failure = exc
                    # A graceful exit could wait for the very inference step exceeding budget.
                    self.server.kill()
                return
            self._stop.wait(max(0, self.interval_s - (time.monotonic() - started)))
