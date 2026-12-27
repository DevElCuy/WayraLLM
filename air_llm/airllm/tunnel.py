"""Manage a Cloudflare Quick Tunnel to a loopback inference server."""
import re
import subprocess
import threading
from collections import deque
from pathlib import Path

_QUICK_URL = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com\b")


def stop_process(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class CloudflareTunnel:
    def __init__(self, executable: Path, port: int):
        self.executable = executable
        self.port = port
        self.process = None

    def start(self, timeout: float = 45) -> str:
        if self.process is not None:
            raise RuntimeError("Tunnel already started")
        process = subprocess.Popen(
            [
                str(self.executable), "tunnel", "--no-autoupdate",
                "--url", f"http://127.0.0.1:{self.port}",
                "--protocol", "http2",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        )
        self.process = process
        ready = threading.Event()
        logs = deque(maxlen=10)
        urls = []

        def read_logs():
            with process.stdout as output:
                for line in output:
                    logs.append(line.rstrip())
                    if not urls and (match := _QUICK_URL.search(line)):
                        urls.append(match.group(0))
                        ready.set()
            ready.set()

        reader = threading.Thread(target=read_logs, daemon=True)
        reader.start()
        try:
            if not ready.wait(timeout):
                raise TimeoutError("cloudflared did not report a Quick Tunnel URL")
            if not urls or process.poll() is not None:
                raise RuntimeError("cloudflared exited before the tunnel was ready")
            return urls[0]
        except BaseException:
            self.stop()
            reader.join(timeout=1)
            if not urls and logs:
                print("\n".join(logs))
            raise

    def check_running(self) -> None:
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("Cloudflare Quick Tunnel stopped")

    def stop(self) -> None:
        if self.process is not None:
            stop_process(self.process)
            self.process = None
