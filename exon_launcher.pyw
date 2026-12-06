"""EXON-FACE Silent Background Launcher with Auto-Cleanup on Window Close.

- Starts Backend (FastAPI + CUDA) and Frontend (Next.js) completely hidden (no black CMD windows).
- Attaches a Windows Job Object (KILL_ON_JOB_CLOSE) so no orphan processes can ever survive.
- Opens EXON-FACE Studio in a dedicated Chromium App Window (Chrome/Edge/Brave).
- The instant you close the EXON-FACE window, all backend/frontend processes are terminated
  and GPU VRAM + RAM are freed immediately without needing DETENER_EXON_FACE.bat.
"""
import ctypes
import ctypes.wintypes as wintypes
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
FRONTEND_DIR = ROOT_DIR / "frontend"
LOGS_DIR = ROOT_DIR / "logs"
PROFILE_DIR = ROOT_DIR / ".exon_browser_profile"
PYTHON_EXE = BACKEND_DIR / ".venv_cuda" / "Scripts" / "python.exe"

CREATE_NO_WINDOW = 0x08000000
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JobObjectExtendedLimitInformation = 9


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def create_kill_on_close_job():
    """Creates a Windows Job Object that kills all assigned child processes when closed."""
    try:
        kernel32 = ctypes.windll.kernel32
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            kernel32.CloseHandle(job)
            return None
        return job
    except Exception:
        return None


def assign_to_job(job_handle, proc: subprocess.Popen):
    if not job_handle or not proc:
        return
    try:
        ctypes.windll.kernel32.AssignProcessToJobObject(job_handle, int(proc._handle))
    except Exception:
        pass


def kill_port(port: int):
    """Silently kills any process listening on `port`."""
    try:
        out = subprocess.check_output(
            ["netstat", "-aon"],
            creationflags=CREATE_NO_WINDOW,
            text=True,
            errors="ignore",
        )
        pids = set()
        needle = f":{port}"
        for line in out.splitlines():
            if needle in line and "LISTENING" in line:
                parts = line.split()
                if parts and parts[-1].isdigit():
                    pids.add(parts[-1])
        for pid in pids:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", pid],
                creationflags=CREATE_NO_WINDOW,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except Exception:
        pass


def kill_tree(proc: subprocess.Popen):
    if not proc:
        return
    try:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            creationflags=CREATE_NO_WINDOW,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass


def wait_for_port(host: str, port: int, timeout_s: float = 45.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.25)
    return False


def find_chromium_browser() -> str:
    candidates = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.environ.get("LocalAppData", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return ""


class _Splash:
    """Minimal dark frameless splash shown only while backend & frontend boot."""
    def __init__(self):
        self._root = None
        self._label = None
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            import tkinter as tk
            root = tk.Tk()
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            root.configure(bg="#09090b", highlightbackground="#ff5500", highlightthickness=2)
            w, h = 420, 120
            sw = root.winfo_screenwidth()
            sh = root.winfo_screenheight()
            root.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 2}")

            tk.Label(
                root,
                text="EXON-FACE STUDIO",
                fg="#ffffff",
                bg="#09090b",
                font=("Consolas", 14, "bold"),
            ).pack(pady=(22, 6))

            lbl = tk.Label(
                root,
                text="Iniciando motor CUDA (RTX 3070) y Studio...",
                fg="#a3e635",
                bg="#09090b",
                font=("Consolas", 9),
            )
            lbl.pack()

            self._root = root
            self._label = lbl

            def _poll_close():
                if self._closed.is_set():
                    root.destroy()
                else:
                    root.after(120, _poll_close)

            root.after(120, _poll_close)
            root.mainloop()
        except Exception:
            pass

    def set_text(self, text: str):
        if self._root and self._label:
            try:
                self._root.after(0, lambda: self._label.config(text=text))
            except Exception:
                pass

    def close(self):
        self._closed.set()


def main():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)

    splash = _Splash()
    job_handle = create_kill_on_close_job()
    backend_proc = None
    frontend_proc = None
    backend_log = None
    frontend_log = None

    try:
        # 1. Clean any stale listeners silently
        kill_port(8000)
        kill_port(3000)

        backend_log = open(LOGS_DIR / "backend.log", "w", encoding="utf-8", errors="replace")
        frontend_log = open(LOGS_DIR / "frontend.log", "w", encoding="utf-8", errors="replace")

        # 2. Launch Backend silently (zero CMD window)
        py_cmd = str(PYTHON_EXE) if PYTHON_EXE.exists() else sys.executable
        backend_proc = subprocess.Popen(
            [
                py_cmd,
                "-m",
                "uvicorn",
                "src.interfaces.api.app:create_app",
                "--factory",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ],
            cwd=str(BACKEND_DIR),
            stdout=backend_log,
            stderr=subprocess.STDOUT,
            creationflags=CREATE_NO_WINDOW,
        )
        assign_to_job(job_handle, backend_proc)

        # 3. Launch Frontend silently (zero CMD window)
        frontend_proc = subprocess.Popen(
            ["cmd", "/c", "npm", "run", "dev"],
            cwd=str(FRONTEND_DIR),
            stdout=frontend_log,
            stderr=subprocess.STDOUT,
            creationflags=CREATE_NO_WINDOW,
        )
        assign_to_job(job_handle, frontend_proc)

        # 4. Wait until both servers accept connections
        splash.set_text("Esperando Backend CUDA (:8000) y Next.js (:3000)...")
        wait_for_port("127.0.0.1", 8000, timeout_s=45.0)
        wait_for_port("127.0.0.1", 3000, timeout_s=45.0)

        # 5. Open EXON-FACE Studio in the system default browser and monitor tab heartbeat
        url = "http://localhost:3000/studio"
        splash.close()
        os.startfile(url)

        import json
        import urllib.request

        state_url = "http://127.0.0.1:8000/api/v1/system/session-state"
        launch_time = time.time()
        saw_connection = False
        consecutive_errors = 0

        while backend_proc.poll() is None and frontend_proc.poll() is None:
            time.sleep(1.5)
            try:
                with urllib.request.urlopen(state_url, timeout=5.0) as resp:
                    state = json.loads(resp.read().decode("utf-8"))
                consecutive_errors = 0
                if state.get("connected"):
                    saw_connection = True
                    # Never auto-shutdown while a GPU render/ingest job is actively running
                    if state.get("busy"):
                        continue
                    # Fast shutdown ~5s after last tab actually closes (allows F5 refresh / page nav)
                    if state.get("tab_closed") and (state.get("seconds_since_close") or 0) >= 5.0:
                        break
                    # Failsafe shutdown only if browser crashed / truly gone for 30 minutes
                    # (Chrome/Edge throttle background tabs, so short timeouts kill active sessions!)
                    if (state.get("seconds_since_heartbeat") or 0) >= 1800.0:
                        break
                elif time.time() - launch_time > 120.0:
                    # Browser never connected after 2 minutes -> free resources
                    break
            except Exception:
                consecutive_errors += 1
                # Only exit on repeated failures if backend actually died
                if saw_connection and consecutive_errors >= 10 and backend_proc.poll() is not None:
                    break
    finally:
        splash.close()
        kill_tree(backend_proc)
        kill_tree(frontend_proc)
        kill_port(8000)
        kill_port(3000)
        if backend_log:
            backend_log.close()
        if frontend_log:
            frontend_log.close()
        if job_handle:
            try:
                ctypes.windll.kernel32.CloseHandle(job_handle)
            except Exception:
                pass


if __name__ == "__main__":
    main()
