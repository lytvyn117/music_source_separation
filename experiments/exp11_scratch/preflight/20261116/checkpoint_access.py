"""Read-only native Windows access checks for baseline and disposable bundles."""
from ctypes import WinDLL, get_last_error, wintypes
from pathlib import Path
import inspect
import json
import os
import subprocess
import tempfile

PREFLIGHT = Path(__file__).resolve().parent
EXP10 = PREFLIGHT.parents[2] / "exp10_scratch"
BASELINE = EXP10 / "runs" / "exp10_seed909"


def open_win32(path, directory):
    kernel = WinDLL("kernel32", use_last_error=True)
    open_file = kernel.CreateFileW
    open_file.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                          wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    open_file.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = open_file(str(path), 0x80000000, 7, None, 3, 0x02000000 if directory else 0, None)
    if handle == wintypes.HANDLE(-1).value:
        return get_last_error()
    kernel.CloseHandle(handle)
    return 0


def probe(path, directory):
    result = {"generic_read_share_all_win32": open_win32(path, directory)}
    try:
        if directory:
            result["listing"] = sorted(os.listdir(path))
        else:
            with path.open("rb") as stream:
                result["first_4_bytes_hex"] = stream.read(4).hex()
    except OSError as exc:
        result["error"] = {"type": type(exc).__name__, "errno": exc.errno, "winerror": exc.winerror}
    return result


def main():
    old = BASELINE / "checkpoints" / "step_006000"
    c = EXP10 / "preflight" / "c" / "checkpoints" / "step_000006"
    fresh = PREFLIGHT / "resume_a"
    new = fresh / "checkpoints" / "step_000001"
    directories = {"old_numbered_parent": old.parent, "old_numbered_bundle": old,
                   "historical_preflight_bundle": c, "new_numbered_parent": new.parent,
                   "new_numbered_bundle": new}
    files = {"old_numbered_metadata": old / "provenance.json", "old_numbered_weights": old / "state.pt",
             "old_alias": BASELINE / "latest.pt", "new_numbered_metadata": new / "provenance.json",
             "new_numbered_weights": new / "state.pt", "new_alias": fresh / "latest.pt"}
    print(json.dumps({
        "account": subprocess.check_output(["whoami"], text=True).strip(),
        "mkdtemp_creation": next(line.strip() for line in inspect.getsource(tempfile.mkdtemp).splitlines()
                                 if "_os.mkdir" in line),
        "directories": {k: probe(p, True) for k, p in directories.items()},
        "files": {k: probe(p, False) for k, p in files.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
