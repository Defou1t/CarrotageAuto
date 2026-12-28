r"""_io_prio.py — 28.12: приоритет ввода-вывода СВОИХ процессов прогонов. Планировщик (приоритет 7) запускает их с низким; рядом с плановой дефрагментацией
Windows на E: (HDD) они стоят с нулём процессора. Поднимает до обычного (2) приоритет ввода-вывода и памяти у python-процессов, чья командная строка
содержит один из шаблонов. Системных задач и чужих процессов не касается.
  _io_prio.py _final_run.py _trace_cache.py …"""
import sys, ctypes, subprocess, json; from ctypes import wintypes; sys.stdout.reconfigure(encoding="utf-8")
k, n = ctypes.windll.kernel32, ctypes.windll.ntdll; k.OpenProcess.restype = wintypes.HANDLE; n.NtSetInformationProcess.argtypes = n.NtQueryInformationProcess.argtypes = None


def prio(pid, cls=33, val=None):
    """приоритет ввода-вывода (33) или страниц памяти (39) процесса: прочитать или поставить"""
    h = k.OpenProcess(0x0200 | 0x0400, False, pid)
    if not h: return None
    v = ctypes.c_ulong(0 if val is None else val)
    r = n.NtSetInformationProcess(wintypes.HANDLE(h), cls, ctypes.byref(v), 4) if val is not None else n.NtQueryInformationProcess(wintypes.HANDLE(h), cls, ctypes.byref(v), 4, None)
    k.CloseHandle(wintypes.HANDLE(h)); return (r == 0) if val is not None else v.value if r == 0 else None


def own():
    """у себя: обычный приоритет ввода-вывода и памяти (приоритет процессора остаётся «ниже обычного», как дал планировщик)"""
    import os
    try: prio(os.getpid(), 33, 2); prio(os.getpid(), 39, 5)
    except Exception: pass


def main(pats):
    o = subprocess.run(["powershell.exe", "-NoProfile", "-Command", "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"], capture_output=True).stdout.decode("utf-8", "replace")
    P = json.loads(o or "[]")
    for p in P if isinstance(P, list) else [P]:
        c = p.get("CommandLine") or ""
        if any(q in c for q in pats) and "_io_prio.py" not in c:
            i = p["ProcessId"]; a = prio(i); ok = prio(i, 33, 2); prio(i, 39, 5); print(i, "ввод-вывод", a, "→", prio(i), "ок" if ok else "ОТКАЗ", c.split("-X utf8 ")[-1][:80])


if __name__ == "__main__": main(sys.argv[1:] or ["_final_run.py", "_trace_cache.py"])
