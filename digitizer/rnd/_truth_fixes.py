r"""Поправки эталона по проверке заказчика (16.12) — архив заказчика не меняется, мера применяет поправки при счёте.

`taskS/truth_fixes.json`: {лист nlgx: {"swap": [[имя A, имя B], ...], "src": ..., "sure": bool}}.
`apply(model, sheet_name)` меняет местами поле "name" у кривых эталона (трассы, сегменты уровня — как у эксперта; цепочка масштабов
строится по новому имени). Без файла / без листа — ничего не меняется. TRUTH_FIXES=0 в окружении — выключить (сверка со старым счётом).
"""
import json, os
from pathlib import Path

FIX = Path(r"F:/nds/output/taskS/truth_fixes.json")
_F = None


def fixes():
    global _F
    if _F is None:
        _F = {}
        if os.environ.get("TRUTH_FIXES", "1") != "0" and FIX.is_file():
            _F = {k: v for k, v in json.loads(FIX.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    return _F


def apply(model, sheet_name):
    f = fixes().get(Path(str(sheet_name)).name)
    if not f:
        return model
    for a, b in f.get("swap", []):
        ca = [c for c in model.get("curves", []) if c["name"] == a]
        cb = [c for c in model.get("curves", []) if c["name"] == b]
        if len(ca) == 1 and len(cb) == 1:
            ca[0]["name"], cb[0]["name"] = b, a
    return model
