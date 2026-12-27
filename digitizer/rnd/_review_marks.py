r"""_review_marks.py — пометки заказчика со страницы `ПРОВЕРКА.html` → список «лист, кривая, строки, что не так» (§6.411).

Вход — `РАЗМЕТКА_<дата>_<время>.json` из Загрузок (без --marks берётся самый свежий). Координаты — пиксели скана, как у кривых nlgx.
Выход — `taskS/review_marks/<имя>.json`: [{stem, tag, curve, kind, note, y0, y1, d0, d1, fix: [[y, x], …] | null}]; одна пометка на две кривые — две записи.
Обводка («err») даёт промежуток строк, где наша кривая неверна; карандаш («fix») — ещё и верный ход: x по строкам, пропуски между точками — по прямой.

  _review_marks.py [--marks C:/Users/…/Downloads/РАЗМЕТКА_2026-12-28_1010.json] [--sheets F:/nds/output/review_2026-12-27/sheets]
"""
import sys, argparse, json
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
from pathlib import Path
from collections import Counter
import numpy as np

TS = Path("F:/nds/output/taskS")


def sheet(d, tag):
    s = (d / f"{tag}.js").read_text(encoding="utf-8"); return json.loads(s[s.index("=") + 1:].strip().rstrip(";"))


def fix_rows(p):
    """ход карандаша → [[y, x]] по строкам: при возврате вверх-вниз берётся среднее, между точками — прямая"""
    at = {}
    for (xa, ya), (xb, yb) in zip(p, p[1:] or p):
        for y in range(min(ya, yb), max(ya, yb) + 1): at.setdefault(y, []).append(xa if ya == yb else xa + (xb - xa) * (y - ya) / (yb - ya))
    return [[y, round(float(np.mean(v)), 1)] for y, v in sorted(at.items())]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--marks", default=""); ap.add_argument("--sheets", default="F:/nds/output/review_2026-12-27/sheets"); a = ap.parse_args()
    f = Path(a.marks) if a.marks else max(Path.home().joinpath("Downloads").glob("РАЗМЕТКА_*.json"), key=lambda q: q.stat().st_mtime, default=None)
    if f is None: raise SystemExit("в Загрузках нет РАЗМЕТКА_*.json")
    Z = json.loads(f.read_text(encoding="utf-8")); out, ok, bad = [], [], []
    for tag, v in sorted(Z["sheets"].items()):
        S = sheet(Path(a.sheets), tag); D = np.array(S["depth"] or [[0, np.nan]], float); dep = lambda y: round(float(np.interp(y, D[:, 0], D[:, 1])), 2) if len(D) > 1 else None; names = [c["n"] for c in S["curves"]]
        if S["name"] != Z["names"].get(tag): raise SystemExit(f"лист {tag}: в пометках «{Z['names'].get(tag)}», в папке «{S['name']}» — не тот набор")
        if v["ok"]: ok.append(tag)
        for m in v["marks"]:
            Y = [q[1] for q in m["p"]]
            for c in m["c"] or [None]:
                if c is not None and c not in names: raise SystemExit(f"лист {tag}: нет кривой «{c}»")
                out.append(dict(stem=S["name"], tag=tag, curve=c, kind=m["k"] or ("исправлено" if m["t"] == "fix" else "не указано"), note=m["note"], y0=min(Y), y1=max(Y), d0=dep(min(Y)), d1=dep(max(Y)), fix=fix_rows(m["p"]) if m["t"] == "fix" else None))
        for c in v["wrong"]:                                                                  # кривая целиком неверна
            q = next(q for q in S["curves"] if q["n"] == c); y0, y1 = min(r[0] for r in q["r"]), max(r[0] + len(r[1]) - 1 for r in q["r"]); bad.append((tag, c))
            out.append(dict(stem=S["name"], tag=tag, curve=c, kind="вся кривая", note="", y0=y0, y1=y1, d0=dep(y0), d1=dep(y1), fix=None))
    o = TS / "review_marks"; o.mkdir(exist_ok=True); g = o / f.name; g.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{f.name}: листов с пометками {len(Z['sheets'])}, без замечаний {len(ok)}, кривых неверно целиком {len(bad)}, записей {len(out)} → {g}"); print("  по видам:", dict(Counter(r["kind"] for r in out)))
    for r in out: print(f"  {r['tag']} {r['stem'][:44]:44s} {str(r['curve'])[:22]:22s} {r['kind']:14s} строки {r['y0']}–{r['y1']}" + (f" ({r['d0']}–{r['d1']} м)" if r["d0"] is not None else "") + (f", ход {len(r['fix'])} строк" if r["fix"] else "") + (f" — {r['note']}" if r["note"] else ""))


if __name__ == "__main__": main()
