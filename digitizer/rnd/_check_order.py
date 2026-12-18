r"""§6.397 / §6.398 — порядок проверки партии для эксперта: каталог выдачи (по листу — подкаталог) → ПОРЯДОК_ПРОВЕРКИ.tsv рядом с ним.

  _check_order.py OUT_DIR [--model sheet_check_v1.pkl] [--curve-model sheet_check_curve_v1.pkl] [--workers 6] [--tsv путь]

Оценка листа и кривых — `<stem>_check.json` (пишет прод, `cv.sheet_check` / `cv.sheet_check_curve`); где его нет — считается тем же
модулем `auto/sheet_check`. Колонка «смотреть первой» — кривая листа с наименьшей оценкой (§6.398).
"""
import sys, json, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


def one(args):
    d, model, cmodel = args
    from auto import sheet_check as SC
    nl = next(iter(sorted(d.glob("*_auto.nlgx"))), None)
    if nl is None:
        return None
    stem = nl.name[:-len("_auto.nlgx")]
    cj = d / f"{stem}_check.json"
    try:
        F = SC.features_dir(d, stem)
        emp = SC.empty_curves(F)                 # 18.12: пустая кривая — оценка 0 и листу, и кривой (и поверх старого _check.json)
        if cj.is_file():
            q = json.loads(cj.read_text(encoding="utf-8"))
            if q.get("curves") or not cmodel:
                pc = dict(q.get("curves") or {}); pc.update({n: 0.0 for n in emp})
                return d.name, stem, (0.0 if emp else q["p_all_ok"]), q.get("n", ""), pc
        p = SC.score(model, F)
        pc = SC.score_curves(cmodel, F); pc.update({n: 0.0 for n in emp})
        return (d.name, stem, p, F["sheet"]["n"], pc) if p is not None else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", default="sheet_check_v1.pkl")
    ap.add_argument("--curve-model", default="sheet_check_curve_v1.pkl")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tsv", default="")
    a = ap.parse_args()
    root = Path(a.out)
    dirs = sorted(p for p in root.iterdir() if p.is_dir())
    with ProcessPoolExecutor(a.workers) as ex:
        R = [r for r in ex.map(one, [(d, a.model, a.curve_model) for d in dirs], chunksize=8) if r]
    R.sort(key=lambda r: r[2])
    tsv = Path(a.tsv) if a.tsv else root.parent / "ПОРЯДОК_ПРОВЕРКИ.tsv"
    with open(tsv, "w", encoding="utf-8") as fh:
        fh.write("№\tкаталог\tлист\tкривых\tоценка «все кривые верны»\tсмотреть первой (оценка кривой)\n")
        for i, (d, s, p, n, pc) in enumerate(R, 1):
            w = min(pc.items(), key=lambda kv: kv[1]) if pc else None
            fh.write(f"{i}\t{d}\t{s}\t{n}\t{p:.3f}\t{(w[0] + f' ({w[1]:.2f})') if w else ''}\n")
    print(f"листов {len(R)} из {len(dirs)} → {tsv}")


if __name__ == "__main__":
    main()
