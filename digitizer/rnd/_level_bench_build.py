r"""_level_bench_build.py — то же, что `_level_bench.py build` (кривые выдачи с тем же именем в эталоне, порядок и поля прежние), но в несколько процессов: 20 мин → 4.
  _level_bench_build.py --dir F:/nds/output/taskS/rp_lvl/NSE30 --cache F:/nds/output/taskS/level_bench_nse30.pkl [--sheets outside_sheets.txt] [--procs 5]
"""
import sys, argparse, pickle, hashlib, os, time; from pathlib import Path; sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
from multiprocessing import Pool
import numpy as np


def one(job):
    sn, sh, q, d = job
    from extract_nlgx import extract, NULL
    from _multi_replica_probe import dense
    from auto import meta as M
    import decode_levels as DL
    stem = Path(q).stem; pd = Path(d) / f"{stem[:40]}_{hashlib.md5(stem.encode('utf-8')).hexdigest()[:8]}"
    got = next(pd.glob("*_auto.nlgx"), None) if pd.is_dir() else None
    if not got: return None
    mt = extract(str(q)); mw = {c["name"]: c for c in extract(str(got))["curves"]}; out = []
    for c in mt["curves"]:
        nm = c["name"]
        if M.mnem_root(nm) == "DA" or sum(1 for x in c["xs"] if x != NULL) < 50 or nm not in mw: continue
        w = mw[nm]; gd, td = dense(c), dense(w); gy = np.array(sorted(gd), np.int32); ty = np.array(sorted(td), np.int32); xsr = [(w["top_y"] + i, x) for i, x in enumerate(w["xs"]) if x != NULL]
        out.append(dict(set=sn, sheet=sh, name=nm, root=M.mnem_root(nm), res=DL.is_resistive(nm), chain=DL.build_family(mt, c),
                        gy=gy, gx=np.array([gd[y] for y in gy], np.float32), lt=list(c.get("segments") or []),
                        ty=ty, tx=np.array([td[y] for y in ty], np.float32), lw=list(w.get("segments") or []),
                        xy=np.array([y for y, _ in xsr], np.int32), xx=np.array([x for _, x in xsr], np.float32)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ts", default=r"F:/nds/output/taskS"); ap.add_argument("--dir", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--sheets", default=""); ap.add_argument("--procs", type=int, default=5); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args(); t0 = time.time()
    lst = lambda f: [l.strip() for l in (Path(a.ts) / f).read_text(encoding="utf-8").splitlines() if l.strip()]; SRC = {q.name: q for q in Path(r"F:\nds\projects\Archive").glob("*/wlg/*.nlgx")}
    J = [(sn, sh, str(SRC[sh]), a.dir) for sn, f in ((("вне", a.sheets),) if a.sheets else (("поле", "wellmap_sheets.txt"), ("сорт A", "holdoutA_sheets.txt"))) for sh in lst(f) if sh in SRC]; J = J[:a.limit] if a.limit else J; CUR, n = [], 0
    with Pool(a.procs) as p:
        for r in p.imap(one, J, chunksize=4):
            if r is not None: CUR += r; n += 1
    t = a.cache + ".tmp"; pickle.dump(CUR, open(t, "wb"), protocol=4); os.replace(t, a.cache); print(f"кривых в кэше {len(CUR)}, листов с выдачей {n} из {len(J)}, {time.time() - t0:.0f} с")


if __name__ == "__main__": main()
