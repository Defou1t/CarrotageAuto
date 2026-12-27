r"""_review_page.py — набор для проверки ТОЛЬКО НАШИХ линий (27.12, просьба заказчика: на картинках «эталон + наша» их не различить).

Из `check.json` (`_expert_check.py`: листы, где наша линия и эталон расходятся) собирает папку:
  nlgx/NN_<лист>.nlgx    — итоговая выдача (FINAL) без изменений, скан подхватывается по пути внутри файла (F:\nds\projects\Archive);
  ПРОВЕРКА.html          — страница: скан + наши линии, обводка ошибок, выгрузка пометок в JSON (координаты — пиксели скана);
  sheets/NN/*.jpg, NN.js — плитки скана и линии. Страница открывается двойным щелчком, сервер не нужен.
Эталона в наборе нет: каждая кривая сверяется с ним, при совпадении > 50% строк сборка падает.

  _review_page.py --check F:/nds/output/check_2026-12-20/check.json --out F:/nds/output/review_2026-12-27 [--src F:/nds/output/taskS/rp_lvl/NSE29]
                  [--old F:/nds/output/final_2026-11/FINAL]   # вторая, прежняя версия линий: кнопка «Было раньше»
"""
import sys, argparse, json, shutil, os
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
for _p in (r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"):
    sys.path.insert(0, _p)
from pathlib import Path
import numpy as np
from extract_nlgx import extract, NULL
from auto import meta as M

GAP = 200      # как `dense`: разрыв длиннее не соединяем
JUMP = 150     # px между соседними точками: дальше — прыжок (пунктир), а не ход линии
TILE = 2000    # строк скана в плитке
WMAX = 1800    # ширина плитки


def points(c):
    return [(c["top_y"] + i, int(x)) for i, x in enumerate(c["xs"]) if x != NULL]


def runs(c):
    """→ (куски [y0, [x по строкам]], прыжки [y, x0, x1]); перенос шкалы (граница сегмента) — разрыв без пунктира"""
    P = points(c); ends = {int(e) for _, e, _ in (c.get("segments") or [])}
    R, J, cur = [], [], None
    for k, (y, x) in enumerate(P):
        if cur is not None:
            yp, xp = P[k - 1]; dy = y - yp
            if dy > GAP:
                cur = None
            elif abs(x - xp) > JUMP and dy <= 5:
                if yp not in ends:
                    J.append([yp, xp, x])
                cur = None
            else:
                cur[1] += [round(xp + (x - xp) * j / dy) for j in range(1, dy)]
        if cur is None:
            cur = [y, []]; R.append(cur)
        cur[1].append(x)
    return R, J


def depth_points(m):
    """[(y, глубина)] по сетке глубин; нет сетки — по концам оси"""
    da, dg = m.get("depth_axis") or {}, m.get("depth_grid") or {}
    a, b = da.get("top_y"), da.get("bottom_y"); d0, d1 = da.get("top_depth"), da.get("bottom_depth")
    if None in (a, b, d0, d1) or b <= a or d1 <= d0:
        return []
    ys = list(dg.get("ys") or []); st = dg.get("step_m") or 0
    if len(ys) > 2 and abs((len(ys) - 1) * st - (d1 - d0)) <= 0.51 * st and all(q > p for p, q in zip(ys, ys[1:])):
        return [[int(y), round(d0 + i * st, 3)] for i, y in enumerate(ys)]
    return [[int(a), d0], [int(b), d1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", default=r"F:/nds/output/check_2026-12-20/check.json")
    ap.add_argument("--out", default=r"F:/nds/output/review_2026-12-27")
    ap.add_argument("--only", default="", help="номера через запятую — для пробы")
    ap.add_argument("--src", default="", help="каталог другой выдачи (например taskS/rp_lvl/NSE29): те же листы, её линии вместо FINAL")
    ap.add_argument("--old", default="", help="каталог прежней выдачи: её линии — для сравнения, по кнопке «Было раньше»")
    a = ap.parse_args()
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    import _final_exif
    from dataset_build import find_image
    out = Path(a.out); (out / "nlgx").mkdir(parents=True, exist_ok=True); (out / "sheets").mkdir(exist_ok=True)
    J = json.load(open(a.check, encoding="utf-8")); only = {t for t in a.only.split(",") if t}
    index, njump = [], 0
    for m in J:
        tag, src, fin = m["tag"], Path(m["truth"]), Path(m["final"])
        index.append([tag, src.stem])
        if only and tag not in only:
            continue
        if a.src:
            from _segpath_var import sheet_dir
            fin = next(iter(sorted((Path(a.src) / sheet_dir(src)).glob("*_auto.nlgx"))), None)
            if fin is None:
                print(f"  {tag} {src.stem}: в {a.src} листа нет — пропуск"); index.pop(); continue
        ours, gt = extract(str(fin)), {c["name"]: dict(points(c)) for c in extract(str(src))["curves"]}
        img = find_image(src)
        p = (ours.get("img_path") or "").encode("cp1252", "replace").decode("cp1251", "replace")
        assert os.path.exists(p) or os.path.exists(ours.get("img_path") or ""), f"{tag}: скан из nlgx не найден: {p}"
        cur = []
        for c in ours["curves"]:
            if M.mnem_root(c["name"]) == "DA":
                continue
            P = dict(points(c)); T = gt.get(c["name"], {}); com = [y for y in P if y in T]
            assert not com or sum(P[y] == T[y] for y in com) <= 0.5 * len(com), f"{tag} {c['name']}: в выдаче линия эталона"
            r, j = runs(c); njump += len(j)
            cur.append({"n": c["name"], "r": r, "j": j})
        shutil.copy2(fin, out / "nlgx" / f"{tag}_{src.stem}.nlgx")
        im = Image.fromarray(np.ascontiguousarray(_final_exif.load_rgb(str(img)))).convert("RGB"); W, H = im.size
        d = out / "sheets" / tag; d.mkdir(exist_ok=True)
        w = min(W, WMAX); tiles = [[y, min(H, y + TILE)] for y in range(0, H, TILE)]
        for i, (y0, y1) in enumerate(tiles):
            im.resize((w, max(1, round((y1 - y0) * w / W))), Image.LANCZOS, box=(0, y0, W, y1)).save(d / f"{i:03d}.jpg", quality=72)
        del im
        old = []
        if a.old:
            from _segpath_var import sheet_dir
            q = next(iter(sorted((Path(a.old) / sheet_dir(src)).glob("*_auto.nlgx"))), None)
            for c in (extract(str(q))["curves"] if q else []):
                if M.mnem_root(c["name"]) != "DA":
                    r, j = runs(c); old.append({"n": c["name"], "r": r, "j": j})
        ys = [r[0] for c in cur for r in c["r"]]
        S = {"tag": tag, "name": src.stem, "W": W, "H": H, "tiles": tiles, "y0": min(ys) if ys else 0, "depth": depth_points(ours), "curves": cur, "old": old}
        (out / "sheets" / f"{tag}.js").write_text(f"window.SHEETS[{json.dumps(tag)}]=" + json.dumps(S, ensure_ascii=False, separators=(",", ":")) + ";",
                                                  encoding="utf-8")
        print(f"  {tag} {src.stem}: {W}×{H}, плиток {len(tiles)}, кривых {len(cur)}, прыжков {sum(len(c['j']) for c in cur)}" + (f" (было {sum(len(c['j']) for c in old)})" if old else ""))
    (out / "sheets" / "index.js").write_text(f"window.SET_ID={json.dumps(out.name)};window.INDEX=" + json.dumps(index, ensure_ascii=False) + ";", encoding="utf-8")
    shutil.copy2(Path(__file__).with_suffix(".html"), out / "ПРОВЕРКА.html")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"★ {out}: листов {len(index)}, прыжков {njump}, {size / 1e6:.0f} МБ")


if __name__ == "__main__":
    main()
