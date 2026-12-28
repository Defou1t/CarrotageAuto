r"""_trace_cache.py — КЭШ ТРАСС: полный пайплайн ОДИН раз на лист, дальше правки раскладки/выбора пути — повтором `emit` (§6.218, 25.09).

ЗАЧЕМ (аудит §6.217). Профиль листа: `emit` — 2% времени (2 с из 95), 62% — построчные вызовы селектора. A/B правок,
меняющих только раскладку или выбор пути (§6.206, §6.213 частично, §6.215 целиком), гоняли весь пайплайн ~40 ч.
Кэш хранит ровно то, что `emit_into_frame` получает от ведения: трассы прод-пути, трассы декодера (`.alt`), флаг
предгейта (`.alt_gated`), рамку. Повтор `emit` на кэше — секунды на лист. И второе: это СТЕНД, ТОЖДЕСТВЕННЫЙ
ОТГРУЗКЕ ниже точки кэша — расхождения «пул против файла» (§6.123, §6.141, §6.210) здесь невозможны по построению.

  build  — собрать кэш: пайплайн прод-конфигурации с ДЕКОДЕРОМ НА ВСЕХ ЛИСТАХ (`rowdec_slot_all`, `rowdec_slot_len`
           > 0, чтобы `.alt` был и за предгейтом); `emit` перехвачен и не пишет выдачу. Шарды, партии ≤ 6 ч,
           пропуск готовых (`<кэш>/<каталог листа>.pkl`).
  replay — повторить `emit_into_frame` с ручками режима (`--mode ИМЯ:ключ=зн,…`, ключи ниже) → `<out>/<ИМЯ>/<каталог
           листа>/<скан>_auto.nlgx`, как у `_trace_prod_ab.py` (счёт — тем же `_name_cost_prod.py`).
Ключи режима повтора (только то, что действует ПОСЛЕ ведения): rdpick, rdmodel, kspick, slotlen, slotall, slotgeom,
sib, gate, slot (модель раскладки), order. ⛔ Ключи ведения (kslots, rdpeak, rddir, seq, softfg, …) требуют НОВОГО кэша —
повтор отказывается.

  <ComfyUI>\python_embeded\python.exe _trace_cache.py build --sheets wellmap_sheets.txt --cache F:/nds/output/taskS/tcache --shard 0/4
  <ComfyUI>\python_embeded\python.exe _trace_cache.py replay --sheets wellmap_sheets.txt --cache F:/nds/output/taskS/tcache \
        --out F:/nds/output/taskS/rp_names --mode G: --mode N:slotgeom=1
"""
import sys, io, argparse, contextlib, pickle, hashlib, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, r"F:\nds\Auto")
sys.path.insert(0, r"F:\nds\Auto\digitizer")
sys.path.insert(0, r"F:\nds\Auto\digitizer\rnd")
from pathlib import Path
import numpy as np
from dataset_build import find_image

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["build", "replay", "upgrade", "redec"])
ap.add_argument("--src", default="", help="§6.247 upgrade/redec: исходный кэш (для upgrade — v1, для redec — v2)")
ap.add_argument("--ts", default=r"F:/nds/output/taskS")
ap.add_argument("--sheets", required=True, help="список листов (имена nlgx), относительно --ts или абсолютный")
ap.add_argument("--cache", default=r"F:/nds/output/taskS/tcache")
ap.add_argument("--out", default="")
ap.add_argument("--mode", action="append", default=[])
ap.add_argument("--shard", default="0/1")
ap.add_argument("--max-hours", type=float, default=0.0)
ap.add_argument("--fast", action="store_true", help="сборка с ускоренным селектором `_seq_fast` (выдача побайтно та же, §6.218)")
ap.add_argument("--seq", default="", help="чекпойнт селектора для сборки (пусто = прод `seq_model`); путь с каталогом — как есть (§6.220)")
ap.add_argument("--wlg-roots", nargs="+", default=[r"F:\nds\projects\Archive"])
ap.add_argument("--seg-mask", default="", help="§6.345 (redec): «веса.pt:m» — карта декодера × (m + (1 − m)·сеть туши `auto.ink_seg`)")
ap.add_argument("--oracle-mask", type=float, default=0.0, help="§6.345 (redec): ОРАКУЛ — карта декодера × (m + (1 − m)·[≤ 4 px от кривой "
                "эталона листа]), m — значение ключа; только замер потолка сегментации туши")
ap.add_argument("--conf", default="", help="§6.240: сайдкар уверенности декодера (`_dec_conf.py`) — в повторе даётся emit как `traces.alt_conf`")
ap.add_argument("--resume", action="store_true", help="08.11 (отключения питания): повтор пропускает лист, у которого во всех режимах есть "
                "выдача и метка `_replay_ok.txt` с ТЕМ ЖЕ описанием режима (пишется после удачного emit)")
ap.add_argument("--knob", action="append", default=[], help="§6.236: ручка ВЕДЕНИЯ для сборки, `имя=значение` (пишется в кэш)")
ap.add_argument("--extra-cache", nargs="*", default=[], help="§6.287: кэши другого декода — их пути даются выбору трассы "
                "(`traces.extra`) как дополнительные кандидаты, по порядку; `каталог|поле` (по умолчанию alt; extra — у redec с "
                "`rowdec_extra_thr`); ведение и раскладка — из --cache")
a = ap.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parent)); from _io_prio import own as _own; _own()   # 28.12: рядом с дефрагментацией E: низкий приоритет ввода-вывода = простой
TS = Path(a.ts)
CACHE = Path(a.cache)
T0 = time.time()

# ── конфигурация ВЕДЕНИЯ, под которую собирается кэш (прод + декодер на всех листах) ────────────
WM = str(TS / "rowdec_wellmap.json").replace("\\", "/")
TRACE_KNOBS = dict(row_decoder="auto5", rowdec_wellmap=WM, rowdec_slot_all=True, rowdec_slot_len=0.18,
                   rowdec_ink_seg="",       # ⚠ 26.10: прод-маска туши (§6.345) в кэш не идёт — маска стенда только `redec --seg-mask`
                   line_span_frame=0.0)     # ⚠ 16.12: размах до рамки (§6.407, прод) — нынешние кэши без него; включать `--knob line_span_frame=0.05`
if a.seq:                                  # ★ §6.220: кэш под ДРУГИМ селектором (ключ ведения, пишется в кэш)
    TRACE_KNOBS["seq_model"] = a.seq
for _kv in a.knob:                         # ★ §6.236: прочие ручки ведения — тип по умолчанию в Config
    # ⛔ 27.09 (разбор): прежде тип угадывался по тексту, и `False` оставался строкой — bool('False') включал ручку
    from auto.config import Config as _Cfg
    # ⚠ ошибка ручки — КОД 64 (драйвер считает его фатальным: не перезапускать шард 40 раз и не считать пустой кэш)
    def _knob_fail(msg):
        print(msg, file=sys.stderr); sys.exit(64)
    _k, _, _v = _kv.partition("=")
    if not hasattr(_Cfg().cv, _k):
        _knob_fail(f"⛔ --knob {_k!r}: такой ручки в Config нет")
    _d = getattr(_Cfg().cv, _k)
    try:
        if isinstance(_d, bool):
            if _v.lower() not in ("1", "0", "true", "false", "yes", "no"):
                raise ValueError("ждал 1/0/true/false")
            TRACE_KNOBS[_k] = _v.lower() in ("1", "true", "yes")
        elif isinstance(_d, int):
            TRACE_KNOBS[_k] = int(_v)
        elif isinstance(_d, float):
            TRACE_KNOBS[_k] = float(_v)
        else:
            TRACE_KNOBS[_k] = _v
    except ValueError as _e:
        _knob_fail(f"⛔ --knob {_k}={_v!r}: {_e}")


def sheet_dir(n):
    return f"{n.stem[:40]}_{hashlib.md5(n.stem.encode('utf-8')).hexdigest()[:8]}"


def sheet_list():
    p = Path(a.sheets) if Path(a.sheets).is_absolute() else TS / a.sheets
    want = [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    src = {}
    for r in a.wlg_roots:
        for q in Path(r).glob("*/wlg/*.nlgx"):
            src.setdefault(q.name, q)
    got = [src[w] for w in want if w in src]
    if len(got) < len(want):
        print(f"⚠ разметки не найдено для {len(want) - len(got)} листов из {len(want)}")
    i, n = map(int, a.shard.split("/"))
    got = sorted(got, key=lambda q: q.name)
    return got[i::n] if n > 1 else got


def pack(tr):
    """{row: x} → (int64 rows в порядке ВСТАВКИ, float64 xs) — порядок и значения восстанавливаются точно"""
    return (np.fromiter(tr.keys(), np.int64, len(tr)), np.fromiter(tr.values(), np.float64, len(tr)))


def unpack(t):
    rows, xs = t
    return dict(zip(rows.tolist(), xs.tolist()))


def cmd_build():
    from auto import pipeline as P, emit as E
    from auto.config import Config
    CACHE.mkdir(parents=True, exist_ok=True)
    grab = {}

    def fake_emit(sheet, traces, out, stem, rgb=None, frame_nlgx=None, mnemonics_path=None, image=None, las=False, cv=None):
        grab["v"] = dict(
            traces=[(L, pack(tr)) for L, tr in traces],
            alt=None if getattr(traces, "alt", None) is None else [(L, pack(tr)) for L, tr in traces.alt],
            alt_gated=bool(getattr(traces, "alt_gated", True)),
            alt_conf=getattr(traces, "alt_conf", None),       # §6.240 (кэши до 27.09 — без него; тогда сайдкар `--conf`)
            # §6.287: пути доп. порогов пиков (`cv.rowdec_extra_thr`) — кандидаты выбора трассы; повтор отдаёт их emit
            extra=None if getattr(traces, "extra", None) is None else [(L, pack(tr)) for L, tr in traces.extra],
            frame=sheet.frame, stem=stem, image=str(image), frame_nlgx=str(frame_nlgx),
            trace_knobs=dict(TRACE_KNOBS),
            # ★ §6.247 (кэш v2): всё, что берёт `rowdec.trace_auto` из листа, — для пересчёта ОДНОГО декодера (`redec`)
            lines=list(sheet.lines), k_slots=dict(getattr(sheet, "k_slots", None) or {}),
            meta=getattr(sheet, "meta", None))
        return {}
    E.emit = fake_emit                       # pipeline зовёт emit_mod.emit — перехват без правки прод-кода
    if a.fast:
        import _seq_fast
        _seq_fast.install()
    sheets = sheet_list()
    done = skip = fail = perm = 0
    # ⛔ 26.09 (аудит): прежде упавший лист молча выпадал — `build` выходил кодом 0, супервизор считал шард готовым, и лист
    #   не пересчитывался никогда (кэш 1433 из 1434). Теперь: падение пишется в `_failed.txt`; лист, упавший уже ДВАЖДЫ, дальше
    #   пропускается (постоянный); при новых падениях — код 3, супервизор перезапустит, и лист получит вторую попытку.
    FAILED = CACHE / "_failed.txt"
    prev = [l.split("\t")[0] for l in FAILED.read_text(encoding="utf-8").splitlines()] if FAILED.exists() else []
    print(f"★ СБОРКА КЭША: листов в шарде {len(sheets)}, конфигурация ведения {TRACE_KNOBS}")
    for n in sheets:
        dst = CACHE / (sheet_dir(n) + ".pkl")
        if dst.exists():
            skip += 1
            continue
        if prev.count(n.name) >= 2:
            perm += 1
            continue
        img = find_image(n)
        if not img:
            fail += 1; print(f"  {n.stem[:44]} нет скана")
            with open(FAILED, "a", encoding="utf-8") as fh:
                fh.write(f"{n.name}\tнет скана\n")
            continue
        cfg = Config()
        for k, v in TRACE_KNOBS.items():
            setattr(cfg.cv, k, v)
        cfg.out = CACHE / "_scratch"
        grab.clear()
        t = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                P.run(str(img), frame_nlgx=str(n), cfg=cfg, stages=False)
        except Exception as e:
            fail += 1; print(f"  {n.stem[:44]} ПАДЕНИЕ {type(e).__name__}: {e}")
            with open(FAILED, "a", encoding="utf-8") as fh:
                fh.write(f"{n.name}\t{type(e).__name__}: {str(e)[:200]}\n")
            continue
        tmp = dst.with_suffix(".tmp")
        pickle.dump(grab["v"], open(tmp, "wb"), protocol=4)
        tmp.replace(dst)
        done += 1
        print(f"  {n.stem[:44]:<46} {time.time() - t:5.0f} с  трасс {len(grab['v']['traces'])}, "
              f"декодер {len(grab['v']['alt']) if grab['v']['alt'] is not None else '—'}, гейт {grab['v']['alt_gated']}")
        if a.max_hours and (time.time() - T0) / 3600 > a.max_hours:
            print(f"★ ПАРТИЯ ОКОНЧЕНА ({(time.time() - T0) / 3600:.1f} ч) — выхожу кодом 75"); sys.exit(75)
    print(f"★ ГОТОВО: собрано {done}, уже было {skip}, падений {fail}, постоянных (≥ 2 попыток) {perm}")
    if fail:
        sys.exit(3)


REPLAY_KEYS = {"rdpick": ("rowdec_pick", int), "rdmodel": ("rowdec_pick_model", str), "kspick": ("rowdec_k_slots_pick", str),
               "slotlen": ("rowdec_slot_len", float), "slotall": ("rowdec_slot_all", lambda v: bool(int(v))),
               "slotfill": ("rowdec_slot_fill", lambda v: bool(int(v))),
               "dedup": ("rowdec_dedup", float),
               "refill": ("rowdec_refill", lambda v: bool(int(v))),
               "slotgeom": ("slot_template_geom", lambda v: bool(int(v))), "sib": ("slot_sib", float),
               "gapfill": ("rowdec_gapfill", int), "confveto": ("rowdec_conf_veto", float),
               "conftake": ("rowdec_conf_take", float),
               "gate": ("slot_gate", str), "slot": ("slot_model", str), "order": ("slot_order", str),
               "levelink": ("level_ink", str),          # ★ 03.10 (§6.266): уровни масштаба по скану; "oof:<каталог>" — замер
               "levelshift": ("level_shift", lambda v: bool(int(v))),   # ★ 03.10 (§6.267): сдвиговые цепочки по участкам
               "levelcut": ("level_cut", str),          # ★ 23.10 (§6.340): сеть «обруб у края» для канала модели уровня; "oof:<каталог>"
               "namestyle": ("name_style", str),        # ★ 04.10 (§6.273): имена по стилю линии; "oof:<каталог>" — замер
               "lcsegfam": ("line_choice_segfam", str),   # §6.350: сеть туши по семействам; "oof:<каталог>"
               "lcseg": ("line_choice_seg", str),        # ★ 29.10 (§6.348): сеть туши для признака выбора трассы; "oof:<каталог>"
               "linechoice": ("line_choice", str),      # ★ 04.10 (§6.280): выбор трассы для слота; "oof:<каталог>" — замер
               "nsafter": ("name_style_after", lambda v: bool(int(v))),   # ★ 04.10 (§6.286): имена по стилю ещё раз после выбора
               "joint": ("joint_trace", str), "jointseg": ("joint_seg", str), "lcset": ("lc_joint_set", float), "lcclean": ("lc_clean", str), "lcvote": ("lc_vote", float),
               "piece": ("piece", str), "piecetau": ("piece_tau", float), "piecejump": ("piece_jump", float), "pieceprice": ("piece_price", float), "piecepass": ("piece_passes", int),   # §6.419: выбор по кускам; "oof:<каталог>"
               "linesfrom": ("lines_from", str),        # §6.419: хвост повтора — линии готового режима (каталоги через «+», первый, где лист есть) вместо имён, выбора, объездов   # §6.415: «δP:запас»; §6.411: совместное ведение; "oof:<каталог>" — фолд скважины
               "detour": ("detour", str),               # §6.355: объезды; "oof:<каталог>" — модель фолда листа
               "detourseg": ("detour_seg", str),        # §6.355: сеть туши признаков объездов; "oof:<каталог>"
               "detourtau": ("detour_tau", float),
               "detourjump": ("detour_jump", float),    # §6.355: запрет прыжка куска кандидата > G px
               "spikeseg": ("spike_seg", str),          # §6.356: уколы — сеть туши; "oof:<каталог>" — сеть фолда скважины листа
               "spikets": ("spike_ts", float),
               "spiketc": ("spike_tc", float),
               "spikelong": ("spike_long", int),        # §6.356: и отлёты 4…N строк
               "levelsegvote": ("level_segvote", float),   # §6.357: один уровень на отрезок трассы между прыжками (J)
               "lcnodup": ("lc_nodup", float),          # §6.359: выбор трассы без дублей — порог доли совпавших строк
               "lcnoduptau": ("lc_nodup_tau", float),   # §6.359: мин. P замены у слота-дубля
               "lcnoduprule": ("lc_nodup_rule", str),   # §6.359: кого переносить — p / sum
               "lcnodupnames": ("lc_nodup_names", float),   # §6.361: имена раздвинутых пар по стилю (порог P порядка)
               "lcnoduparb": ("lc_nodup_arb", str),     # §6.363: модель арбитра раздвигания (oof:<каталог>)
               "lcnoduparbm": ("lc_nodup_arb_m", float),   # §6.363: запас арбитра (< 0 — из модели)
               "hdrswap": ("header_swap", str)}        # §6.386: обмен имён по цвету шапки — JSON {лист: {имя: цвет}}


def _hook_lines(E, dirs):
    """§6.419: повтор хвоста — вместо выбора трассы берутся готовые линии прежнего режима; имена по стилю, объезды и обмен по шапке в описании режима не задавать"""
    from extract_nlgx import extract, NULL
    from auto import meta as M

    def ready(spec, model, mapping, traces, get_gray, get_rgb, sheet_name, out, stem, **kw):
        f = next((q for d in dirs.split("+") for q in sorted((Path(d) / Path(out).name).glob("*_auto.nlgx"))[:1]), None)
        if f is None:
            raise RuntimeError(f"нет готовых линий: {Path(out).name}")
        own = {c["name"]: c for c in extract(str(f))["curves"]}; L = next((v[0] for v in mapping.values()), None); mapping.clear()
        for c in model.get("curves", []):
            w = own.get(c["name"])
            tr = {w["top_y"] + i: x for i, x in enumerate(w["xs"]) if x != NULL} if w and M.mnem_root(c["name"]) != "DA" else None
            if tr:
                mapping[c["name"]] = (L, tr)
        return []
    E._line_choice_pass = ready


def cmd_replay():
    from auto import emit as E, trace2d as T
    from auto.config import Config
    modes = []
    a.mode_specs = [(s.partition(":")[0], s.partition(":")[2]) for s in a.mode]
    for spec in a.mode:
        nm, _, tail = spec.partition(":")
        kw = {}
        for part in filter(None, tail.split(",")):
            k, _, v = part.partition("=")
            if k not in REPLAY_KEYS:
                sys.exit(f"⛔ режим {nm!r}: ключ {k!r} меняет ВЕДЕНИЕ или не известен — нужен новый кэш, повтор не годится")
            kw[k] = v
        modes.append((nm, kw))
    sheets = sheet_list()
    stat = {nm: [0, 0] for nm, _ in modes}
    conf_missing = {nm: 0 for nm, _ in modes}
    # ⛔ 27.09 (разбор, 2-й круг): прежний маркер снимается сразу — прерванный повтор не оставит «готово» от прошлого
    try:
        (Path(a.out) / "_replay_done.json").unlink(missing_ok=True)
    except PermissionError:
        pass                                              # ⛔ 17.10: шарды стартуют разом — соседний шард уже удаляет файл
    CONF = {}
    for cf in ([a.conf] if a.conf else []):
        # ⚠ 27.09 (разбор, 3-й круг): сначала ТОЧНЫЙ файл; шарды — только свои (`<stem>_<i>of<N>.pkl`): прежний шаблон
        #   `conf_tcache_*of*` ловил и `conf_tcache_hold_*`
        import re as _re
        _p = Path(cf)
        parts = [_p] if _p.exists() else sorted(q for q in _p.parent.glob(_p.stem + "_*of*.pkl")
                                                  if _re.fullmatch(_re.escape(_p.stem) + r"_\d+of\d+\.pkl", q.name))
        if not parts:
            sys.exit(f"⛔ --conf {cf}: сайдкара нет")
        for part in parts:
            CONF.update(pickle.load(open(part, "rb")))
    if a.conf:
        print(f"★ уверенность декодера: {len(CONF)} листов из {a.conf}")
    SPEC = dict(a.mode_specs); resumed = 0; _k = 0; _pk = _hold = 0.0
    from _final_run import _mem

    def _ok(nm, n):                                       # 08.11: лист этого режима уже выдан тем же описанием режима
        d = Path(a.out) / nm / sheet_dir(n); mk = d / "_replay_ok.txt"
        try:
            return mk.read_text(encoding="utf-8") == SPEC[nm] and any(d.glob("*_auto.nlgx"))
        except OSError:
            return False
    for n in sheets:
        if a.resume and all(_ok(nm, n) for nm, _ in modes):
            for nm, _ in modes:
                stat[nm][0] += 1
            resumed += 1
            continue
        src = CACHE / (sheet_dir(n) + ".pkl")
        if not src.exists():
            for nm, _ in modes:
                stat[nm][1] += 1
                for old in (Path(a.out) / nm / sheet_dir(n)).glob("*_auto.nlgx"):   # A6: иначе счёт возьмёт выдачу прошлого повтора
                    old.unlink()
            continue
        c = pickle.load(open(src, "rb"))
        prod = [(L, unpack(t)) for L, t in c["traces"]]
        alt0 = None if c["alt"] is None else [(L, unpack(t)) for L, t in c["alt"]]
        for nm, kw in modes:
            cfg = Config()
            for k, v in c["trace_knobs"].items():
                setattr(cfg.cv, k, v)
            cfg.cv.rowdec_slot_len, cfg.cv.rowdec_slot_all = 0.0, False      # умолчание режима повтора = прод до §6.213
            cfg.cv.slot_template_geom = False     # ★ 25.09: имена §6.215 включены в прод; повтор без `slotgeom=1` — как A/B до них
            cfg.cv.rowdec_slot_fill = False       # ★ 26.09: §6.223 включена в прод; повтор без `slotfill=1` — как до неё
            cfg.cv.rowdec_conf_veto = 0.0         # ★ 27.09: §6.240 включено в прод; повтор без `confveto=0.8` — как до него
            cfg.cv.rowdec_conf_take = 0.0         #   (и `conftake=` — только явно)
            cfg.cv.rowdec_gapfill = 0
            cfg.cv.level_ink = ""                 # ★ 03.10: §6.266 — повтор без `levelink=` — прежний декодер оборотов
            cfg.cv.level_shift = False            # ★ 03.10: §6.267 — только явно `levelshift=1`
            cfg.cv.level_cut = ""                 # ★ 23.10: §6.340 — только явно `levelcut=`
            cfg.cv.name_style = ""                # ★ 04.10: §6.273 — только явно `namestyle=`
            cfg.cv.line_choice = ""               # ★ 04.10: §6.280 — только явно `linechoice=`
            cfg.cv.line_choice_seg = ""           # ★ 29.10: §6.348 — только явно `lcseg=`
            cfg.cv.line_choice_segfam = ""        # §6.350 — только явно `lcsegfam=`
            cfg.cv.name_style_after = False       # ★ 04.10: §6.286 — только явно `nsafter=1`
            cfg.cv.joint_trace = ""               # §6.411 — только явно `joint=`
            cfg.cv.lc_joint_set = 0.0             # §6.411 — только явно `lcset=`
            cfg.cv.lc_clean = ""                  # §6.415 — только явно `lcclean=`
            cfg.cv.lc_vote = 0.0                  # §6.418 — только явно `lcvote=`
            cfg.cv.piece = ""                     # §6.419 — только явно `piece=`
            cfg.cv.detour = ""                    # §6.355 — только явно `detour=` (и `detourseg=`, `detourtau=`)
            cfg.cv.spike_seg = ""                 # §6.356 — только явно `spikeseg=`
            cfg.cv.level_segvote = 0.0            # §6.357 — только явно `levelsegvote=`
            cfg.cv.lc_nodup = 0.0                 # §6.359 — только явно `lcnodup=`
            cfg.cv.lc_nodup_tau = 0.05
            cfg.cv.lc_nodup_rule = "p"
            cfg.cv.lc_nodup_names = 0.0
            cfg.cv.lc_nodup_arb = ""
            cfg.cv.lc_nodup_arb_m = -1.0
            cfg.cv.header_swap = ""               # §6.386 — только явно `hdrswap=`
            for k, v in kw.items():
                attr, conv = REPLAY_KEYS[k]
                setattr(cfg.cv, attr, conv(v))
            # ── эмуляция решений `trace2d.trace_auto` по кэшу (см. trace2d.py: gated / slot_all / want_both) ──
            p = cfg.cv
            slot_len = float(getattr(p, "rowdec_slot_len", 0.0) or 0.0)
            gated = c["alt_gated"]
            alt = alt0 if (gated or (slot_len > 0 and getattr(p, "rowdec_slot_all", False))) else None
            pick = int(getattr(p, "rowdec_pick", 0) or 0)
            want_both = pick > 0 or bool(getattr(p, "rowdec_pick_model", "") or "") or slot_len > 0
            if alt is not None and not want_both:
                traces = alt
            elif alt is None:
                traces = prod
            else:
                traces = T._WithAlt(prod); traces.alt = alt; traces.alt_gated = gated
                if c.get("extra") is not None and not a.extra_cache:     # §6.287: кэш с путями второго порога
                    traces.extra = [(L, unpack(t)) for L, t in c["extra"]]
                if a.extra_cache:                    # §6.287: пути других декодов — только кандидатами выбора трассы
                    _ex = []
                    for _spec in a.extra_cache:
                        _dir, _, _fld = _spec.partition("|")
                        _xp = Path(_dir) / src.name
                        if _xp.exists():
                            _xc = pickle.load(open(_xp, "rb"))
                            _ex += [(L, unpack(t)) for L, t in (_xc.get(_fld or "alt") or [])]
                    traces.extra = _ex
                if cfg.cv.piece:                     # §6.419: вид дорожек листа — из файлов стенда (карты и отпечатки вне фолда)
                    from _piece import look_raw
                    from auto.piece import looks as _plk
                    traces.looks = [_plk(*l) for l in (look_raw(sheet_dir(n), shifted=True) or [])]
                _ac = c.get("alt_conf")              # ⚠ 3-й круг: пустой список у листа без трасс декодера — не «нет»
                traces.alt_conf = _ac if _ac is not None else CONF.get(src.name)
                # ⛔ 27.09 (разбор, 2-й круг): вето/взятие без уверенности молча не работают — такие листы считаются
                if alt and (p.rowdec_conf_veto > 0 or p.rowdec_conf_take > 0) and (
                        traces.alt_conf is None or len(traces.alt_conf) != len(alt)):
                    conf_missing[nm] += 1
            out = Path(a.out) / nm / sheet_dir(n)
            out.mkdir(parents=True, exist_ok=True)
            (out / "_replay_ok.txt").unlink(missing_ok=True)
            for old in out.glob("*_auto.nlgx"):
                old.unlink()
            if getattr(cfg.cv, "lines_from", ""):
                _hook_lines(E, cfg.cv.lines_from)
            _buf = io.StringIO()
            try:
                from auto import line_choice as _LCw
                _LCw._SAID.clear()                        # 27.12: предупреждения проходов («⚠ … НЕ включено», сбой прохода) — по каждому листу
                with contextlib.redirect_stdout(_buf):
                    E.emit_into_frame(traces, c["frame_nlgx"], c["frame"], out, c["stem"], cfg.mnemonics,
                                      image=c["image"], las=False, cv=cfg.cv)
                stat[nm][0] += 1
                _oom = any(k in _buf.getvalue() for k in ("MemoryError", "Unable to allocate", "out of memory"))      # 28.12: проход отпал от нехватки памяти — лист не готов, его повторит `--resume`
                if any(out.glob("*_auto.nlgx")) and not _oom:          # 08.11: метка готовности — для `--resume` после отключения питания
                    (out / "_replay_ok.txt").write_text(SPEC[nm], encoding="utf-8")
            except Exception as e:
                stat[nm][1] += 1; print(f"  {n.stem[:44]} {nm} ПАДЕНИЕ {type(e).__name__}: {e}")
            _w = [q.strip() for q in _buf.getvalue().splitlines() if "⚠" in q]
            if _w:                                        # раньше они терялись вместе с выводом: проход мог отпасть молча
                print(f"  {n.stem[:44]} {nm} предупреждения: " + " | ".join(_w)[:400])
        c = prod = alt0 = traces = alt = None; _k += 1; _pk = max(_pk, _mem()); _hold = _mem(True)      # 28.12: кэш видеокарты входит в выделенную память процесса — отдаём после листа
        if _k % 25 == 0:
            print(f"  {_k} листов; память: пик {_pk:.1f}, после листа {_hold:.1f} ГБ")
    for nm, (ok, bad) in stat.items():
        print(f"★ ПОВТОР {nm}: память пик {_pk:.1f}, после листа {_hold:.1f} ГБ; выдано {ok}, пропущено/упало {bad} из {len(sheets)}" + (f" (готовых с прошлого раза {resumed})" if resumed else ""))
    # ⛔ 27.09 (разбор): маркер ПОЛНОГО повтора — драйверы и `_replay_sweep --skip-replay` верят ему, а не наличию каталога
    import json as _json
    _mk = Path(a.out) / "_replay_done.json"
    _mk.parent.mkdir(parents=True, exist_ok=True)
    complete = all(bad == 0 for _, bad in stat.values()) and not any(conf_missing.values())
    _mk.write_text(_json.dumps({"modes": {nm: spec for nm, spec in a.mode_specs}, "sheets": len(sheets),
                                "stat": {nm: v for nm, v in stat.items()}, "conf": a.conf,
                                "conf_missing": conf_missing, "complete": complete}, ensure_ascii=False), encoding="utf-8")
    if any(conf_missing.values()):
        print(f"⛔ уверенности декодера нет для листов режимов с вето/взятием: {conf_missing} — вето там молча выключено; "
              f"нужен сайдкар `--conf` (`_dec_conf.py`)", file=sys.stderr)
        sys.exit(4)


def cmd_upgrade():
    """§6.247: кэш v1 → v2 без ведения. Конвейер идёт до понимания листа (U0/U1, K слотов), ведение подменяется пустым —
    берутся `lines`, `k_slots`, `meta`; трассы, декодер и остальное — из исходного кэша как есть. Понимание детерминировано,
    поэтому поля те же, что дала бы полная сборка (сверяется `redec` без правок против декодера исходного кэша)."""
    from auto import pipeline as P, trace2d as T2
    from auto.config import Config
    SRCC = Path(a.src)
    CACHE.mkdir(parents=True, exist_ok=True)
    grab = {}
    orig = T2.trace_auto

    def fake_trace(rgb, sheet, p=None):
        grab["sheet"] = sheet
        raise _Stop()

    class _Stop(Exception):
        pass
    T2.trace_auto = fake_trace
    P.trace2d.trace_auto = fake_trace
    done = skip = fail = 0
    for n in sheet_list():
        dst = CACHE / (sheet_dir(n) + ".pkl"); src = SRCC / (sheet_dir(n) + ".pkl")
        if dst.exists():
            skip += 1; continue
        if not src.exists():
            fail += 1; print(f"  {n.stem[:44]} нет в исходном кэше"); continue
        c = pickle.load(open(src, "rb"))
        if "lines" in c:                # уже v2 (собран кодом с 28.09) — копия как есть
            tmp = dst.with_suffix(".tmp"); pickle.dump(c, open(tmp, "wb"), protocol=4); tmp.replace(dst)
            done += 1; continue
        cfg = Config()
        for k, v in c["trace_knobs"].items():
            setattr(cfg.cv, k, v)
        cfg.out = CACHE / "_scratch"
        grab.clear()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                P.run(c["image"], frame_nlgx=c["frame_nlgx"], cfg=cfg, stages=False)
        except _Stop:
            pass
        except Exception as e:
            fail += 1; print(f"  {n.stem[:44]} ПАДЕНИЕ {type(e).__name__}: {e}"); continue
        sh = grab.get("sheet")
        if sh is None:
            fail += 1; continue
        c.update(lines=list(sh.lines), k_slots=dict(getattr(sh, "k_slots", None) or {}), meta=getattr(sh, "meta", None))
        tmp = dst.with_suffix(".tmp"); pickle.dump(c, open(tmp, "wb"), protocol=4); tmp.replace(dst)
        done += 1
        if a.max_hours and (time.time() - T0) / 3600 > a.max_hours:
            print("★ ПАРТИЯ ОКОНЧЕНА — выхожу кодом 75"); sys.exit(75)
    T2.trace_auto = orig
    print(f"★ UPGRADE: дополнено {done}, уже было {skip}, ошибок {fail}")
    if fail:
        sys.exit(3)


def cmd_redec():
    """§6.247: пересчитать ОДИН декодер по кэшу v2 прод-кодом (`rowdec.trace_auto`) с ручками `--knob`; прод-путь, рамка,
    всё прочее — из исходного кэша. Решение «вести ли декодер» — как в `trace2d.trace_auto` (предгейт / slot_all)."""
    from types import SimpleNamespace
    from auto import rowdec as RD, trace2d as T2, imaging as im, frame as FR
    from auto.config import Config
    SRCC = Path(a.src)
    CACHE.mkdir(parents=True, exist_ok=True)
    done = skip = fail = v1 = 0
    for n in sheet_list():
        dst = CACHE / (sheet_dir(n) + ".pkl"); src = SRCC / (sheet_dir(n) + ".pkl")
        if dst.exists():
            skip += 1; continue
        if not src.exists():
            fail += 1; print(f"  {n.stem[:44]} нет в исходном кэше"); continue
        c = pickle.load(open(src, "rb"))
        if "lines" not in c:
            v1 += 1; fail += 1; print(f"  {n.stem[:44]} кэш v1 — сначала upgrade"); continue
        knobs = dict(c["trace_knobs"]); knobs.update({k: v for k, v in TRACE_KNOBS.items() if k not in (
            "row_decoder", "rowdec_wellmap", "rowdec_slot_all", "rowdec_slot_len") or k not in knobs})
        cfg = Config()
        cfg.cv.rowdec_ink_seg = ""                       # ⚠ 26.10: прод-маска туши (§6.345, сеть на всех скважинах) — не в redec;
        for k, v in knobs.items():                       #   маска стенда — только --seg-mask (вне фолда)
            setattr(cfg.cv, k, v)
        p = cfg.cv
        sheet = SimpleNamespace(lines=c["lines"], frame=c["frame"], meta=c["meta"], k_slots=c["k_slots"])
        if a.oracle_mask > 0:                            # §6.345: оракул — пики декодера только у туши кривых эталона
            from extract_nlgx import extract as _ex
            from _multi_replica_probe import dense as _dn
            _G = [_dn(cv_) for cv_ in _ex(str(c["frame_nlgx"]))["curves"]]

            def _mask(prob, y0_, x0_, _G=_G, m_=a.oracle_mask):
                M = np.zeros(prob.shape, np.float32)
                H_, W_ = prob.shape
                for g_ in _G:
                    for y_, x_ in g_.items():
                        r_ = int(y_) - y0_; c_ = int(round(x_)) - x0_
                        if 0 <= r_ < H_ and -4 <= c_ < W_ + 4:
                            M[r_, max(0, c_ - 4):max(0, min(W_, c_ + 5))] = 1.0
                return prob * (m_ + (1.0 - m_) * M)
            p.rowdec_prob_mask = _mask
        try:
            rgb = im.load_rgb(c["image"])
            if getattr(c["frame"], "row_shift", None) is not None:
                rgb = FR.apply_row_shift(rgb, c["frame"].row_shift)
            if a.seg_mask:                               # §6.345: сеть туши оцифрованных кривых гасит карту декодера
                from auto import ink_seg as _IS
                _sp, _, _sm = a.seg_mask.rpartition(":")
                if Path(_sp).is_dir():                   # вне фолда: сеть, не видевшая скважину листа; иначе — на всех
                    import json as _js
                    _fo = _js.loads((Path(_sp) / "folds.json").read_text(encoding="utf-8")).get(n.parent.parent.name)
                    _sp = str(Path(_sp) / (f"f{_fo}.pt" if _fo is not None else "all.pt"))

                def _smask(prob, y0_, x0_, _rgb=rgb, _sp=_sp, _m=float(_sm)):
                    sg = _IS.prob_map(_rgb, y0_, y0_ + prob.shape[0], x0_, x0_ + prob.shape[1], _sp)
                    if sg.shape != prob.shape:
                        sg2 = np.zeros(prob.shape, np.float32); sg2[:sg.shape[0], :sg.shape[1]] = sg; sg = sg2
                    return sg if _m < 0 else prob * (_m + (1.0 - _m) * sg)     # §6.349: m < 0 — пути по карте сети вместо карты декодера
                p.rowdec_prob_mask = _smask
            slot_len = float(getattr(p, "rowdec_slot_len", 0.0) or 0.0)
            gated = T2._pregate_ok(sheet, p)
            alt = None
            if getattr(p, "row_decoder", "") and (gated or (slot_len > 0 and getattr(p, "rowdec_slot_all", False))):
                with contextlib.redirect_stdout(io.StringIO()):
                    alt = RD.trace_auto(rgb, sheet, p)
        except Exception as e:
            fail += 1; print(f"  {n.stem[:44]} ПАДЕНИЕ {type(e).__name__}: {e}"); continue
        new = dict(c)
        new["alt"] = None if alt is None else [(L, pack(tr)) for L, tr in alt]
        new["alt_conf"] = getattr(alt, "conf", None) if alt is not None else None
        _ex = getattr(alt, "extra", None) if alt is not None else None      # §6.287: пути второго порога пиков
        new["extra"] = None if _ex is None else [(L, pack(tr)) for L, tr in _ex]
        new["alt_gated"] = bool(gated)
        new["trace_knobs"] = knobs
        tmp = dst.with_suffix(".tmp"); pickle.dump(new, open(tmp, "wb"), protocol=4); tmp.replace(dst)
        done += 1
        del rgb
        if a.max_hours and (time.time() - T0) / 3600 > a.max_hours:
            print("★ ПАРТИЯ ОКОНЧЕНА — выхожу кодом 75"); sys.exit(75)
    print(f"★ REDEC: пересчитано {done}, уже было {skip}, ошибок {fail} (кэш v1 без полей листа: {v1}); ручки {TRACE_KNOBS}")
    if fail:
        sys.exit(3)


from auto import imaging as _IMG                 # §6.352: кэши стендов собраны по скану БЕЗ разворота EXIF и без починки
_IMG.EXIF_TRANSPOSE = False                      #   TIFF в emit — повтор / сборка / пересчёт читают так же (база A/B не сдвигается)

{"build": cmd_build, "replay": cmd_replay, "upgrade": cmd_upgrade, "redec": cmd_redec}[a.cmd]()
