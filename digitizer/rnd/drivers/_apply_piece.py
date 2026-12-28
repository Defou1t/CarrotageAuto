"""§6.418 (lc_vote) + §6.419 (piece): ручки по умолчанию выкл. — emit, config, joint_trace, _trace_cache. apply_piece.py [каталог] — без каталога правит прод"""
import sys; from pathlib import Path
R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"F:/nds/Auto")
def ed(p, pairs):
    f = R / p; s = f.read_bytes().decode("utf-8"); nl = "\r\n" if "\r\n" in s else "\n"
    for a, b in pairs:
        a, b = a.replace("\n", nl), b.replace("\n", nl); assert s.count(a) == 1, (p, s.count(a), a[:80]); s = s.replace(a, b)
    f.write_bytes(s.encode("utf-8")); print("ок", p)
ed("auto/joint_trace.py", [
    ('def candidates(rgb, slots, frame, lines, path, seg_path, edges_of):\n', 'def candidates(rgb, slots, frame, lines, path, seg_path, edges_of, looks=None):\n'),
    ('        r["Q"] = embed(net, sub, r["T"])\n', '''        r["Q"] = embed(net, sub, r["T"])
        if looks is not None:                                                               # §6.419: вид дорожки — выбору по кускам (`auto/piece.py`)
            from .piece import looks as _lk
            looks.append(_lk(P, r["T"], r["V"], r["Q"], y0, x0, tr[t], len(sl)))
''')])
ed("auto/emit.py", [
    ('''        new = JT.candidates(rgb, slots, frame, lines, path, seg,
                            lambda names: [v for n in names for _, f in fam.get(n, []) for s in f for v in (s["x_left"], s["x_right"])])
''', '''        looks = []
        new = JT.candidates(rgb, slots, frame, lines, path, seg,
                            lambda names: [v for n in names for _, f in fam.get(n, []) for s in f for v in (s["x_left"], s["x_right"])], looks=looks)
'''),
    ('''        t2.extra = list(getattr(traces, "extra", None) or []) + new
''', '''        t2.extra = list(getattr(traces, "extra", None) or []) + new; t2.looks = looks
'''),
    ('''        _header_swap_pass(_hsp, model, mapping, _get_rgb, Path(frame_nlgx).name, out, stem)
    written, wrote_ifd = [], set()
''', '''        _header_swap_pass(_hsp, model, mapping, _get_rgb, Path(frame_nlgx).name, out, stem)
    # §6.418: голосование решений совместного ведения поверх готовой линии слота (`auto/trace_vote.py`)
    _lvt = float(getattr(_cvp0, "lc_vote", 0.0) or 0.0)
    if _lvt > 0:
        from . import trace_vote as _TV
        _vl = _TV.sheet(mapping, getattr(traces, "extra", None), model.get("curves", []), meta_mod.mnem_root, _lvt)
        if _vl:
            (Path(out) / f"{stem}_vote.json").write_text(json.dumps(_vl, ensure_ascii=False), encoding="utf-8")
    # §6.419: куски — линия берёт верный ход другого найденного пути там, где ушла на чужую (`auto/piece.py`); последней правкой трассы, до записи
    _pcp = getattr(_cvp0, "piece", "") or ""
    if _pcp:
        _piece_pass(_pcp, float(getattr(_cvp0, "piece_tau", 0.1)), float(getattr(_cvp0, "piece_jump", 30.0)), float(getattr(_cvp0, "piece_price", 200.0)),
                    int(getattr(_cvp0, "piece_passes", 2)), model, mapping, traces, Path(frame_nlgx).name, out, stem)
    written, wrote_ifd = [], set()
'''),
    ('''def _slot_tracks(slots, frame):
''', '''def _piece_pass(spec, tau, jump, price, passes, model, mapping, traces, sheet_name, out, stem):
    """§6.419: выбор по кускам (auto/piece.py). Вид дорожек — `traces.looks` (совместное ведение); нет его или модели — линии как есть.
    Журнал замен — в `<stem>_piece.json`."""
    from . import line_choice as LC, piece as PC
    path, LK = PC.resolve(spec, sheet_name), getattr(traces, "looks", None)
    if path is None:
        LC._announce(f"⚠ выбор по кускам ({spec}) НЕ включён: нет модели — линии как есть")
        return
    if not LK:
        return
    J, old = [], []
    for L, tr in list(traces or []) + list(getattr(traces, "alt", None) or []) + list(getattr(traces, "extra", None) or []):
        if len(tr) >= 50:
            y = np.array(sorted(tr)); c = getattr(L, "joint", None); (J if c is not None else old).append((y, np.array([tr[v] for v in y.tolist()], float), -1 if c is None else int(c["set"]), c))
    lines, full = {}, {}
    for c in model.get("curves", []):
        name = c["name"]
        if name not in mapping or meta_mod.mnem_root(name) == "DA":
            continue
        tr = mapping[name][1]; w = LC.dense_tr({c["top_y"] + i: int(round(tr[c["top_y"] + i])) for i in range(c["n_rows"]) if (c["top_y"] + i) in tr})
        if len(w) >= 50:
            y = np.array(sorted(w)); lines[name] = (PC.arr(y, [w[v] for v in y.tolist()], int(y[0]), int(y[-1] - y[0] + 1)), int(y[0])); full[name] = tr
    try:
        clf, log, was = PC.load(path), [], dict(lines)
        for k in range(passes):
            new, lg = PC.sheet(lines, J + old, LK, clf, tau, jump, price)
            if not new:
                break
            lines = {n: (new.get(n, W), y0) for n, (W, y0) in lines.items()}; log += [dict(q, step=k) for q in lg]
        new, lg = PC.law(lines, LK); lines = {n: (new.get(n, W), y0) for n, (W, y0) in lines.items()}; log += lg      # T1 ≤ T2
    except Exception as e:
        LC._announce(f"⚠ выбор по кускам: {type(e).__name__}: {e} — линии как есть")
        return
    for name, (W, y0) in lines.items():
        q = np.flatnonzero(W != was[name][0]); q = q[~np.isnan(W[q])]
        if len(q):
            mapping[name] = (mapping[name][0], {**full[name], **{int(i) + y0: float(W[i]) for i in q}})
    if log:
        (Path(out) / f"{stem}_piece.json").write_text(json.dumps(log, ensure_ascii=False), encoding="utf-8")


def _slot_tracks(slots, frame):
''')])
ed("auto/config.py", [('''    lc_clean: str = ""
''', '''    lc_clean: str = ""
    # §6.418: ГОЛОСОВАНИЕ РЕШЕНИЙ (`auto/trace_vote.py`) — где два решения совместного ведения согласны против линии слота, а третье её не держит,
    #   берётся их ход; число — наибольшая доля строк линии, которую можно заменить (1 — без предела; 0 — выкл.). Повтор гасит сам (`lcvote=` — только явно).
    lc_vote: float = 0.0
    # §6.419: КУСКИ (`auto/piece.py`) — линия берёт верный ход другого найденного пути там, где ушла на чужую. Модель: файл в auto/models, путь или "oof:<каталог>";
    #   "" — выкл. Модель прогнозирует выигрыш окна (доля строк, избавленных от лишнего); берутся окна с прогнозом > piece_tau, новый шаг > piece_jump px
    #   стоит piece_price строк; проходов piece_passes. ⚠ ДО A/B — "". Повтор гасит сам (`piece=` — только явно).
    piece: str = ""
    piece_tau: float = 0.1
    piece_jump: float = 30.0
    piece_price: float = 200.0
    piece_passes: int = 2
''')])
ed("digitizer/rnd/_trace_cache.py", [
    ('''"lcclean": ("lc_clean", str),''', '''"lcclean": ("lc_clean", str), "lcvote": ("lc_vote", float),
               "piece": ("piece", str), "piecetau": ("piece_tau", float), "piecejump": ("piece_jump", float), "pieceprice": ("piece_price", float), "piecepass": ("piece_passes", int),   # §6.419: выбор по кускам; "oof:<каталог>"
               "linesfrom": ("lines_from", str),        # §6.419: хвост повтора — линии готового режима (каталоги через «+», первый, где лист есть) вместо имён, выбора, объездов'''),
    ('''            cfg.cv.lc_clean = ""                  # §6.415 — только явно `lcclean=`
''', '''            cfg.cv.lc_clean = ""                  # §6.415 — только явно `lcclean=`
            cfg.cv.lc_vote = 0.0                  # §6.418 — только явно `lcvote=`
            cfg.cv.piece = ""                     # §6.419 — только явно `piece=`
'''),
    ('''            _buf = io.StringIO()
            try:
                from auto import line_choice as _LCw
''', '''            if getattr(cfg.cv, "lines_from", ""):
                _hook_lines(E, cfg.cv.lines_from)
            _buf = io.StringIO()
            try:
                from auto import line_choice as _LCw
'''),
    ('''def cmd_replay(''', '''def _hook_lines(E, dirs):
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


def cmd_replay('''),
    ('''                _ac = c.get("alt_conf")              # ⚠ 3-й круг''', '''                if cfg.cv.piece:                     # §6.419: вид дорожек листа — из файлов стенда (карты и отпечатки вне фолда)
                    from _piece import look_raw
                    from auto.piece import looks as _plk
                    traces.looks = [_plk(*l) for l in (look_raw(sheet_dir(n), shifted=True) or [])]
                _ac = c.get("alt_conf")              # ⚠ 3-й круг''')])
