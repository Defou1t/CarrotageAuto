r"""
auto/ — АВТОНОМНЫЙ image-first векторизатор каротажа (курс v2, см. ../ROADMAP_v2.md).

Принцип (durable, решение заказчика 2026-06-26): НЕ «проход по файлу со сглаживанием»
экспертной трассы. Скрипт САМ анализирует снимок (рамка → сколько линий и переходов
масштаба → карта AUTO/FLAG → 2D-обход штриха) и векторизует в nlgx + las. Эксперт ТОЛЬКО
проверяет финал и точечно разрешает помеченные (FLAG) узлы.

Конвейер:
    скан + имя файла + mnemonics.json
      → frame.detect_frame        (U0) границы треков / верх-низ / сетка — рамка ≠ линии
      → understand.understand     (U1) сколько линий, их цвет/толщина/поведение/start-end,
                                        сколько переходов масштаба у каждой
      → confidence.classify       (U2) по зонам: AUTO (разрешимо) / FLAG (эксперту)
      → trace2d.trace             2D-обход штриха для AUTO-бакета → трасса ~1px
      → emit.emit                 инъекция трасс в лёгкую рамку NeuraLOG → nlgx+bck (+las)

Пакет ПЕРЕИСПОЛЬЗУЕТ проверенные модули из ../digitizer (формат nlgx, QC, декодер уровней,
поведенческие приоры, маски структуры) — не дублируя их. Никакого torch/scipy/skimage:
чистый Python 3.14 + OpenCV/NumPy/Pillow (recall-модель — опциональный provider, см. config).
"""
import sys as _sys
from pathlib import Path as _Path

__version__ = "0.1.0"

# Консоль заказчика — cp1251 (Windows): любой вывод с '→'/не-кириллицей (а его в проекте много)
# валит print с UnicodeEncodeError. Принудительно переводим вывод в UTF-8 ОДИН раз при импорте
# пакета — покрывает все точки входа (pipeline/ui/prob/tests) и ad-hoc `python -c "import auto..."`.
# Защищаемся: у обёрнутого/перехваченного потока (pytest, StringIO) reconfigure может не быть.
for _stream in ("stdout", "stderr"):
    _s = getattr(_sys, _stream, None)
    try:
        if _s is not None and (getattr(_s, "encoding", "") or "").lower() != "utf-8":
            _s.reconfigure(encoding="utf-8", line_buffering=True)
    except (AttributeError, ValueError, OSError):
        pass
del _stream, _s

# numpy 2.3–2.4: `np.unique` от массива float без return_* теряет в памяти копию массива на КАЖДЫЙ вызов (28.12: обучение бустинга, где он
# зовётся на каждый признак, раздувалось с 4 до 54 ГБ и падало). Для float идём прежним путём — сортировкой; ответ побитово тот же.
try:
    import numpy as _np
    if _np.lib.NumpyVersion(_np.__version__) >= "2.3.0":
        import numpy.lib._arraysetops_impl as _au
        if hasattr(_au, "_unique_hash") and not getattr(_au._unique_hash, "no_leak", False):
            def _uh(ar, *args, _old=_au._unique_hash, **kw):
                return NotImplemented if getattr(getattr(ar, "dtype", None), "kind", "") in "fc" else _old(ar, *args, **kw)
            _uh.no_leak = True
            _au._unique_hash = _uh
except Exception:                                          # другая сборка numpy — остаёмся на его пути
    pass

# Bootstrap: проверенный фундамент лежит в соседнем ../digitizer как ПЛОСКИЕ модули
# (extract_nlgx, write_nlgx, dataset, decode_levels, behavior_priors, detect_masks, ...),
# которые импортируются по имени. Кладём их каталог на путь один раз (как делает ../run.py).
_DIGITIZER = _Path(__file__).resolve().parent.parent / "digitizer"
if _DIGITIZER.is_dir() and str(_DIGITIZER) not in _sys.path:
    _sys.path.insert(0, str(_DIGITIZER))

del _sys, _Path
