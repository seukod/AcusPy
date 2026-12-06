# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.25.1,<0.26",
#     "numpy<2",
#     "librosa",
#     "pyyaml",
#     "pretty_midi",
#     "pedalboard==0.9.21",
#     "basic-pitch",
#     "demucs",
#     "mir_eval",
#     "setuptools<81",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import sys
    import warnings
    from pathlib import Path
    import matplotlib.pyplot as plt 
    import numpy as np
    import marimo as mo

    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    warnings.filterwarnings("ignore", message=r"pkg_resources is deprecated as an API.*")

    from src import DemucsTranscriber, available_devices, get_audio_pipeline, get_note_pipeline
    from src.hito3 import DATA_DIR, RESULTS_DIR, list_track_groups, read_rows
    from src.hito3_benchmark import (
        condition_means,
        make_runner,
        merge_runs,
        pre_vs_raw_counts,
        read_meta,
        run_benchmark,
        track_done,
        track_table,
    )

    return (
        DATA_DIR,
        DemucsTranscriber,
        RESULTS_DIR,
        available_devices,
        condition_means,
        get_audio_pipeline,
        get_note_pipeline,
        list_track_groups,
        make_runner,
        merge_runs,
        mo,
        np,
        plt,
        pre_vs_raw_counts,
        read_meta,
        read_rows,
        run_benchmark,
        track_done,
        track_table,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # 01 · Benchmark 2×2 del bajo en BabySlakh

    Pregunta: **¿la mejora del PRE-DSP observada en el Hito 2 se mantiene en todos los tracks?**

    Es el benchmark del notebook 09 del Hito 2 (mismas 4 variantes, métricas y referencia
    transpuesta −12 semitonos), pero sobre los 19 tracks evaluables del catálogo del 00 en vez
    de uno a la vez.

    1. **Corrida:** separa y transcribe cada track y escribe un CSV por track en
       `results/hito3/benchmark_bajo/`. Es reanudable: al volver a correr omite los tracks hechos
       y reintenta los que fallaron. Al terminar une todo en `results/hito3/benchmark_bajo.csv`.
    2. **Análisis:** lee `benchmark_bajo.csv` del disco, así que funciona sin el dataset.

    La lógica vive en `src/hito3_benchmark.py`. Como script:

    ```
    python notebooks/hito_03/01_benchmark_bajo_babyslakh.py -- --run [--device cuda] [--duration N] [--tracks A,B]
    python notebooks/hito_03/01_benchmark_bajo_babyslakh.py -- --merge-only
    ```

    Sin `--duration` se evalúa cada track completo. Sin `--run` ni `--merge-only` solo imprime
    el resumen del CSV que ya existe.
    """)
    return


@app.cell
def _(RESULTS_DIR):
    BENCH_DIR = RESULTS_DIR / "benchmark_bajo"
    BENCH_CSV = RESULTS_DIR / "benchmark_bajo.csv"
    MIDI_DIR = RESULTS_DIR / "midi"
    return BENCH_CSV, BENCH_DIR, MIDI_DIR


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 1 · Corrida

    Usa los presets de bajo congelados en el 00 y guarda los MIDI de cada variante en
    `results/hito3/midi/` (fuera de git, los usa el 03). Una carpeta guarda una sola
    configuración: si cambias la duración, borra `benchmark_bajo/` o la corrida se niega a mezclar.
    """)
    return


@app.cell
def _(DATA_DIR, list_track_groups):
    evaluable_bass = ([g for g in list_track_groups("bass") if g.evaluable]
                      if DATA_DIR.is_dir() else [])
    return (evaluable_bass,)


@app.cell
def _(BENCH_DIR, DATA_DIR, available_devices, evaluable_bass, mo, track_done):
    _hechos = sum(track_done(BENCH_DIR / f"{g.track_id}.csv") for g in evaluable_bass)
    tracks_ui = mo.ui.multiselect(options=[g.track_id for g in evaluable_bass],
                                  label="Tracks (vacío = todos)")
    full_ui = mo.ui.switch(value=True, label="Track completo")
    duration_ui = mo.ui.number(start=5, stop=600, value=30, label="Duración (s) si no es completo")
    device_ui = mo.ui.dropdown(options=available_devices(), value="cpu", label="Dispositivo Demucs")
    run_button = mo.ui.run_button(label="Correr benchmark")
    merge_button = mo.ui.run_button(label="Solo unir CSV")
    mo.vstack([
        mo.md(
            f"**{len(evaluable_bass)}** tracks evaluables · **{_hechos}** ya hechos en "
            f"`benchmark_bajo/`." if evaluable_bass else
            f"No encuentro BabySlakh en `{DATA_DIR}`: no se puede correr, pero sí unir CSV y analizar."
        ),
        mo.hstack([tracks_ui, full_ui, duration_ui, device_ui], wrap=True, justify="start"),
        mo.hstack([run_button, merge_button], justify="start"),
    ])
    return device_ui, duration_ui, full_ui, merge_button, run_button, tracks_ui


@app.cell
def _(
    device_ui,
    duration_ui,
    full_ui,
    merge_button,
    mo,
    run_button,
    tracks_ui,
):
    cli = mo.app_meta().mode == "script"
    if cli:
        _args = mo.cli_args()
        opts = {
            "run": "run" in _args, "merge_only": "merge-only" in _args,
            "device": str(_args.get("device", "cpu")),
            "duration": float(_args["duration"]) if _args.get("duration", "") != "" else None,
            "tracks": [t.strip() for t in str(_args.get("tracks", "")).split(",") if t.strip()],
        }
    else:
        opts = {
            "run": run_button.value, "merge_only": merge_button.value, "device": device_ui.value,
            "duration": None if full_ui.value else float(duration_ui.value),
            "tracks": list(tracks_ui.value),
        }
    return cli, opts


@app.cell
def _(
    BENCH_CSV,
    BENCH_DIR,
    DemucsTranscriber,
    MIDI_DIR,
    cli,
    evaluable_bass,
    get_audio_pipeline,
    get_note_pipeline,
    make_runner,
    merge_runs,
    mo,
    opts,
    run_benchmark,
):
    run_result = None

    def _merge():
        if not any(BENCH_DIR.glob("*.csv")):
            return mo.md(f"No hay CSV por track en `{BENCH_DIR.name}/` todavía.")
        merge_runs(BENCH_DIR, BENCH_CSV)
        return mo.md(f"CSV unido en `results/hito3/{BENCH_CSV.name}`.")

    if opts["merge_only"]:
        _out = _merge()
        run_result = {"merge_only": True}
    elif not opts["run"]:
        _out = mo.md("Pulsa **Correr benchmark** o **Solo unir CSV**. El análisis de abajo usa el CSV que ya existe.")
    elif not evaluable_bass:
        _out = mo.callout(mo.md("No hay dataset: no se puede correr el benchmark."), kind="warn")
    else:
        _ids = {g.track_id for g in evaluable_bass}
        _unknown = sorted(set(opts["tracks"]) - _ids)
        _selected = [g for g in evaluable_bass if not opts["tracks"] or g.track_id in opts["tracks"]]
        if _unknown:
            _out = mo.callout(mo.md(f"Tracks no evaluables o inexistentes: {', '.join(_unknown)}."), kind="danger")
        else:
            _engine = DemucsTranscriber(device=opts["device"])
            _runner = make_runner(_engine, get_audio_pipeline("Bass"), get_note_pipeline("Bass"),
                                  midi_dir=MIDI_DIR, quiet=True)
            _ventana = "completo" if opts["duration"] is None else f"{opts['duration']:g} s"
            try:
                if cli:
                    print(f"Benchmark: {len(_selected)} tracks · {_ventana} · {opts['device']}", flush=True)
                    _status = run_benchmark(_selected, _runner, BENCH_DIR, duration=opts["duration"],
                                            device=opts["device"], log=lambda m: print(m, flush=True))
                else:
                    with mo.status.progress_bar(total=len(_selected), title=f"Benchmark ({_ventana})") as _bar:
                        _status = run_benchmark(_selected, _runner, BENCH_DIR, duration=opts["duration"],
                                                device=opts["device"],
                                                log=lambda m: _bar.update(subtitle=m))
            except ValueError as _exc:
                if cli:
                    raise SystemExit(f"Error: {_exc}")
                _out = mo.callout(mo.md(f"**No se corrió:** {_exc}"), kind="danger")
            else:
                _errores = {t: s for t, s in _status.items() if s.startswith("error")}
                run_result = {"status": _status}
                _resumen = (f"{sum(s == 'ok' for s in _status.values())} corridos · "
                            f"{sum(s == 'omitido' for s in _status.values())} omitidos (ya hechos) · "
                            f"{len(_errores)} con error")
                if cli:
                    print(_resumen)
                    for _t, _s in _errores.items():
                        print(f"  {_t}: {_s}")
                _out = mo.vstack([
                    mo.md(_resumen),
                    mo.ui.table([{"Track": t, "Error": s} for t, s in _errores.items()], selection=None)
                    if _errores else mo.md(""),
                    _merge(),
                ])
    if cli and opts["merge_only"]:
        print(f"CSV unido en {BENCH_CSV}")
    _out
    return (run_result,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 2 · Resultados

    Todo lo que sigue lee `results/hito3/benchmark_bajo.csv`. Las medias usan solo los tracks
    con las 4 variantes sin error, así todas salen del mismo conjunto. `ΔF_no` es la variante
    menos `Raw stem` del mismo track, igual que en el 09.
    """)
    return


@app.cell
def _(BENCH_CSV, BENCH_DIR, mo, read_meta, read_rows, run_result):
    _ = run_result  # re-lee el CSV después de cada corrida
    mo.stop(not BENCH_CSV.is_file(),
            mo.md(f"Aún no existe `results/hito3/{BENCH_CSV.name}`. Corre el benchmark o une los CSV."))
    bench_rows = read_rows(BENCH_CSV)
    bench_meta = read_meta(BENCH_DIR)
    return bench_meta, bench_rows


@app.cell
def _(bench_meta, bench_rows, mo):
    _tracks = sorted({r["track_id"] for r in bench_rows})
    _errores = sorted({r["track_id"] for r in bench_rows if r["estado"].startswith("error")})
    _config = bench_meta.get("config", {})
    _dur = _config.get("duracion_s")
    _ventana = ("track completo" if _dur is None
                else f"{_dur:g} s desde {_config.get('inicio_s', 0):g} s")
    _segundos = bench_meta.get("segundos_por_track", {})
    _versiones = ", ".join(f"{k} {v}" for k, v in bench_meta.get("versiones", {}).items())
    mo.md(
        f"**{len(_tracks)}** tracks en el CSV · con error: {', '.join(_errores) or 'ninguno'}  \n"
        f"Ventana: {_ventana} · "
        f"dispositivo `{bench_meta.get('dispositivo', '?')}` · {_versiones or 'versiones sin registrar'}  \n"
        f"Cómputo: {sum(_segundos.values()) / 60:.1f} min en total, "
        f"{(sum(_segundos.values()) / len(_segundos)) if _segundos else 0:.1f} s por track · "
        f"última actualización {bench_meta.get('fecha', '?')}"
    )
    return


@app.cell
def _(bench_rows, cli, condition_means, mo, pre_vs_raw_counts):
    means = condition_means(bench_rows)
    pre_counts = pre_vs_raw_counts(bench_rows)
    if cli:
        print(f"\nMedias por variante (n = {means[0]['n']} tracks completos)")
        for _m in means:
            print(f"  {_m['Variante']:20s} " + "  ".join(f"{k}={_m[k]:.3f}" for k in ("F_no", "F", "P_no", "R_no")))
        print(f"Pre-DSP only vs Raw stem (F_no): {pre_counts['mejoran']} mejoran · "
              f"{pre_counts['empeoran']} empeoran · {pre_counts['empatan']} empatan "
              f"de {pre_counts['n']} · ΔF_no media {pre_counts['ΔF_no media']:+.4f}")
    mo.vstack([
        mo.md("### Media por variante"),
        mo.ui.table([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()} for m in means],
                    selection=None),
        mo.md(
            f"### Pre-DSP only frente a Raw stem\n\n"
            f"De **{pre_counts['n']}** tracks, **{pre_counts['mejoran']}** mejoran en F_no, "
            f"**{pre_counts['empeoran']}** empeoran y **{pre_counts['empatan']}** empatan. "
            f"ΔF_no media: **{pre_counts['ΔF_no media']:+.4f}**."
            if pre_counts["n"] else "### Pre-DSP only frente a Raw stem\n\nNo hay tracks con ambas variantes."
        ),
    ])
    return


@app.cell
def _(bench_rows, mo, track_table):
    _rows = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
             for r in track_table(bench_rows)]
    mo.vstack([
        mo.md("### Tabla por track × variante"),
        mo.ui.table(_rows, selection=None, page_size=20, show_download=True),
    ])
    return


@app.cell
def _(RESULTS_DIR, bench_rows, cli, np, plt):
    _conds = [("raw", "Raw"), ("pre", "Pre-DSP"), ("post", "Post-DSP"), ("prepost", "Pre + Post")]
    _colores = {"raw": "#2a78d6", "pre": "#eb6834", "post": "#6c9be0", "prepost": "#b84318"}

    _by_track = {}
    for _r in bench_rows:
        if _r["estado"] == "ok" and _r["F_no"] is not None:
            _by_track.setdefault(_r["track_id"], {})[_r["condicion"]] = _r["F_no"]

    _tracks = sorted(_t for _t, _v in _by_track.items() if len(_v) == 4)

    fig_resumen, (_ax_box, _ax_bar) = plt.subplots(1, 2, figsize=(12, 4.6))

    # Panel izquierdo: Boxplot + puntos por condición
    _data = [[_by_track[_t][_k] for _t in _tracks] for _k, _ in _conds]
    _bp = _ax_box.boxplot(
        _data,
        tick_labels=[_lbl for _, _lbl in _conds],
        patch_artist=True,
        medianprops={"color": "#0b0b0b", "linewidth": 1.6},
        widths=0.5,
    )
    for _i, (_patch, (_k, _)) in enumerate(zip(_bp["boxes"], _conds), start=1):
        _patch.set_facecolor(_colores[_k])
        _patch.set_alpha(0.35)
        _vals = _data[_i - 1]
        _jitter = np.linspace(-0.08, 0.08, len(_vals))
        _ax_box.scatter(_i + _jitter, _vals, color=_colores[_k], s=22, alpha=0.85, zorder=3)
    _ax_box.set(title=f"F_no por variante ({len(_tracks)} tracks)", ylabel="F_no (onset)", ylim=(-0.03, 0.95))

    # Panel derecho: Barras horizontales de ΔF_no (Pre-DSP - Raw)
    _deltas = sorted(((_by_track[_t]["pre"] - _by_track[_t]["raw"], _t) for _t in _tracks))
    _vals = [_d for _d, _ in _deltas]
    _labels = [_t.replace("Track000", "T") for _, _t in _deltas]
    _bar_colors = ["#eb6834" if _d >= 0 else "#c0392b" for _d in _vals]
    _ax_bar.barh(_labels, _vals, color=_bar_colors, alpha=0.85)
    _ax_bar.axvline(0, color="#0b0b0b", linewidth=1)
    _ax_bar.axvline(
        np.mean(_vals),
        color="#52514e",
        linestyle="--",
        linewidth=1.2,
        label=f"Media {np.mean(_vals):+.3f}",
    )
    _ax_bar.legend(frameon=False, loc="lower right")
    _ax_bar.set(title="Cambio ΔF_no (Pre-DSP − Raw) por track", xlabel="ΔF_no")

    for _ax in (_ax_box, _ax_bar):
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.grid(axis="y" if _ax is _ax_box else "x", color="#e5e4df", linewidth=0.6)
        _ax.set_axisbelow(True)

    fig_resumen.tight_layout()
    fig_resumen.savefig(RESULTS_DIR / "fig_benchmark_bajo.png", dpi=180, bbox_inches="tight")
    if cli:
        plt.close(fig_resumen)

    fig_resumen
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Qué observamos / qué decidimos

    - Se puede ver que el pre DSP ayuda a que el modelo prediga correctamente notas del GT pero esto no funciona tan bien en el track 2 junto con ello el POST DSP

    - Post-DSP casi no hace nada solo: su ΔF_no es ~0 en la mayoría de pistas, y en varias es idéntico al Raw. Y combinarlo con Pre-DSP casi siempre da lo mismo que Pre-DSP solo (Track08 es una excepción leve).

    - Pre-DSP puede destruir la pista: en Track07, 10 y 12 el modelo pasa de decenas de notas a 2, 5 o 0. Ahí el preprocesamiento probablemente filtró demasiado o la señal quedó sin energía suficiente. Es lo primero que yo investigaría

    - Hay un sesgo de sobre-detección general: en casi todas las pistas Pred > GT, y los recalls (0.7-0.9) son mucho mejores que las precisiones (0.2-0.5). El problema del modelo es inventar notas, no perderlas. Por eso el Pre-DSP, que poda, ayuda.

    ### Con respecto a POST DSP
    - Duración (50 ms) nunca filtra nada (0/1970 notas): la nota más corta que entrega Basic Pitch en todo el CSV dura 129 ms (0.1290 s), porque Basic Pitch ya aplica internamente minimum_note_length (~128 ms).

    - Velocidad (None) no está configurada (0/1970 notas): aunque las velocidades reales van de 31 a 106, no se filtra ninguna nota tenue

    - Tesitura (28–67) solo limpia en raw, no después de pre: elimina 60/1172 notas en raw (~5.1%), pero apenas 2/798 notas en pre (0.25%), porque el filtro pasa-bajos de 1800 Hz + NoiseGate del Pre-DSP ya evitaron esas notas agudas falsas.
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
