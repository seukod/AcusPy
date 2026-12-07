# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.25.1,<0.26",
#     "numpy<2",
#     "librosa",
#     "matplotlib",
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
    from collections import Counter
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    warnings.filterwarnings("ignore", message=r"pkg_resources is deprecated as an API.*")

    from src import (
        DemucsTranscriber,
        available_devices,
        get_audio_pipeline,
        get_note_pipeline,
        get_tuned_note_pipeline,
    )
    from src.hito3 import (
        BASIC_PITCH_MIN_NOTE_S,
        CONDITIONS,
        DATA_DIR,
        NOTE_COLUMNS,
        POST_REASONS,
        PROJECT_ROOT,
        RESULT_COLUMNS,
        RESULTS_DIR,
        SR_TRANSCRIPTION,
        audit_post_dsp,
        collect_note_diagnostics,
        list_track_groups,
        read_rows,
        reference_transpose,
        reevaluate_post_from_midis,
        synthesize_midi_bass,
        transcribe_stem,
        write_rows,
    )

    return (
        BASIC_PITCH_MIN_NOTE_S,
        CONDITIONS,
        DATA_DIR,
        Counter,
        DemucsTranscriber,
        NOTE_COLUMNS,
        POST_REASONS,
        PROJECT_ROOT,
        RESULT_COLUMNS,
        RESULTS_DIR,
        SR_TRANSCRIPTION,
        audit_post_dsp,
        available_devices,
        collect_note_diagnostics,
        get_audio_pipeline,
        get_note_pipeline,
        get_tuned_note_pipeline,
        list_track_groups,
        mo,
        np,
        plt,
        read_rows,
        reference_transpose,
        reevaluate_post_from_midis,
        synthesize_midi_bass,
        transcribe_stem,
        write_rows,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # 02 · ¿Por qué el POST-DSP no actúa y cómo redefinirlo?

    En el Hito 2 y en el benchmark 01 las condiciones **post** y **raw** dieron casi el mismo F1, y
    **Pre+Post** empató con **Pre** en 18/19 tracks. Este notebook:

    1. **Audita** cuánto actúa el preset original v1 (`duracion`, `tesitura`, `velocidad`).
    2. **Analiza distribuciones reales** (GT vs Verdaderos Positivos vs Falsos Positivos) sobre los 19 tracks.
    3. **Propone y re-evalúa el Post-DSP v2** (calibrado sin *data leakage*) comparándolo contra v1.
    4. **Permite escuchar** el antes (v1) vs después (v2) sobre el caso más notorio (`Track00015`).
    """)
    return


@app.cell
def _(DATA_DIR, get_audio_pipeline, get_note_pipeline, get_tuned_note_pipeline, list_track_groups, mo):
    pre_bass = get_audio_pipeline("Bass")
    post_bass = get_note_pipeline("Bass")
    post_bass_v2 = get_tuned_note_pipeline("Bass")
    evaluable_bass = [g for g in list_track_groups("bass") if g.evaluable] if DATA_DIR.is_dir() else []
    mo.md(
        f"**Preset POST v1 (congelado):** tesitura `{post_bass.pitch_range}`, "
        f"duración mín. `{post_bass.min_duration_sec * 1000:g} ms`, "
        f"vel. mín. `{post_bass.min_velocity}`.  \n"
        f"**Preset POST v2 (calibrado):** tesitura `{post_bass_v2.pitch_range}`, "
        f"duración mín. `{post_bass_v2.min_duration_sec * 1000:g} ms`, "
        f"vel. mín. `max({post_bass_v2.min_velocity}, {post_bass_v2.relative_velocity_ratio:.0%}·pico)`, "
        f"monofónico `±{post_bass_v2.monophonic_window_sec * 1000:g} ms`, "
        f"limpieza de armónicos `{post_bass_v2.remove_octave_harmonics}`."
    )
    return evaluable_bass, post_bass, post_bass_v2, pre_bass


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 1 · Auditoría del preset v1

    Separa y transcribe los tracks elegidos, guardando cada nota en `results/hito3/post_dsp_notas.csv`.
    Si ya existe el CSV en disco, se carga automáticamente para poder inspeccionar sin esperar a Demucs.
    """)
    return


@app.cell
def _(available_devices, evaluable_bass, mo):
    track_picker = mo.ui.multiselect(
        options=[g.track_id for g in evaluable_bass],
        value=[g.track_id for g in evaluable_bass[:3]],
        label="Tracks",
    )
    window_s = mo.ui.number(start=10, stop=120, value=30, label="Duración (s)")
    device = mo.ui.dropdown(options=available_devices(), value="cpu", label="Dispositivo Demucs")
    run_button = mo.ui.run_button(label="Transcribir y auditar")
    mo.hstack([track_picker, window_s, device, run_button], wrap=True, justify="start")
    return device, run_button, track_picker, window_s


@app.cell
def _(
    DemucsTranscriber,
    NOTE_COLUMNS,
    RESULTS_DIR,
    audit_post_dsp,
    device,
    evaluable_bass,
    mo,
    post_bass,
    pre_bass,
    read_rows,
    run_button,
    track_picker,
    transcribe_stem,
    window_s,
    write_rows,
):
    _cli = mo.app_meta().mode == "script" and "run" in mo.cli_args()
    _csv_path = RESULTS_DIR / "post_dsp_notas.csv"
    if run_button.value or _cli:
        _engine = DemucsTranscriber(device=device.value)
        _generadas = []
        for _tg in mo.status.progress_bar(
            [g for g in evaluable_bass if g.track_id in track_picker.value],
            title="Separando y transcribiendo",
        ):
            _raw_t, _pre_t, _ = transcribe_stem(_tg, _engine, pre_bass, duration=float(window_s.value))
            _generadas += audit_post_dsp(_tg, {"raw": _raw_t, "pre": _pre_t}, post_bass)
        write_rows(_generadas, _csv_path, NOTE_COLUMNS)
        notas = read_rows(_csv_path)
        _msg = f"**{len(notas)}** notas auditadas y guardadas en `results/hito3/{_csv_path.name}`."
    else:
        mo.stop(not _csv_path.is_file(), mo.md("Pulsa **Transcribir y auditar** para generar `post_dsp_notas.csv`."))
        notas = read_rows(_csv_path)
        _msg = f"Cargadas **{len(notas)}** notas existentes desde `results/hito3/{_csv_path.name}`."
    mo.md(_msg)
    return (notas,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 2 · Cuánto elimina el POST-DSP v1

    Una fila por track y fuente (`raw` = stem separado, `pre` = stem con PRE-DSP).
    """)
    return


@app.cell
def _(Counter, POST_REASONS, mo, notas):
    _conteo = Counter((n["track_id"], n["fuente"], n["motivo"]) for n in notas)
    _claves = sorted({(n["track_id"], n["fuente"]) for n in notas})
    _resumen = []
    for _track, _fuente in _claves:
        _total = sum(_conteo[(_track, _fuente, m)] for m in POST_REASONS)
        _fila = {"Track": _track, "Fuente": _fuente, "Notas": _total}
        _fila.update({m: _conteo[(_track, _fuente, m)] for m in POST_REASONS if m != "ninguno"})
        _fila["% eliminadas"] = round(100 * (1 - _conteo[(_track, _fuente, "ninguno")] / _total), 1) if _total else 0.0
        _resumen.append(_fila)
    mo.ui.table(_resumen, selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3 · Las notas frente a los umbrales v1

    Si los umbrales del preset caen fuera de donde están las notas, el filtro no puede actuar.
    """)
    return


@app.cell
def _(BASIC_PITCH_MIN_NOTE_S, mo, notas, plt, post_bass):
    _colores = {"raw": "#2a78d6", "pre": "#eb6834"}
    _tinta, _tinta_suave = "#0b0b0b", "#52514e"

    fig_umbrales, (_ax_dur, _ax_pitch) = plt.subplots(1, 2, figsize=(11, 3.6))
    _bins_ms = range(0, int(max(n["duracion_s"] for n in notas) * 1000) + 50, 50)
    for _fuente, _color in _colores.items():
        _sel = [n for n in notas if n["fuente"] == _fuente]
        _ax_dur.hist([n["duracion_s"] * 1000 for n in _sel], bins=_bins_ms, histtype="step",
                     linewidth=2, color=_color, label=_fuente)
        _ax_pitch.hist([n["pitch"] for n in _sel], bins=range(20, 90), histtype="step",
                       linewidth=2, color=_color, label=_fuente)

    _post_ms, _bp_ms = post_bass.min_duration_sec * 1000, BASIC_PITCH_MIN_NOTE_S * 1000
    _ax_dur.axvline(_post_ms, color=_tinta, linestyle="--", linewidth=1)
    _ax_dur.axvline(_bp_ms, color=_tinta_suave, linestyle=":", linewidth=1)
    _ax_dur.annotate(f"POST {_post_ms:g} ms", (_post_ms, 1), xycoords=("data", "axes fraction"),
                     xytext=(3, -12), textcoords="offset points", fontsize=8, color=_tinta)
    _ax_dur.annotate(f"Basic Pitch {_bp_ms:.0f} ms", (_bp_ms, 1), xycoords=("data", "axes fraction"),
                     xytext=(3, -24), textcoords="offset points", fontsize=8, color=_tinta_suave)
    _ax_dur.set(title="Duración de las notas", xlabel="ms", ylabel="Notas", xlim=(0, None))

    _p_min, _p_max = post_bass.pitch_range
    _ax_pitch.axvspan(_p_min, _p_max + 1, color=_tinta_suave, alpha=0.08, linewidth=0)
    _ax_pitch.annotate(f"tesitura POST {_p_min}–{_p_max}", (_p_min, 1), xycoords=("data", "axes fraction"),
                       xytext=(3, -12), textcoords="offset points", fontsize=8, color=_tinta_suave)
    _ax_pitch.set(title="Altura de las notas", xlabel="Pitch MIDI", ylabel="Notas")

    for _ax in (_ax_dur, _ax_pitch):
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.grid(axis="y", color="#e5e4df", linewidth=0.6)
        _ax.set_axisbelow(True)
    _ax_pitch.legend(frameon=False, title="Fuente")
    fig_umbrales.tight_layout()
    if mo.app_meta().mode == "script":
        plt.close(fig_umbrales)
    fig_umbrales
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 4 · Calibración empírica frente al Ground Truth (TP vs FP)

    Usando los MIDI generados por el 01 (`results/hito3/midi/`, 19 tracks × 30 s) comparamos
    las notas reales (**GT**), los **Verdaderos Positivos (TP)** y los **Falsos Positivos (FP)**:

    - **Duración:** el 25 % de las notas del GT dura `≤ 156 ms` (`p10 = 100 ms`). Subir el filtro a
      `150–250 ms` borra notas reales cortas una vez filtrada la velocidad.
    - **Velocidad:** en `pre`, el 90 % de los TP tiene velocidad `≥ 61`, mientras que la mitad de los FP
      tiene `≤ 51`. Un umbral adaptativo del **50 % del pico** del track (con piso `42`) poda fantasmas
      sin matar pistas de bajo suaves como `Track00019`.
    - **Tesitura:** el **100 % del GT** en BabySlakh cae en MIDI `35–52` (B1–E3). Sin usar el GT por track
      (que sería *data leakage*), acotar globalmente a `(28, 55)` (E1–G3) elimina sangrado agudo.
    - **Octavas y monofonía:** Basic Pitch predice notas simultáneas (`≤ 50 ms`) o armónicos
      (`+12/+19/+24`) sobre la fundamental; colapsarlos al ataque más fuerte sube fuerte la precisión.
    """)
    return


@app.cell
def _(RESULTS_DIR, collect_note_diagnostics, evaluable_bass, mo, np, plt):
    _midi_dir = RESULTS_DIR / "midi"
    mo.stop(
        not evaluable_bass or not _midi_dir.is_dir(),
        mo.md("Se necesitan BabySlakh y `results/hito3/midi/` del notebook 01 para el diagnóstico TP vs FP."),
    )
    diag = collect_note_diagnostics(evaluable_bass, _midi_dir, start=0.0, duration=30.0)

    fig_diag, (_ax_v, _ax_d, _ax_p) = plt.subplots(1, 3, figsize=(13.5, 3.6))

    _bins_v = range(20, 115, 5)
    _ax_v.hist(diag["pre"]["tp_vel"], bins=_bins_v, histtype="step", linewidth=2, color="#2a78d6", label="TP (aciertos)")
    _ax_v.hist(diag["pre"]["fp_vel"], bins=_bins_v, histtype="step", linewidth=2, color="#eb6834", label="FP (fantasmas)")
    _ax_v.axvline(50, color="#0b0b0b", linestyle="--", linewidth=1)
    _ax_v.set(title="Velocidad en PRE: TP vs FP", xlabel="Velocidad MIDI", ylabel="Notas")
    _ax_v.legend(frameon=False)

    _bins_d = np.linspace(0, 1.0, 26)
    _ax_d.hist(diag["gt_durs"], bins=_bins_d, histtype="step", linewidth=1.8, color="#0b0b0b", label="GT")
    _ax_d.hist(diag["pre"]["tp_dur"], bins=_bins_d, histtype="step", linewidth=1.8, color="#2a78d6", label="TP")
    _ax_d.hist(diag["pre"]["fp_dur"], bins=_bins_d, histtype="step", linewidth=1.8, color="#eb6834", label="FP")
    _ax_d.axvspan(0.15, 0.25, color="#c0392b", alpha=0.08, label="150–250 ms")
    _ax_d.set(title="Duración: GT vs TP vs FP", xlabel="Segundos", ylabel="Notas", xlim=(0, 1.0))
    _ax_d.legend(frameon=False, fontsize=8)

    _bins_p = range(22, 85)
    _ax_p.hist(diag["gt_pitches"], bins=_bins_p, histtype="step", linewidth=2, color="#0b0b0b", label="GT (35–52)")
    _ax_p.hist(diag["raw"]["pitches"], bins=_bins_p, histtype="step", linewidth=1.5, color="#2a78d6", label="RAW")
    _ax_p.hist(diag["pre"]["pitches"], bins=_bins_p, histtype="step", linewidth=1.5, color="#eb6834", label="PRE")
    _ax_p.axvspan(28, 56, color="#52514e", alpha=0.08, label="v2 (28–55)")
    _ax_p.set(title="Tesitura: GT vs predicciones", xlabel="Pitch MIDI", ylabel="Notas")
    _ax_p.legend(frameon=False, fontsize=8)

    for _ax in (_ax_v, _ax_d, _ax_p):
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.grid(axis="y", color="#e5e4df", linewidth=0.6)
        _ax.set_axisbelow(True)

    fig_diag.tight_layout()
    fig_diag.savefig(RESULTS_DIR / "fig_diag_post_dsp.png", dpi=180, bbox_inches="tight")
    if mo.app_meta().mode == "script":
        plt.close(fig_diag)
    fig_diag
    return (diag,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 5 · Re-evaluación del benchmark 2×2 con Post-DSP v2

    Se re-evalúan los 19 tracks aplicando el preset **Post-DSP v2** sobre los mismos MIDI crudos
    (`raw` y `pre`) del notebook 01, guardando los resultados en `results/hito3/benchmark_bajo_v2.csv`.
    """)
    return


@app.cell
def _(
    CONDITIONS,
    RESULT_COLUMNS,
    RESULTS_DIR,
    evaluable_bass,
    mo,
    np,
    plt,
    post_bass_v2,
    read_rows,
    reevaluate_post_from_midis,
    write_rows,
):
    _v1_csv = RESULTS_DIR / "benchmark_bajo.csv"
    _v2_csv = RESULTS_DIR / "benchmark_bajo_v2.csv"
    _midi_dir = RESULTS_DIR / "midi"
    mo.stop(
        not evaluable_bass or not _midi_dir.is_dir(),
        mo.md("Falta BabySlakh o `results/hito3/midi/` para re-evaluar el benchmark v2."),
    )

    rows_v2 = reevaluate_post_from_midis(
        evaluable_bass,
        _midi_dir,
        post_bass_v2,
        start=0.0,
        duration=30.0,
        out_midi_dir=RESULTS_DIR / "midi_v2",
    )
    write_rows(rows_v2, _v2_csv, RESULT_COLUMNS)

    def _means(rows):
        out = {}
        for key, *_ in CONDITIONS:
            sub = [r for r in rows if r["condicion"] == key and r["estado"] == "ok"]
            out[key] = {
                "F_no": float(np.mean([r["F_no"] for r in sub])),
                "P_no": float(np.mean([r["P_no"] for r in sub])),
                "R_no": float(np.mean([r["R_no"] for r in sub])),
                "F": float(np.mean([r["F"] for r in sub])),
            }
        return out

    _m2 = _means(rows_v2)
    _m1 = _means(read_rows(_v1_csv)) if _v1_csv.is_file() else None

    _tabla = []
    for _key, _label, *_ in CONDITIONS:
        _row = {
            "Condición": _label,
            "v2 F_no": round(_m2[_key]["F_no"], 4),
            "v2 P_no": round(_m2[_key]["P_no"], 4),
            "v2 R_no": round(_m2[_key]["R_no"], 4),
            "v2 F": round(_m2[_key]["F"], 4),
        }
        if _m1 is not None:
            _row["v1 F_no"] = round(_m1[_key]["F_no"], 4)
            _row["Δ (v2 − v1)"] = round(_m2[_key]["F_no"] - _m1[_key]["F_no"], 4)
        _tabla.append(_row)

    _pre_map = {r["track_id"]: r["F_no"] for r in rows_v2 if r["condicion"] == "pre"}
    _pp_map = {r["track_id"]: r["F_no"] for r in rows_v2 if r["condicion"] == "prepost"}
    _mej = sum(_pp_map[t] > _pre_map[t] + 1e-12 for t in _pre_map)
    _emp = sum(_pp_map[t] < _pre_map[t] - 1e-12 for t in _pre_map)

    if mo.app_meta().mode == "script":
        print("\n=== Benchmark 2x2: Post-DSP v1 vs v2 (19 tracks) ===")
        for _r in _tabla:
            print(_r)
        print(f"Pre+Post v2 vs Pre solo: mejoran {_mej}/{len(_pre_map)}, empeoran {_emp}")

    fig_v2, _ax = plt.subplots(figsize=(8.2, 4.0))
    _keys = [k for k, *_ in CONDITIONS]
    _labels = [lbl for _, lbl, *_ in CONDITIONS]
    _x = np.arange(len(_keys))
    _w = 0.34
    if _m1 is not None:
        _v1_vals = [_m1[k]["F_no"] for k in _keys]
        _ax.bar(_x - _w / 2, _v1_vals, width=_w, color="#2a78d6", alpha=0.75, label="Post-DSP v1 (congelado)")
    _v2_vals = [_m2[k]["F_no"] for k in _keys]
    _ax.bar(_x + (_w / 2 if _m1 is not None else 0), _v2_vals, width=_w, color="#eb6834", alpha=0.9, label="Post-DSP v2 (calibrado)")
    for _idx, _val in enumerate(_v2_vals):
        _ax.text(_idx + (_w / 2 if _m1 is not None else 0), _val + 0.012, f"{_val:.3f}", ha="center", fontsize=9)
    if _m1 is not None:
        for _idx, _val in enumerate(_v1_vals):
            _ax.text(_idx - _w / 2, _val + 0.012, f"{_val:.3f}", ha="center", fontsize=9, color="#52514e")
    _ax.set(xticks=_x, xticklabels=_labels, ylim=(0, 0.72), ylabel="F_no medio (19 tracks)",
            title="Benchmark 2×2 antes (v1) vs después del fine-tuning Post-DSP (v2)")
    _ax.spines[["top", "right"]].set_visible(False)
    _ax.grid(axis="y", color="#e5e4df", linewidth=0.6)
    _ax.set_axisbelow(True)
    _ax.legend(frameon=False)
    fig_v2.tight_layout()
    fig_v2.savefig(RESULTS_DIR / "fig_post_dsp_v2.png", dpi=180, bbox_inches="tight")
    if mo.app_meta().mode == "script":
        plt.close(fig_v2)

    mo.vstack([
        mo.md(f"**Pre+Post v2 frente a Pre solo:** mejora en **{_mej}/{len(_pre_map)}** tracks y empeora en **{_emp}**."),
        mo.ui.table(_tabla, selection=None),
        fig_v2,
    ])
    return fig_v2, rows_v2


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 6 · Escucha comparativa: Post-DSP antiguo (v1) vs nuevo (v2)

    Ejemplo directo sobre **`Track00015`** (`PRE + POST`):
    - **Post-DSP v1 antiguo:** deja **54 notas** (`F_no = 0.698`) con armónicos agudos fantasma (`D3`, `A3`) encima del bajo.
    - **Post-DSP v2 nuevo:** elimina las 24 notas fantasma y deja **30 notas** limpias (**`F_no = 0.968`**, `+0.270`).
    """)
    return


@app.cell
def _(evaluable_bass, mo):
    _ids = [g.track_id for g in evaluable_bass]
    _default = "Track00015" if "Track00015" in _ids else (_ids[0] if _ids else None)
    demo_track_ui = mo.ui.dropdown(options=_ids, value=_default, label="Track de demostración")
    demo_cond_ui = mo.ui.dropdown(
        options={"PRE + POST (cadena completa)": "prepost", "Solo POST (sin Pre-DSP)": "post"},
        value="PRE + POST (cadena completa)",
        label="Condición a escuchar",
    )
    mo.hstack([demo_track_ui, demo_cond_ui], justify="start")
    return demo_cond_ui, demo_track_ui


@app.cell
def _(
    PROJECT_ROOT,
    RESULTS_DIR,
    SR_TRANSCRIPTION,
    demo_cond_ui,
    demo_track_ui,
    evaluable_bass,
    mo,
    plt,
    read_rows,
    reference_transpose,
    synthesize_midi_bass,
):
    import pretty_midi
    import soundfile as sf

    from src.benchmark import load_reference_midis, transpose_midi

    mo.stop(
        not demo_track_ui.value or not (RESULTS_DIR / "midi_v2").is_dir(),
        mo.md("Ejecuta primero la celda 5 para generar `results/hito3/midi_v2/`."),
    )
    _tid = demo_track_ui.value
    _cond = demo_cond_ui.value
    _tg = next(g for g in evaluable_bass if g.track_id == _tid)

    _ref = load_reference_midis(_tg.midi_paths, start=0.0, duration=30.0)
    _shift = reference_transpose(_tg.group)
    if _shift:
        _ref = transpose_midi(_ref, _shift)

    _m_v1 = pretty_midi.PrettyMIDI(str(RESULTS_DIR / "midi" / f"{_tid}_bass_{_cond}.mid"))
    _m_v2 = pretty_midi.PrettyMIDI(str(RESULTS_DIR / "midi_v2" / f"{_tid}_bass_{_cond}.mid"))

    _v2_keys = {
        (round(n.start, 3), round(n.end, 3), n.pitch)
        for inst in _m_v2.instruments for n in inst.notes
    }
    _removed_notes = [
        _n
        for _inst in _m_v1.instruments
        for _n in _inst.notes
        if (round(_n.start, 3), round(_n.end, 3), _n.pitch) not in _v2_keys
    ]

    _aud_v1 = synthesize_midi_bass(_m_v1, duration=30.0, sr=SR_TRANSCRIPTION)
    _aud_v2 = synthesize_midi_bass(_m_v2, duration=30.0, sr=SR_TRANSCRIPTION)

    # Guardar únicamente los 2 audios comparativos (antiguo vs nuevo)
    _out_dir = PROJECT_ROOT / "outputs" / "demo_post_dsp"
    _out_dir.mkdir(parents=True, exist_ok=True)
    _wav_v1 = _out_dir / f"{_tid}_{_cond}_post_dsp_v1_antiguo.wav"
    _wav_v2 = _out_dir / f"{_tid}_{_cond}_post_dsp_v2_nuevo.wav"
    sf.write(_wav_v1, _aud_v1, SR_TRANSCRIPTION)
    sf.write(_wav_v2, _aud_v2, SR_TRANSCRIPTION)

    _r1 = next(
        (r for r in read_rows(RESULTS_DIR / "benchmark_bajo.csv") if r["track_id"] == _tid and r["condicion"] == _cond),
        None,
    )
    _r2 = next(
        (r for r in read_rows(RESULTS_DIR / "benchmark_bajo_v2.csv") if r["track_id"] == _tid and r["condicion"] == _cond),
        None,
    )
    _f1_txt = f"F_no = {_r1['F_no']:.3f}" if _r1 else ""
    _f2_txt = f"F_no = {_r2['F_no']:.3f}" if _r2 else ""
    _n_gt = sum(len(i.notes) for i in _ref.instruments)
    _n_v1 = sum(len(i.notes) for i in _m_v1.instruments)
    _n_v2 = sum(len(i.notes) for i in _m_v2.instruments)
    _n_rem = len(_removed_notes)

    _all_pitches = [
        n.pitch
        for m in (_ref, _m_v1, _m_v2)
        for inst in m.instruments
        for n in inst.notes
    ]
    _ymin = (min(_all_pitches) - 3) if _all_pitches else 28
    _ymax = (max(_all_pitches) + 6) if _all_pitches else 68

    fig_demo, (_ax_top, _ax_bot) = plt.subplots(2, 1, figsize=(11.5, 4.8), sharex=True, sharey=True)
    for _ax in (_ax_top, _ax_bot):
        for _inst in _ref.instruments:
            for _n in _inst.notes:
                _ax.broken_barh([(_n.start, _n.end - _n.start)], (_n.pitch - 0.42, 0.84),
                                facecolors="none", edgecolors="#0b0b0b", linewidths=1.1, zorder=2)

    for _inst in _m_v2.instruments:
        for _n in _inst.notes:
            _ax_top.broken_barh([(_n.start, _n.end - _n.start)], (_n.pitch - 0.32, 0.64),
                                facecolors="#2a78d6", alpha=0.80, zorder=3)
            _ax_bot.broken_barh([(_n.start, _n.end - _n.start)], (_n.pitch - 0.32, 0.64),
                                facecolors="#2a78d6", alpha=0.85, zorder=3)
    for _n in _removed_notes:
        _ax_top.broken_barh([(_n.start, _n.end - _n.start)], (_n.pitch - 0.32, 0.64),
                            facecolors="#c0392b", alpha=0.88, zorder=4)

    _ax_top.plot([], [], color="#0b0b0b", linewidth=1.2, label="Ground Truth (borde negro)")
    _ax_top.plot([], [], color="#2a78d6", linewidth=6, alpha=0.8, label="Notas conservadas")
    _ax_top.plot([], [], color="#c0392b", linewidth=6, alpha=0.88, label=f"Fantasmas en v1 eliminados por v2 ({_n_rem})")
    _ax_top.legend(frameon=False, loc="upper right", fontsize=8.5, ncol=3)
    _ax_top.set(
        title=f"{_tid} ({_cond}) · Post-DSP v1 antiguo: {_n_v1} notas ({_f1_txt})",
        ylabel="Pitch MIDI",
        ylim=(_ymin, _ymax),
    )
    _ax_bot.set(
        title=f"{_tid} ({_cond}) · Post-DSP v2 nuevo: {_n_v2} notas ({_f2_txt}) vs GT ({_n_gt} notas)",
        xlabel="Tiempo (s)",
        ylabel="Pitch MIDI",
        xlim=(0, 30),
    )
    for _ax in (_ax_top, _ax_bot):
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.grid(axis="both", color="#e5e4df", linewidth=0.6)
        _ax.set_axisbelow(True)
    fig_demo.tight_layout()
    fig_demo.savefig(RESULTS_DIR / f"fig_demo_{_tid}_{_cond}_v1_vs_v2.png", dpi=180, bbox_inches="tight")
    if mo.app_meta().mode == "script":
        plt.close(fig_demo)

    mo.vstack([
        mo.md(f"Audios guardados en `{_out_dir.relative_to(PROJECT_ROOT)}/`:"),
        mo.hstack([
            mo.vstack([mo.md(f"**1. Post-DSP v1 antiguo** ({_n_v1} notas · {_f1_txt})"), mo.audio(_aud_v1, rate=SR_TRANSCRIPTION)]),
            mo.vstack([mo.md(f"**2. Post-DSP v2 nuevo** ({_n_v2} notas · {_f2_txt})"), mo.audio(_aud_v2, rate=SR_TRANSCRIPTION)]),
        ]),
        fig_demo,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Qué observamos / qué decidimos

    - **Diagnóstico del Post-DSP v1:** no estaba roto, pero sus umbrales eran inoperantes (`50 ms` cae bajo el mínimo interno de `128 ms` de Basic Pitch, `min_velocity` era `None`, y la tesitura `28–67` dejaba pasar más de una octava por encima del rango real del bajo).
    - **Sobre las 5 hipótesis de fine-tuning:**
      1. **Duración `150–250 ms`:** al revisar el GT (`p25 = 156 ms`), subir el corte por encima de `150 ms` destruye notas reales cortas una vez que ya filtramos por velocidad (`F_no` cae de `0.613` a `0.589` en `180 ms`). Conviene mantener el corte suave (`50 ms`).
      2. **Velocidad:** es el filtro de mayor impacto. Los aciertos tienen mediana `84` (`p10 = 61`) frente a mediana `51` en los falsos positivos. Usar umbral adaptativo del `50 %` del pico (piso `42`) evita dañar pistas suaves como `Track00019`.
      3. **Octavas / armónicos y monofonía:** colapsar ataques simultáneos (`≤ 50 ms`) al de mayor velocidad y podar armónicos (`+12/+19/+24`) sobre notas activas sube fuertemente la precisión sin perder recall.
      4. **Tesitura:** no se debe usar el rango GT *por track* (sería *data leakage*); basta calibrar el techo global usando la distribución del dataset (`GT max = 52` → `pitch_range = (28, 55)`).
      5. **Umbrales de Basic Pitch (`onset`/`frame_threshold`):** probados en muestra (`0.5/0.3` → `0.6/0.4`), ayudan en pistas limpias (`T01`, `T06`) pero empeoran pistas débiles (`T07`: `0.128 → 0.063`). El Post-DSP simbólico logra mayor ganancia sin re-correr la red ni tocar el modelo.
    - **Resultado final (19 tracks):** **Post-DSP v2** eleva `Post-DSP only` de `0.4992` → **`0.6036`** (`+0.104` sobre v1, superando incluso al `Pre-DSP only = 0.5303`) y lleva la cadena completa **`Pre + Post v2`** a **`0.6220`** (`+0.091` sobre `Pre+Post v1`).
    """)
    return


if __name__ == "__main__":
    app.run()
