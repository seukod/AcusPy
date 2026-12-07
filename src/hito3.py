"""Contrato común del Hito 3: catálogo de tracks, condiciones 2×2 y formato de resultados.

Todos los notebooks de ``notebooks/hito_03`` leen y escriben con estas funciones, para
que los CSV de distintas personas y máquinas (local o Patagón) sean comparables.

Unidad de evaluación: un track × un grupo Demucs (``bass``, ``guitar``…). La referencia es
la unión de los MIDI de todos los instrumentos de ese track que caen en ese grupo, porque
Demucs entrega un solo stem por grupo: si un track tiene dos bajos, el stem ``bass`` trae los dos.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "babyslakh_16k"
RESULTS_DIR = PROJECT_ROOT / "results" / "hito3"
SR_TRANSCRIPTION = 22050

# (clave, etiqueta, pre_dsp, post_dsp) en el orden en que se reportan.
CONDITIONS = (
    ("raw", "Sin DSP", False, False),
    ("pre", "Solo PRE", True, False),
    ("post", "Solo POST", False, True),
    ("prepost", "PRE + POST", True, True),
)

METRICS = ("P_no", "R_no", "F_no", "P", "R", "F", "Acc")

RESULT_COLUMNS = (
    "track_id", "grupo", "stems_ref", "inst_class", "modelo_demucs",
    "condicion", "pre_dsp", "post_dsp", "inicio_s", "duracion_s", "ref_transpose",
    *METRICS, "n_ref", "n_pred", "estado",
)

CATALOG_COLUMNS = ("track_id", "grupo", "stems_ref", "inst_class", "programas", "evaluable")

# Grupos que entrega cada modelo de Demucs.
MODEL_GROUPS = {
    "htdemucs": ("drums", "bass", "other", "vocals"),
    "htdemucs_6s": ("drums", "bass", "other", "vocals", "guitar", "piano"),
}


def demucs_group(inst_class: str, program_name: str = "", model: str = "htdemucs") -> str:
    """Grupo Demucs donde cae un instrumento de BabySlakh.

    Misma regla que el notebook 09, más guitarra y piano cuando el modelo los separa.
    """
    cls, prog = inst_class.lower(), program_name.lower()
    if "drum" in cls:
        return "drums"
    if "bass" in cls:
        return "bass"
    if "choir" in prog or "voice" in prog or "vocal" in cls:
        return "vocals"
    groups = MODEL_GROUPS[model]
    if "guitar" in groups and "guitar" in cls:
        return "guitar"
    if "piano" in groups and "piano" in cls:
        return "piano"
    return "other"


def reference_transpose(group: str) -> int:
    """Semitonos que se aplican a la referencia antes de evaluar.

    El render de BabySlakh del bajo suena una octava bajo su MIDI (medido en el Hito 2,
    9 de 10 tracks): se calibra la referencia, no el modelo.
    """
    return -12 if group == "bass" else 0


@dataclass
class TrackGroup:
    """Un track × un grupo Demucs, con los MIDI que forman su referencia."""
    track_id: str
    track_dir: Path
    group: str
    stem_ids: list[str] = field(default_factory=list)
    inst_classes: list[str] = field(default_factory=list)
    programs: list[str] = field(default_factory=list)
    missing_midi: list[str] = field(default_factory=list)

    @property
    def mix_path(self) -> Path:
        return self.track_dir / "mix.wav"

    @property
    def midi_paths(self) -> list[Path]:
        return [self.track_dir / "MIDI" / f"{s}.mid" for s in self.stem_ids]

    @property
    def evaluable(self) -> bool:
        """Solo si todos los instrumentos del grupo tienen MIDI: una referencia parcial
        contaría como fantasmas las notas correctas del instrumento faltante."""
        return bool(self.stem_ids) and not self.missing_midi

    def catalog_row(self) -> dict:
        return {
            "track_id": self.track_id, "grupo": self.group,
            "stems_ref": "+".join(self.stem_ids + self.missing_midi),
            "inst_class": "+".join(sorted(set(self.inst_classes))),
            "programas": "; ".join(self.programs), "evaluable": int(self.evaluable),
        }


def list_track_groups(group: str = "bass", data_dir: Union[str, Path] = DATA_DIR,
                      model: str = "htdemucs") -> list[TrackGroup]:
    """Todos los tracks que tienen al menos un instrumento del grupo, evaluables o no."""
    if group not in MODEL_GROUPS[model] or group == "drums":
        raise ValueError(f"El grupo {group!r} no es tonal o no lo separa {model}.")
    out = []
    for track_dir in sorted(Path(data_dir).iterdir()):
        meta_path = track_dir / "metadata.yaml"
        if not meta_path.is_file():
            continue
        stems = (yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}).get("stems") or {}
        tg = TrackGroup(track_dir.name, track_dir, group)
        for stem_id, info in sorted(stems.items()):
            if info.get("is_drum"):
                continue
            cls, prog = info.get("inst_class", ""), info.get("midi_program_name", "")
            if demucs_group(cls, prog, model) != group:
                continue
            target = tg.stem_ids if (track_dir / "MIDI" / f"{stem_id}.mid").is_file() else tg.missing_midi
            target.append(stem_id)
            tg.inst_classes.append(cls)
            tg.programs.append(prog)
        if tg.stem_ids or tg.missing_midi:
            out.append(tg)
    return out


def write_rows(rows: Iterable[dict], path: Union[str, Path],
               columns: Sequence[str] = RESULT_COLUMNS) -> Path:
    """Escribe filas con columnas fijas; falla si una fila trae columnas fuera del contrato."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    for row in rows:
        extra = set(row) - set(columns)
        if extra:
            raise ValueError(f"Columnas fuera del contrato: {sorted(extra)}")
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in columns})
    return path


def read_rows(path: Union[str, Path]) -> list[dict]:
    """Lee un CSV del contrato convirtiendo métricas y conteos a número (vacío → None)."""
    numeric = set(METRICS) | {"inicio_s", "duracion_s"}
    integer = {"pre_dsp", "post_dsp", "ref_transpose", "n_ref", "n_pred", "evaluable"}
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                if k in numeric:
                    row[k] = float(v) if v != "" else None
                elif k in integer:
                    row[k] = int(v) if v != "" else None
            rows.append(row)
    return rows


def transcribe_stem(tg: TrackGroup, engine, pre_processor, start: float = 0.0,
                     duration: Optional[float] = None, model: str = "htdemucs") -> tuple[dict, dict, float]:
    """Separa ``mix.wav`` una vez y transcribe el stem del grupo sin y con PRE-DSP.

    Devuelve ``(raw_t, pre_t, duracion_s)``, donde cada transcripción es el dict de
    ``BasicPitchTranscriber.transcribe`` (sin POST-DSP: el POST se aplica después).
    """
    import librosa

    if not tg.evaluable:
        raise ValueError(f"{tg.track_id}/{tg.group} no es evaluable (faltan MIDI: {tg.missing_midi}).")
    signal, sr = librosa.load(str(tg.mix_path), sr=None, mono=False, offset=start, duration=duration)
    separation = engine.separate(signal, sr=sr)
    if tg.group not in separation.stems:
        raise ValueError(f"{model} no entregó el grupo {tg.group!r}.")
    stem = separation.stems[tg.group].mono(SR_TRANSCRIPTION)

    transcriber = engine.transcriber
    raw_t = transcriber.transcribe(stem.audio, sr=SR_TRANSCRIPTION)
    pre_audio = pre_processor.process(stem.audio.copy(), stem.sr)
    pre_t = transcriber.transcribe(pre_audio, sr=SR_TRANSCRIPTION)
    return raw_t, pre_t, separation.input_audio.duration


def run_conditions(tg: TrackGroup, engine, pre_processor, post_processor,
                   start: float = 0.0, duration: Optional[float] = None,
                   model: str = "htdemucs", midi_dir: Optional[Union[str, Path]] = None) -> list[dict]:
    """Corre las 4 condiciones sobre un track × grupo y devuelve filas del contrato.

    Separa ``mix.wav`` una sola vez y transcribe dos veces (stem y stem con PRE-DSP);
    el POST-DSP se aplica sobre esas mismas notas, así las 4 condiciones comparten audio.
    Si ``midi_dir`` se indica, guarda cada MIDI como ``<track>_<grupo>_<condicion>.mid``
    (los usa el notebook de análisis de errores).
    """
    from .benchmark import evaluate_prediction, load_reference_midis, transpose_midi

    raw_t, pre_t, total = transcribe_stem(tg, engine, pre_processor, start, duration, model)

    def post(t):
        return post_processor.process(t["raw_note_events"], base_midi=t["raw_midi"])[1]

    predictions = {"raw": raw_t["raw_midi"], "pre": pre_t["raw_midi"],
                   "post": post(raw_t), "prepost": post(pre_t)}

    shift = reference_transpose(tg.group)
    reference = load_reference_midis(tg.midi_paths, start=start, duration=total)
    if shift:
        reference = transpose_midi(reference, shift)

    rows = []
    for key, _, pre_on, post_on in CONDITIONS:
        if midi_dir is not None:
            Path(midi_dir).mkdir(parents=True, exist_ok=True)
            predictions[key].write(str(Path(midi_dir) / f"{tg.track_id}_{tg.group}_{key}.mid"))
        m = evaluate_prediction(reference, predictions[key], total)
        rows.append({
            "track_id": tg.track_id, "grupo": tg.group, "stems_ref": "+".join(tg.stem_ids),
            "inst_class": "+".join(sorted(set(tg.inst_classes))), "modelo_demucs": model,
            "condicion": key, "pre_dsp": int(pre_on), "post_dsp": int(post_on),
            "inicio_s": start, "duracion_s": round(total, 3), "ref_transpose": shift,
            **{k: m[k] for k in METRICS}, "n_ref": m["Notas GT"], "n_pred": m["Notas predichas"],
            "estado": m["estado"],
        })
    return rows


# --- Auditoría del POST-DSP (notebook 02) -------------------------------------------

# Basic Pitch descarta por su cuenta las notas más cortas que esto (``minimum_note_length``
# por defecto de ``basic_pitch.inference.predict``, que ``src/`` no cambia).
BASIC_PITCH_MIN_NOTE_S = 0.1277

POST_REASONS = ("ninguno", "duracion", "tesitura", "velocidad")

NOTE_COLUMNS = ("track_id", "grupo", "fuente", "onset_s", "offset_s", "duracion_s",
                "pitch", "velocidad", "motivo")


def post_reason(duration: float, pitch: int, vel_127: int, post) -> str:
    """Qué filtro del ``NotePostProcessor`` elimina esta nota (uno de ``POST_REASONS``).

    ``vel_127`` ya viene escalada a [1, 127], como la compara ``NotePostProcessor.process``.
    """
    if post.min_duration_sec is not None and duration  < post.min_duration_sec:
        return "duracion"
    
    # Filtro 2: Rango de pitch (tesitura)
    if post.pitch_range is not None:
        p_min, p_max = post.pitch_range
        if not (p_min <= pitch <= p_max):
            return "tesitura"
    
    # Filtro 3: Velocidad mínima
    if post.min_velocity is not None:
        thresh_127 = int(round(127 * post.min_velocity)) if post.min_velocity <= 1.0 else int(post.min_velocity)
        if vel_127 < thresh_127:
            return "velocidad"
    
    return "ninguno"
    



def audit_post_dsp(tg: TrackGroup, transcriptions: dict, post_processor) -> list[dict]:
    """Una fila por nota cruda de Basic Pitch con el motivo por el que el POST-DSP la elimina.

    ``transcriptions`` mapea la fuente (``"raw"``, ``"pre"``) al dict de ``transcribe``.
    Las filas siguen ``NOTE_COLUMNS``; se escriben con ``write_rows(..., NOTE_COLUMNS)``.
    """
    rows = []
    for fuente, t in transcriptions.items():
        for onset, offset, pitch, velocity, *_ in t["raw_note_events"]:
            vel_127 = max(1, min(127, int(round(127 * velocity)) if velocity <= 1.0 else int(velocity)))
            rows.append({
                "track_id": tg.track_id, "grupo": tg.group, "fuente": fuente,
                "onset_s": round(onset, 4), "offset_s": round(offset, 4),
                "duracion_s": round(offset - onset, 4), "pitch": int(pitch), "velocidad": vel_127,
                "motivo": post_reason(offset - onset, int(pitch), vel_127, post_processor),
            })
    return rows


def midi_to_note_events(midi) -> list[tuple[float, float, int, float, None]]:
    """Convierte notas de un ``PrettyMIDI`` en tuplas compatibles con ``NotePostProcessor``."""
    events = []
    for instrument in midi.instruments:
        if instrument.is_drum:
            continue
        for note in instrument.notes:
            events.append((float(note.start), float(note.end), int(note.pitch), float(note.velocity) / 127.0, None))
    events.sort(key=lambda e: (e[0], e[2]))
    return events


def reevaluate_post_from_midis(
    groups: Iterable[TrackGroup],
    midi_dir: Union[str, Path],
    post_processor,
    start: float = 0.0,
    duration: float = 30.0,
    model: str = "htdemucs",
    out_midi_dir: Optional[Union[str, Path]] = None,
) -> list[dict]:
    """Re-evalúa las 4 condiciones del 2×2 aplicando ``post_processor`` a los MIDI crudos ya guardados."""
    import pretty_midi

    from .benchmark import evaluate_prediction, load_reference_midis, transpose_midi

    midi_dir = Path(midi_dir)
    rows = []
    for tg in groups:
        if not tg.evaluable:
            continue
        raw_midi = pretty_midi.PrettyMIDI(str(midi_dir / f"{tg.track_id}_{tg.group}_raw.mid"))
        pre_midi = pretty_midi.PrettyMIDI(str(midi_dir / f"{tg.track_id}_{tg.group}_pre.mid"))

        _, post_midi = post_processor.process(midi_to_note_events(raw_midi), base_midi=raw_midi)
        _, prepost_midi = post_processor.process(midi_to_note_events(pre_midi), base_midi=pre_midi)
        predictions = {"raw": raw_midi, "pre": pre_midi, "post": post_midi, "prepost": prepost_midi}

        shift = reference_transpose(tg.group)
        reference = load_reference_midis(tg.midi_paths, start=start, duration=duration)
        if shift:
            reference = transpose_midi(reference, shift)

        for key, _, pre_on, post_on in CONDITIONS:
            if out_midi_dir is not None:
                Path(out_midi_dir).mkdir(parents=True, exist_ok=True)
                predictions[key].write(str(Path(out_midi_dir) / f"{tg.track_id}_{tg.group}_{key}.mid"))
            m = evaluate_prediction(reference, predictions[key], duration)
            rows.append({
                "track_id": tg.track_id, "grupo": tg.group, "stems_ref": "+".join(tg.stem_ids),
                "inst_class": "+".join(sorted(set(tg.inst_classes))), "modelo_demucs": model,
                "condicion": key, "pre_dsp": int(pre_on), "post_dsp": int(post_on),
                "inicio_s": start, "duracion_s": round(duration, 3), "ref_transpose": shift,
                **{k: m[k] for k in METRICS}, "n_ref": m["Notas GT"], "n_pred": m["Notas predichas"],
                "estado": m["estado"],
            })
    return rows


def collect_note_diagnostics(
    groups: Iterable[TrackGroup],
    midi_dir: Union[str, Path],
    start: float = 0.0,
    duration: float = 30.0,
) -> dict:
    """Recolecta distribuciones de GT, Verdaderos Positivos (TP) y Falsos Positivos (FP)."""
    import mir_eval
    import numpy as np
    import pretty_midi

    from .benchmark import ONSET_TOL, PITCH_TOL_CENTS, load_reference_midis, midi_to_intervals_and_pitches, transpose_midi

    midi_dir = Path(midi_dir)
    out = {
        "gt_durs": [], "gt_pitches": [],
        "raw": {"tp_vel": [], "fp_vel": [], "tp_dur": [], "fp_dur": [], "pitches": []},
        "pre": {"tp_vel": [], "fp_vel": [], "tp_dur": [], "fp_dur": [], "pitches": []},
    }
    for tg in groups:
        if not tg.evaluable:
            continue
        ref = load_reference_midis(tg.midi_paths, start=start, duration=duration)
        shift = reference_transpose(tg.group)
        if shift:
            ref = transpose_midi(ref, shift)
        for inst in ref.instruments:
            for n in inst.notes:
                out["gt_durs"].append(n.end - n.start)
                out["gt_pitches"].append(n.pitch)

        ref_int, ref_p = midi_to_intervals_and_pitches(ref)
        for fuente in ("raw", "pre"):
            mid = pretty_midi.PrettyMIDI(str(midi_dir / f"{tg.track_id}_{tg.group}_{fuente}.mid"))
            notes = sorted(
                (n.start, n.end, n.pitch, n.velocity)
                for inst in mid.instruments if not inst.is_drum for n in inst.notes
            )
            out[fuente]["pitches"].extend(p for _, _, p, _ in notes)
            if not notes or not len(ref_int):
                continue
            est_int = np.array([(s, e) for s, e, _, _ in notes])
            est_p = np.array([pretty_midi.note_number_to_hz(p) for _, _, p, _ in notes])
            matched = mir_eval.transcription.match_notes(
                ref_int, ref_p, est_int, est_p,
                onset_tolerance=ONSET_TOL, pitch_tolerance=PITCH_TOL_CENTS, offset_ratio=None,
            )
            matched_est = {j for _, j in matched}
            for j, (s, e, _, v) in enumerate(notes):
                bucket = "tp" if j in matched_est else "fp"
                out[fuente][f"{bucket}_vel"].append(v)
                out[fuente][f"{bucket}_dur"].append(e - s)
    return out


def synthesize_midi_bass(midi, duration: float = 30.0, sr: int = SR_TRANSCRIPTION):
    """Sintetiza un ``PrettyMIDI`` con timbre de bajo pulsado (audible en parlantes de laptop)."""
    import numpy as np
    import pretty_midi

    n_samples = int(round(duration * sr))
    audio = np.zeros(n_samples, dtype=np.float32)
    for inst in midi.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            i0 = max(0, int(round(note.start * sr)))
            i1 = min(n_samples, int(round(note.end * sr)))
            if i1 <= i0:
                continue
            t = np.arange(i1 - i0, dtype=np.float32) / sr
            f0 = float(pretty_midi.note_number_to_hz(note.pitch))
            # Fundamental + 2º y 3er armónico suaves para que graves como D2 (73 Hz) se oigan claros
            wave = (
                1.00 * np.sin(2 * np.pi * f0 * t)
                + 0.65 * np.sin(2 * np.pi * 2 * f0 * t)
                + 0.30 * np.sin(2 * np.pi * 3 * f0 * t)
            )
            env = np.exp(-1.4 * t)
            attack = min(len(t), max(1, int(0.008 * sr)))
            release = min(len(t), max(1, int(0.020 * sr)))
            env[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
            env[-release:] *= np.linspace(1.0, 0.0, release, dtype=np.float32)
            amp = (float(note.velocity) / 127.0) ** 0.85
            audio[i0:i1] += amp * env * wave
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = (audio / peak * 0.85).astype(np.float32)
    return audio
