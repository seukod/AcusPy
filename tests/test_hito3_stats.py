"""Tablas del benchmark del notebook 01 (formato del 09 del Hito 2) con datos sintéticos."""
import unittest

from src.hito3 import CONDITIONS
from src.hito3_benchmark import VARIANT_NAMES, condition_means, pre_vs_raw_counts, track_table


def make_rows(values, estado="ok"):
    """``values = {track: {condición: F_no}}`` → filas del contrato (solo lo necesario)."""
    rows = []
    for track, by_cond in values.items():
        for cond, value in by_cond.items():
            rows.append({"track_id": track, "grupo": "bass", "condicion": cond, "estado": estado,
                         "F_no": value, "F": value, "P_no": value, "R_no": value,
                         "n_ref": 10, "n_pred": 12})
    return rows


FULL = {c: 0.5 for c, *_ in CONDITIONS}


class BenchmarkTableTests(unittest.TestCase):
    def test_tabla_por_track_con_delta_contra_raw(self):
        rows = make_rows({"T2": dict(FULL, pre=0.7), "T1": dict(FULL, post=0.4)})
        out = track_table(rows)
        self.assertEqual([r["Track"] for r in out], ["T1"] * 4 + ["T2"] * 4)
        self.assertEqual([r["Variante"] for r in out[:4]], [VARIANT_NAMES[c] for c, *_ in CONDITIONS])
        self.assertEqual(out[0]["ΔF_no"], 0.0)
        self.assertAlmostEqual(out[2]["ΔF_no"], -0.1)
        self.assertAlmostEqual(out[5]["ΔF_no"], 0.2)
        self.assertEqual(set(out[0]), {"Track", "Variante", "F_no", "F", "P_no", "R_no", "ΔF_no",
                                       "Notas GT", "Notas predichas", "estado"})

    def test_delta_vacio_si_falta_raw_o_hay_error(self):
        rows = make_rows({"T1": {"pre": 0.6}})
        rows += make_rows({"T2": {c: None for c in FULL}}, estado="error: RuntimeError: x")
        out = track_table(rows)
        self.assertIsNone(out[0]["ΔF_no"])
        self.assertTrue(all(r["ΔF_no"] is None and r["F_no"] is None for r in out[1:]))

    def test_medias_por_variante_sobre_el_mismo_conjunto(self):
        rows = make_rows({"T1": dict(FULL, pre=0.7), "T2": dict(FULL, pre=0.9), "T3": {"raw": 0.0}})
        out = condition_means(rows)
        self.assertEqual([r["Variante"] for r in out], [VARIANT_NAMES[c] for c, *_ in CONDITIONS])
        self.assertEqual(out[0]["n"], 2)
        self.assertAlmostEqual(out[0]["F_no"], 0.5)
        self.assertAlmostEqual(out[1]["P_no"], 0.8)

    def test_conteo_pre_contra_raw(self):
        rows = make_rows({"T1": {"raw": 0.5, "pre": 0.6}, "T2": {"raw": 0.5, "pre": 0.4},
                          "T3": {"raw": 0.3, "pre": 0.1 + 0.2}, "T4": {"raw": 0.5}})
        out = pre_vs_raw_counts(rows)
        self.assertEqual((out["n"], out["mejoran"], out["empeoran"], out["empatan"]), (3, 1, 1, 1))
        self.assertAlmostEqual(out["ΔF_no media"], 0.0)

    def test_conteo_sin_datos(self):
        self.assertEqual(pre_vs_raw_counts([]),
                         {"n": 0, "ΔF_no media": None, "mejoran": 0, "empeoran": 0, "empatan": 0})


if __name__ == "__main__":
    unittest.main()
