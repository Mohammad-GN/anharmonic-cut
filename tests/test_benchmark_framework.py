"""Milestone 7 tests: Configurable benchmark framework, Omax modes, unified raw constants, and plotting.

Covers all 12 required validation areas:
1. Changing MAX_ORDER automatically builds all required orders.
2. O6 symbolic system constructed purely from configuration.
3. Generator selection, parameter passing, and invalid input rejection.
4. Truncation selection, parameter passing, and non-finite-closing rejection.
5. Omax 'off', 'omax_only', and 'compare' modes.
6. Invalid Omax/truncation and Omax order combinations rejected clearly.
7. Omax results retain valid basis/operator mappings and metadata.
8. MKU and Reduced bilinear raw-constant export (with '#' preamble and exact schema).
9. Wegner cubic raw-constant export (equation_degree == 3, preserved triples).
10. Exact-rational reconstruction for full and Omax-pruned bilinear & cubic systems.
11. Comparison plot generation with ED reference and SAVE_PLOT_DATA toggle.
12. Reduced(qp=0) plots include only genuinely decoupled energy levels (E0 only, no E1).
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from anharmonic_cut import (
    CompositeTruncation,
    DegreeTruncation,
    MKUGenerator,
    ParticleNumberTruncation,
    PerturbativeOrderTruncation,
    ReducedGenerator,
    WegnerFlowEquationSystem,
    WegnerGenerator,
)
from anharmonic_cut.benchmark import (
    BenchmarkPlotter,
    BenchmarkRunner,
    RAW_CONSTANTS_COLUMNS,
    build_generator,
    build_truncation,
    load_config_module,
    read_raw_constants_csv,
    validate_and_resolve_config,
)


def _minimal_raw_config(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "OMEGA": 1.0,
        "G_MIN": 0.0,
        "G_MAX": 0.2,
        "G_STEP": 0.1,
        "ENERGY_LEVELS": (0, 1),
        "RUN_PRIMARY": True,
        "MIN_ORDER": 2,
        "MAX_ORDER": 3,
        "GENERATOR": {"type": "MKU", "params": {}},
        "TRUNCATION": {"type": "perturbative_order", "params": {}},
        "OMAX": {"mode": "off", "target_qp": 1, "orders": [3]},
        "COMPARISON_CASES": [],
        "SYMMETRY": "Hermitian",
        "ROD_CONVENTION": "rod_weighted",
        "INTEGRATOR": {
            "type": "AdaptiveRKA",
            "l_start": 0.0,
            "l_max": 25.0,
            "step_size": 1e-3,
            "energy_max_step_size": 0.1,
            "rod_max_step_size": 0.1,
            "rod_tol": 1e-8,
            "div_limit": 100.0,
            "rtol": 1e-10,
            "atol": 1e-10,
            "spectrum_residual_rod_tol": 1e-6,
        },
        "ED_CONFIG": {"cutoffs": [20, 40, 60], "tol": 1e-10},
        "DEFAULT_ROD_COUPLINGS": [0.1, 0.2],
        "ENERGY_INSET": {"enabled": False, "g_min": 0.05, "g_max": 0.15},
        "SAVE_PLOT_DATA": False,
        "OUTPUT_NAME": "test_bench",
    }
    base.update(overrides)
    return base


class TestBenchmarkConfigurationAndFactories(unittest.TestCase):
    """Tests 1–6: Dynamic order sweeps, generator/truncation factories, Omax validation."""

    def test_max_order_automatically_resolves_all_orders_including_o6(self) -> None:
        cfg = validate_and_resolve_config(_minimal_raw_config(MIN_ORDER=2, MAX_ORDER=6))
        self.assertEqual([r.run_id for r in cfg.runs], ["MKU_O2", "MKU_O3", "MKU_O4", "MKU_O5", "MKU_O6"])
        self.assertEqual([r.order for r in cfg.runs], [2, 3, 4, 5, 6])

        # Actually build the O6 symbolic system purely from config without editing scripts
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_o6_only = validate_and_resolve_config(_minimal_raw_config(MIN_ORDER=6, MAX_ORDER=6))
            res = BenchmarkRunner().run(
                cfg_o6_only,
                results_root=tmp_path / "res",
                figures_root=tmp_path / "fig",
            )
            r6 = res.run_results["MKU_O6"]
            self.assertEqual(r6.system.num_operators, 21)
            self.assertEqual(r6.system.num_combined_terms, 266)
            self.assertTrue(res.raw_reconstruction["MKU_O6"]["exact_rational_match"])
            self.assertEqual(res.raw_reconstruction["MKU_O6"]["raw_rows_read"], 444)

    def test_generator_selection_and_invalid_rejection(self) -> None:
        g_mku, t_mku, p_mku = build_generator({"type": "MKU", "params": {}})
        self.assertIsInstance(g_mku, MKUGenerator)
        self.assertEqual((t_mku, p_mku), ("MKU", {}))

        g_red, t_red, p_red = build_generator({"type": "Reduced", "params": {"qp": 2}})
        self.assertIsInstance(g_red, ReducedGenerator)
        self.assertEqual(g_red.qp, 2)
        self.assertEqual((t_red, p_red), ("Reduced", {"qp": 2}))

        g_weg, t_weg, p_weg = build_generator(
            {"type": "Wegner", "params": {"truncate_generator": False}}
        )
        self.assertIsInstance(g_weg, WegnerGenerator)
        self.assertFalse(g_weg.truncate_generator)
        self.assertEqual((t_weg, p_weg), ("Wegner", {"truncate_generator": False}))

        with self.assertRaises(ValueError):
            build_generator({"type": "UnknownGen", "params": {}})
        with self.assertRaises(ValueError):
            build_generator({"type": "MKU", "params": {"qp": 1}})
        with self.assertRaises(ValueError):
            build_generator({"type": "Reduced", "params": {"qp": -1}})
        with self.assertRaises(ValueError):
            build_generator({"type": "Wegner", "params": {"truncate_generator": "yes"}})

    def test_truncation_selection_and_non_finite_closing_rejection(self) -> None:
        t_pert, _, _, ord_p = build_truncation({"type": "perturbative_order", "order": 3})
        self.assertIsInstance(t_pert, PerturbativeOrderTruncation)
        self.assertEqual(ord_p, 3)

        t_deg, _, _, ord_d = build_truncation({"type": "degree", "params": {"max_degree": 4}})
        self.assertIsInstance(t_deg, DegreeTruncation)
        self.assertIsNone(ord_d)

        t_pn, _, _, _ = build_truncation({"type": "particle_number", "params": {"max_n": 3}})
        self.assertIsInstance(t_pn, ParticleNumberTruncation)

        t_comp, _, _, ord_c = build_truncation(
            {
                "type": "composite",
                "params": {
                    "schemes": [
                        {"type": "perturbative_order", "order": 2},
                        {"type": "bandwidth", "params": {"max_band": 4}},
                    ]
                },
            }
        )
        self.assertIsInstance(t_comp, CompositeTruncation)
        self.assertEqual(ord_c, 2)

        # Standalone non-finite-closing schemes must be rejected loudly
        with self.assertRaises(ValueError):
            build_truncation({"type": "none"})
        with self.assertRaises(ValueError):
            build_truncation({"type": "bandwidth", "params": {"max_band": 4}})
        with self.assertRaises(ValueError):
            build_truncation(
                {
                    "type": "composite",
                    "params": {"schemes": [{"type": "bandwidth", "params": {"max_band": 4}}]},
                }
            )
        with self.assertRaises(ValueError):
            build_truncation({"type": "unknown_scheme"})

    def test_omax_modes_and_invalid_combinations_rejected(self) -> None:
        # Mode: off
        cfg_off = validate_and_resolve_config(
            _minimal_raw_config(MIN_ORDER=4, MAX_ORDER=4, OMAX={"mode": "off"})
        )
        self.assertEqual([r.run_id for r in cfg_off.runs], ["MKU_O4"])
        self.assertFalse(cfg_off.runs[0].omax.enabled)

        # Mode: omax_only
        cfg_only = validate_and_resolve_config(
            _minimal_raw_config(
                MIN_ORDER=4, MAX_ORDER=4, OMAX={"mode": "omax_only", "target_qp": 1, "orders": [4]}
            )
        )
        self.assertEqual([r.run_id for r in cfg_only.runs], ["MKU_O4_omax_qp1"])
        self.assertTrue(cfg_only.runs[0].omax.enabled)

        # Mode: compare
        cfg_cmp = validate_and_resolve_config(
            _minimal_raw_config(
                MIN_ORDER=4, MAX_ORDER=4, OMAX={"mode": "compare", "target_qp": 1, "orders": [4]}
            )
        )
        self.assertEqual([r.run_id for r in cfg_cmp.runs], ["MKU_O4", "MKU_O4_omax_qp1"])
        self.assertIsNotNone(cfg_cmp.runs[0].omax_pair_key)
        self.assertEqual(cfg_cmp.runs[0].omax_pair_key, cfg_cmp.runs[1].omax_pair_key)

        # Invalid: Omax on non-perturbative DegreeTruncation
        with self.assertRaises(ValueError):
            validate_and_resolve_config(
                _minimal_raw_config(
                    TRUNCATION={"type": "degree", "params": {"max_degree": 4}},
                    OMAX={"mode": "omax_only", "target_qp": 1},
                )
            )
        # Invalid: Omax max_order > underlying perturbative order
        with self.assertRaises(ValueError):
            validate_and_resolve_config(
                _minimal_raw_config(
                    MIN_ORDER=3,
                    MAX_ORDER=3,
                    OMAX={"mode": "omax_only", "target_qp": 1, "orders": [3], "max_order": 4},
                )
            )
        # Invalid: unknown Omax mode
        with self.assertRaises(ValueError):
            validate_and_resolve_config(_minimal_raw_config(OMAX={"mode": "invalid_mode"}))

    def test_load_config_module_from_python_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "sample_cfg.py"
            cfg_file.write_text(
                "OMEGA = 1.0\n"
                "G_MIN = 0.0\n"
                "G_MAX = 0.2\n"
                "G_STEP = 0.1\n"
                "ENERGY_LEVELS = (0, 1)\n"
                "RUN_PRIMARY = True\n"
                "MIN_ORDER = 2\n"
                "MAX_ORDER = 5\n"
                "GENERATOR = {'type': 'MKU', 'params': {}}\n"
                "TRUNCATION = {'type': 'perturbative_order', 'params': {}}\n"
                "OMAX = {'mode': 'off'}\n"
                "SAVE_PLOT_DATA = False\n"
                "OUTPUT_NAME = 'mku_benchmark'\n",
                encoding="utf-8",
            )
            raw = load_config_module(cfg_file)
            cfg = validate_and_resolve_config(raw)
            self.assertEqual(cfg.output_name, "mku_benchmark")
            self.assertEqual([r.run_id for r in cfg.runs], ["MKU_O2", "MKU_O3", "MKU_O4", "MKU_O5"])
            self.assertFalse(cfg.save_plot_data)
            self.assertEqual(cfg.primary_omax_mode, "off")


class TestBenchmarkExecutionRawConstantsAndPlots(unittest.TestCase):
    """Tests 7–12: Omax mapping, bilinear & cubic raw constants, exact reconstruction, plots, Reduced(qp)."""

    def test_omax_bilinear_reduced_and_wegner_cubic_raw_reconstruction_and_plots(self) -> None:
        raw_cfg = _minimal_raw_config(
            RUN_PRIMARY=False,
            COMPARISON_CASES=[
                {
                    "name": "MKU_O4",
                    "label": "MKU O4",
                    "comparison_group": "mixed_demo",
                    "generator": {"type": "MKU", "params": {}},
                    "truncation": {"type": "perturbative_order", "order": 4},
                    "omax": {"mode": "compare", "target_qp": 1},
                },
                {
                    "name": "Reduced_qp1_O2",
                    "label": "Reduced(qp=1) O2",
                    "comparison_group": "mixed_demo",
                    "generator": {"type": "Reduced", "params": {"qp": 1}},
                    "truncation": {"type": "perturbative_order", "order": 2},
                    "omax": {"mode": "off"},
                },
                {
                    "name": "Wegner_O2",
                    "label": "Wegner O2",
                    "comparison_group": "mixed_demo",
                    "generator": {"type": "Wegner", "params": {"truncate_generator": True}},
                    "truncation": {"type": "perturbative_order", "order": 2},
                    "omax": {"mode": "compare", "target_qp": 1},
                },
            ],
            SAVE_PLOT_DATA=False,
        )
        cfg = validate_and_resolve_config(raw_cfg)

        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "results"
            fig_dir = Path(tmp) / "figures"
            res = BenchmarkRunner().run(cfg, results_root=res_dir, figures_root=fig_dir)
            figs = BenchmarkPlotter().plot_all(res)

            # Default SAVE_PLOT_DATA=False must NOT generate energy_curves.csv or rod_curves.csv
            self.assertFalse((res_dir / "energy_curves.csv").exists())
            self.assertFalse((res_dir / "rod_curves.csv").exists())

            # Verify Omax basis mapping & metadata for both MKU O4 and cubic Wegner O2
            mku_omax = res.run_results["MKU_O4_omax_qp1"]
            self.assertIsNotNone(mku_omax.omax_result)
            assert mku_omax.omax_result is not None
            self.assertEqual(mku_omax.system.num_operators, 9)
            self.assertEqual(mku_omax.system.num_combined_terms, 38)

            weg_full = res.run_results["Wegner_O2_full"]
            weg_omax = res.run_results["Wegner_O2_omax_qp1"]
            self.assertIsInstance(weg_full.system, WegnerFlowEquationSystem)
            self.assertIsInstance(weg_omax.system, WegnerFlowEquationSystem)
            self.assertLessEqual(weg_omax.system.num_operators, weg_full.system.num_operators)

            # Verify unified raw_constants.csv preamble, schema, bilinear & cubic rows, and reconstruction
            raw_csv = res_dir / "flow_equations" / "raw_constants.csv"
            raw_text = raw_csv.read_text(encoding="utf-8")
            self.assertTrue(raw_text.startswith("# "))
            rows = read_raw_constants_csv(raw_csv)
            self.assertEqual(list(rows[0].keys()), RAW_CONSTANTS_COLUMNS)

            degrees_by_run = {r["run_id"]: int(r["equation_degree"]) for r in rows}
            self.assertEqual(degrees_by_run["MKU_O4_full"], 2)
            self.assertEqual(degrees_by_run["MKU_O4_omax_qp1"], 2)
            self.assertEqual(degrees_by_run["Reduced_qp1_O2"], 2)
            self.assertEqual(degrees_by_run["Wegner_O2_full"], 3)
            self.assertEqual(degrees_by_run["Wegner_O2_omax_qp1"], 3)

            # Every single run (full & Omax, bilinear & cubic) passes exact rational reconstruction
            for run_id in res.run_results:
                self.assertTrue(
                    res.raw_reconstruction[run_id]["exact_rational_match"],
                    msg=f"Exact reconstruction failed for {run_id}",
                )

            # Verify expected comparison plots and ROD plots were generated in default single format (PDF only)
            fig_names = {p.name for p in figs}
            for expected_stem in (
                "E0_compare_MKU_O4_OMAX_comparison",
                "E1_compare_MKU_O4_OMAX_comparison",
                "E0_compare_Wegner_O2_OMAX_comparison",
                "E0_compare_mixed_demo",
                "E1_compare_mixed_demo",
                "ROD_MKU_O4_full_vs_ell",
                "ROD_MKU_O4_omax_qp1_vs_ell",
                "ROD_Wegner_O2_full_vs_ell",
            ):
                self.assertIn(f"{expected_stem}.pdf", fig_names)
                self.assertNotIn(f"{expected_stem}.png", fig_names)

            # Manifest records figure completion and Omax pruning metadata
            manifest = json.loads((res_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["figure_generation"]["status"], "completed")
            self.assertIn("omax", manifest["runs"]["MKU_O4_omax_qp1"])

    def test_reduced_qp0_extracts_and_plots_only_decoupled_e0_level(self) -> None:
        raw_cfg = _minimal_raw_config(
            ENERGY_LEVELS=(0,),
            MIN_ORDER=2,
            MAX_ORDER=2,
            GENERATOR={"type": "Reduced", "params": {"qp": 0}},
            TRUNCATION={"type": "perturbative_order", "params": {}},
            SAVE_PLOT_DATA=True,
        )
        cfg = validate_and_resolve_config(raw_cfg)
        self.assertEqual(cfg.runs[0].decoupled_max_level, 0)

        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "results"
            fig_dir = Path(tmp) / "figures"
            res = BenchmarkRunner().run(cfg, results_root=res_dir, figures_root=fig_dir)
            figs = BenchmarkPlotter().plot_all(res)

            # SAVE_PLOT_DATA=True creates optional CSVs
            self.assertTrue((res_dir / "energy_curves.csv").exists())
            self.assertTrue((res_dir / "rod_curves.csv").exists())

            # E0 is valid & finite; E1 was not requested for Reduced(qp=0)
            r_red = res.run_results["Reduced_qp0_O2"]
            self.assertTrue(all(r_red.cut_valid_flags))
            self.assertTrue(all(x == x for x in r_red.energies_by_level[0]))
            self.assertNotIn(1, r_red.energies_by_level)

            # E0_vs_g is generated (default PDF only); E1_vs_g MUST NOT be generated for Reduced(qp=0)
            fig_names = {p.name for p in figs}
            self.assertIn("E0_vs_g.pdf", fig_names)
            self.assertNotIn("E0_vs_g.png", fig_names)
            self.assertNotIn("E1_vs_g.pdf", fig_names)


if __name__ == "__main__":
    unittest.main()
