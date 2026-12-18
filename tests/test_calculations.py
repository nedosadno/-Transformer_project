"""Тесты для calculations.py."""
import math

import pandas as pd
import pytest

from calculations import (
    DISPLAY_COLUMNS,
    TABLE_COLUMNS,
    _layers_ok,
    _variant_to_row,
    equivalent_wire_diameter_m,
    evaluate_transformer,
    find_valid_variants,
    format_table_for_display,
    magnetizing_inductance_h,
    max_frequency_for_simple_skin_model_hz,
    pareto_mask,
    skin_depth_m,
    skin_effect_factor,
    split_into_layers,
    winding_length_m,
)
from config import (
    AE,
    B_SAT,
    LE,
    MU0,
    MU_R,
    STRAND_DIAMETER_M,
    WIRE_TYPES,
)

THICK = "ЛЭПКО 175×0.10 (толстый)"
THIN = "ЛЭПКО 49×0.10 (тонкий)"


class TestEquivalentWireDiameter:
    def test_basic(self):
        d = equivalent_wire_diameter_m(1.0)
        assert d == pytest.approx(math.sqrt(4.0 / math.pi) * 1e-3, rel=1e-9)

    def test_zero_raises(self):
        with pytest.raises(ValueError):
            equivalent_wire_diameter_m(0.0)

    def test_negative_raises(self):
        with pytest.raises(ValueError):
            equivalent_wire_diameter_m(-1.0)


class TestSplitIntoLayers:
    def test_exact_multiple(self):
        assert split_into_layers(20, 10) == [10, 10]

    def test_with_remainder(self):
        assert split_into_layers(25, 10) == [10, 10, 5]

    def test_less_than_one_layer(self):
        assert split_into_layers(5, 10) == [5]

    def test_zero_turns(self):
        assert split_into_layers(0, 10) == []

    def test_negative_turns_raises(self):
        with pytest.raises(ValueError):
            split_into_layers(-1, 10)

    def test_zero_per_layer_raises(self):
        with pytest.raises(ValueError):
            split_into_layers(10, 0)


class TestMagnetizingInductance:
    def test_formula(self):
        n1, gap = 10, 1.0
        expected = MU0 * n1 ** 2 * AE / (LE / MU_R + gap * 1e-3)
        assert magnetizing_inductance_h(n1, gap) == pytest.approx(expected)

    def test_zero_gap_ok(self):
        assert magnetizing_inductance_h(10, 0.0) > 0

    def test_zero_n1_raises(self):
        with pytest.raises(ValueError):
            magnetizing_inductance_h(0, 1.0)

    def test_negative_gap_raises(self):
        with pytest.raises(ValueError):
            magnetizing_inductance_h(10, -1.0)


class TestSkinDepth:
    def test_at_400khz(self):
        delta = skin_depth_m(400e3)
        assert 0.09e-3 < delta < 0.12e-3

    def test_nonpositive_frequency_raises(self):
        with pytest.raises(ValueError):
            skin_depth_m(0)
        with pytest.raises(ValueError):
            skin_depth_m(-1)


class TestSkinEffectFactor:
    def test_consistency_with_max_frequency(self):
        """При частоте из max_frequency_for_simple_skin_model_hz x == 1."""
        f = max_frequency_for_simple_skin_model_hz()
        k, delta, x = skin_effect_factor(f)
        assert x == pytest.approx(1.0, rel=1e-6)
        assert k == pytest.approx(1.0 + 1.0 / 48.0, rel=1e-6)
        assert delta == pytest.approx(skin_depth_m(f))

    def test_above_limit_raises(self):
        f = max_frequency_for_simple_skin_model_hz() * 1.5
        with pytest.raises(ValueError):
            skin_effect_factor(f)

    def test_low_frequency_is_near_one(self):
        k, _, x = skin_effect_factor(1e3)
        assert x < 0.1
        assert k == pytest.approx(1.0, abs=1e-7)

    def test_returned_x_matches_strand_radius(self):
        f = 100e3
        _, delta, x = skin_effect_factor(f)
        assert x == pytest.approx((STRAND_DIAMETER_M / 2.0) / delta)


class TestWindingLength:
    def test_single_layer(self):
        length, layers = winding_length_m(5, WIRE_TYPES[THIN], 0.0)
        assert layers == [5]
        diameter = equivalent_wire_diameter_m(WIRE_TYPES[THIN]["area_mm2"])
        expected_turn = 71.5e-3 + 2.0 * math.pi * 0.5 * diameter
        assert length == pytest.approx(5 * expected_turn)

    def test_two_layers(self):
        _, layers = winding_length_m(25, WIRE_TYPES[THIN], 0.0)
        assert layers == [17, 8]

    def test_radial_offset_extends_length(self):
        offset = 0.005
        length1, _ = winding_length_m(17, WIRE_TYPES[THIN], 0.0)
        length2, _ = winding_length_m(17, WIRE_TYPES[THIN], offset)
        assert (length2 - length1) == pytest.approx(17 * 2 * math.pi * offset)


class TestLayersOk:
    def test_within_limits(self):
        assert _layers_ok(THICK, THIN, 2, 3)

    def test_sum_exceeds_same_wire(self):
        assert not _layers_ok(THICK, THICK, 2, 2)

    def test_exactly_at_limit(self):
        assert _layers_ok(THICK, THIN, 3, 4)


class TestEvaluateTransformer:
    def _call(self, **overrides):
        params = dict(
            n1=20,
            turn_ratio=5,
            gap_mm=1.0,
            primary_name=THICK,
            secondary_name=THIN,
            i1_peak_a=15.0,
            voltage_peak_v=300.0,
            frequency_hz=400e3,
        )
        params.update(overrides)
        return evaluate_transformer(**params)

    def test_known_values(self):
        r = self._call()
        expected_lm = MU0 * 20 ** 2 * AE / (LE / MU_R + 1.0 * 1e-3)
        expected_bu = 300.0 / (2 * math.pi * 400e3 * 20 * AE)
        expected_bi = expected_lm * 15.0 / (20 * AE)

        assert r["lm_h"] == pytest.approx(expected_lm)
        assert r["b_voltage_t"] == pytest.approx(expected_bu)
        assert r["b_current_t"] == pytest.approx(expected_bi)
        assert r["b_max_t"] == max(expected_bi, expected_bu)
        assert r["al_nh"] == pytest.approx(expected_lm / 20 ** 2 * 1e9)
        assert r["i1_rms_a"] == pytest.approx(15.0 / math.sqrt(2))
        assert r["i2_rms_a"] == pytest.approx(15.0 / 5.0 / math.sqrt(2))
        assert r["n2"] == 100
        assert r["wire_label"] == f"{THICK} / {THIN}"
        assert r["skin_factor"] > 1.0
        assert r["p_length_m"] > 0 and r["s_length_m"] > 0
        assert r["r1_dc_ohm"] > 0 and r["r2_dc_ohm"] > 0

    @pytest.mark.parametrize(
        "field,value",
        [
            ("i1_peak_a", 0),
            ("voltage_peak_v", 0),
            ("frequency_hz", 0),
            ("n1", 0),
            ("turn_ratio", 0),
            ("gap_mm", -1.0),
        ],
    )
    def test_invalid_scalar_raises(self, field, value):
        with pytest.raises(ValueError):
            self._call(**{field: value})

    def test_unknown_wire_raises(self):
        with pytest.raises(KeyError):
            self._call(primary_name="Несуществующий")


class TestVariantToRow:
    def test_adds_display_columns_with_scaling(self):
        base = {
            "wire_label": "A / B",
            "n1": 20, "n2": 100, "turn_ratio": 5, "gap_mm": 1.0,
            "lm_h": 1e-6, "al_nh": 2.5,
            "b_current_t": 0.3, "b_voltage_t": 0.25, "b_max_t": 0.3,
            "p_layers": 2, "s_layers": 3,
            "p_length_m": 1.5, "s_length_m": 2.0,
            "r1_dc_ohm": 0.1, "r2_dc_ohm": 0.2,
            "r1_ac_ohm": 0.11, "r2_ac_ohm": 0.22,
            "i1_rms_a": 10.6, "i2_rms_a": 2.12,
            "j1_a_mm2": 7.7, "j2_a_mm2": 5.5,
            "p_cu_w": 20.0,
            "skin_depth_m": 1e-4, "skin_x": 0.5, "skin_factor": 1.0013,
            "radial_build_mm": 5.0,
        }
        row = _variant_to_row(base)
        assert row["Тип провода"] == "A / B"
        assert row["Lm (мкГн)"] == pytest.approx(1e-6 * 1e6)
        assert row["Глубина скин-слоя (мм)"] == pytest.approx(1e-4 * 1e3)
        assert row["n1"] == 20


class TestFindValidVariants:
    def test_shape(self):
        df = find_valid_variants(15.0, 300.0, 400e3)
        assert isinstance(df, pd.DataFrame)
        assert all(col in df.columns for col in DISPLAY_COLUMNS)

    def test_returns_rows_for_defaults(self):
        df = find_valid_variants(15.0, 300.0, 400e3)
        assert not df.empty, "Для дефолтных параметров должны быть варианты"

    def test_ids_sequential(self):
        df = find_valid_variants(15.0, 300.0, 400e3)
        if df.empty:
            pytest.skip("Нет валидных вариантов")
        assert list(df["ID"]) == list(range(1, len(df) + 1))

    def test_b_max_within_saturation(self):
        df = find_valid_variants(15.0, 300.0, 400e3)
        if df.empty:
            pytest.skip("Нет валидных вариантов")
        assert (df["B максимальная (Тл)"] <= B_SAT).all()

    def test_layer_limit_respected(self):
        df = find_valid_variants(15.0, 300.0, 400e3)
        if df.empty:
            pytest.skip("Нет валидных вариантов")
        for _, row in df.iterrows():
            primary, secondary = row["Тип провода"].split(" / ")
            p_max = WIRE_TYPES[primary]["max_layers"]
            s_max = WIRE_TYPES[secondary]["max_layers"]
            p_layers = row["Слоёв первичной обмотки"]
            s_layers = row["Слоёв вторичной обмотки"]
            if primary == secondary:
                assert p_layers + s_layers <= p_max
            else:
                assert p_layers <= p_max
                assert s_layers <= s_max

    def test_impossible_voltage_returns_empty(self):
        df = find_valid_variants(15.0, 100_000.0, 400e3)
        assert df.empty
        assert list(df.columns) == DISPLAY_COLUMNS

    def test_frequency_above_skin_model_raises(self):
        f = max_frequency_for_simple_skin_model_hz() * 1.5
        with pytest.raises(ValueError):
            find_valid_variants(15.0, 300.0, f)

    @pytest.mark.parametrize(
        "args",
        [(0, 300, 400e3), (15, 0, 400e3), (15, 300, 0)],
    )
    def test_invalid_scalars_raise(self, args):
        with pytest.raises(ValueError):
            find_valid_variants(*args)


class TestFormatTableForDisplay:
    def test_columns(self):
        df = find_valid_variants(15.0, 300.0, 400e3)
        if df.empty:
            pytest.skip("Нет валидных вариантов")
        formatted = format_table_for_display(df)
        assert list(formatted.columns) == TABLE_COLUMNS

    def test_missing_column_raises(self):
        with pytest.raises(ValueError):
            format_table_for_display(pd.DataFrame({"ID": [1]}))


class TestDisplayColumnsStructure:
    def test_table_is_prefix_of_display(self):
        assert TABLE_COLUMNS == DISPLAY_COLUMNS[:7]

    def test_display_columns_unique(self):
        assert len(DISPLAY_COLUMNS) == len(set(DISPLAY_COLUMNS))

    def test_display_columns_start_with_id(self):
        assert DISPLAY_COLUMNS[0] == "ID"


class TestParetoMask:
    def test_simple_2d_min_min(self):
        df = pd.DataFrame({
            "a": [1.0, 2.0, 2.0, 3.0],
            "b": [3.0, 2.0, 4.0, 2.0],
        })
        mask = pareto_mask(df, [("a", "min"), ("b", "min")])
        # (1, 3) и (2, 2) не доминируют друг друга; остальные доминируемы.
        assert mask.tolist() == [True, True, False, False]

    def test_min_max_directions(self):
        df = pd.DataFrame({"cost": [10.0, 20.0], "gain": [5.0, 10.0]})
        mask = pareto_mask(df, [("cost", "min"), ("gain", "max")])
        assert mask.tolist() == [True, True]

    def test_duplicate_points_both_non_dominated(self):
        df = pd.DataFrame({"a": [1.0, 1.0], "b": [2.0, 2.0]})
        mask = pareto_mask(df, [("a", "min"), ("b", "min")])
        assert mask.tolist() == [True, True]

    def test_empty_frame(self):
        df = pd.DataFrame(columns=["a", "b"])
        mask = pareto_mask(df, [("a", "min"), ("b", "min")])
        assert mask.empty

    def test_missing_column_raises(self):
        df = pd.DataFrame({"a": [1.0]})
        with pytest.raises(KeyError):
            pareto_mask(df, [("a", "min"), ("b", "min")])

    def test_invalid_direction_raises(self):
        df = pd.DataFrame({"a": [1.0], "b": [2.0]})
        with pytest.raises(ValueError):
            pareto_mask(df, [("a", "up")])

    def test_real_variants_have_pareto_subset(self):
        df = find_valid_variants(15.0, 300.0, 400e3)
        if df.empty:
            pytest.skip("Нет валидных вариантов")
        mask = pareto_mask(
            df,
            [
                ("Потери в меди (Вт)", "min"),
                ("Радиальная толщина намотки (мм)", "min"),
            ],
        )
        assert mask.any()
        assert mask.sum() <= len(df)
