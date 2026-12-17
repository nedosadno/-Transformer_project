"""Тесты для config.py — проверка согласованности констант."""
import math

import pytest

from config import (
    AE,
    B_SAT,
    GAPS_MM,
    LE,
    MEAN_TURN_LENGTH_M,
    MU0,
    MU_R,
    RHO_CU,
    STRAND_DIAMETER_M,
    TURN_RATIO_MAX,
    TURN_RATIO_MIN,
    WIRE_TYPES,
)


class TestPhysicalConstants:
    def test_mu0(self):
        assert MU0 == pytest.approx(4e-7 * math.pi)

    @pytest.mark.parametrize(
        "value",
        [AE, LE, MU_R, B_SAT, RHO_CU, MEAN_TURN_LENGTH_M, STRAND_DIAMETER_M],
    )
    def test_positive(self, value):
        assert value > 0

    def test_gaps_nonnegative(self):
        assert all(g >= 0 for g in GAPS_MM)

    def test_turn_ratio_range(self):
        assert TURN_RATIO_MIN >= 1
        assert TURN_RATIO_MAX >= TURN_RATIO_MIN


class TestWireTypes:
    def test_at_least_two_types(self):
        assert len(WIRE_TYPES) >= 2

    def test_required_keys(self):
        required = {"short", "area_mm2", "turns_per_layer", "max_layers"}
        for name, data in WIRE_TYPES.items():
            assert required.issubset(data.keys()), name

    def test_positive_geometry(self):
        for name, data in WIRE_TYPES.items():
            assert data["area_mm2"] > 0, name
            assert data["turns_per_layer"] > 0, name
            assert data["max_layers"] > 0, name
