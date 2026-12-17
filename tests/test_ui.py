"""Тесты для ui.py без запуска Streamlit-приложения."""
import pytest

from calculations import DISPLAY_COLUMNS, TABLE_COLUMNS, find_valid_variants
from ui import _column_configuration, _detail_table


class TestColumnConfiguration:
    def test_columns_and_order(self):
        config = _column_configuration()
        assert list(config.keys()) == list(TABLE_COLUMNS)


class TestDetailTable:
    def test_shape_and_columns(self):
        df = find_valid_variants(15.0, 300.0, 400e3)
        if df.empty:
            pytest.skip("Нет валидных вариантов")
        selected = df.iloc[0]
        detail = _detail_table(selected)
        assert list(detail.columns) == ["Параметр", "Значение"]
        assert len(detail) == len(DISPLAY_COLUMNS) - 1
        assert "ID" not in detail["Параметр"].tolist()
