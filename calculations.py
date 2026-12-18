"""Расчёт и отбор вариантов одного трансформатора RM14 / N41."""
from __future__ import annotations

import math
from collections import Counter
from itertools import product
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from config import (
    AE, B_SAT, GAPS_MM, LE, MEAN_TURN_LENGTH_M, MU0, MU_R, RHO_CU,
    STRAND_DIAMETER_M, TURN_RATIO_MAX, TURN_RATIO_MIN, WIRE_TYPES,
)

# (имя столбца интерфейса, внутренний ключ, множитель перевода единиц).
# Единственный источник имён столбцов: списки ниже собираются из него.
# Множитель 1 оставляет значение без изменений (в том числе строки).
_COLUMN_MAP = [
    ("Тип провода", "wire_label", 1),
    ("Витков первичной обмотки (N1)", "n1", 1),
    ("Витков вторичной обмотки (N2)", "n2", 1),
    ("Отношение витков N2/N1", "turn_ratio", 1),
    ("Зазор (мм)", "gap_mm", 1),
    ("Lm (мкГн)", "lm_h", 1e6),
    ("AL (нГн/виток²)", "al_nh", 1),
    ("B по току (Тл)", "b_current_t", 1),
    ("B по напряжению (Тл)", "b_voltage_t", 1),
    ("B максимальная (Тл)", "b_max_t", 1),
    ("Слоёв первичной обмотки", "p_layers", 1),
    ("Слоёв вторичной обмотки", "s_layers", 1),
    ("Длина первичного провода (м)", "p_length_m", 1),
    ("Длина вторичного провода (м)", "s_length_m", 1),
    ("R1 DC (Ом)", "r1_dc_ohm", 1),
    ("R2 DC (Ом)", "r2_dc_ohm", 1),
    ("R1 AC (Ом)", "r1_ac_ohm", 1),
    ("R2 AC (Ом)", "r2_ac_ohm", 1),
    ("I1 RMS (А)", "i1_rms_a", 1),
    ("I2 RMS (А)", "i2_rms_a", 1),
    ("Плотность тока первичной (А/мм²)", "j1_a_mm2", 1),
    ("Плотность тока вторичной (А/мм²)", "j2_a_mm2", 1),
    ("Потери в меди (Вт)", "p_cu_w", 1),
    ("Глубина скин-слоя (мм)", "skin_depth_m", 1e3),
    ("Отношение радиуса жилы к δ", "skin_x", 1),
    ("Поправка на скин-эффект", "skin_factor", 1),
    ("Радиальная толщина намотки (мм)", "radial_build_mm", 1),
]

# Полный перечень столбцов: используется для сортировки и подробностей.
DISPLAY_COLUMNS = ["ID"] + [name for name, _, _ in _COLUMN_MAP]
# В основную таблицу и в сравнение выводятся только первые семь столбцов.
TABLE_COLUMNS = DISPLAY_COLUMNS[:7]

# Критерии для фронта Парето: только независимые инженерные параметры.
PARETO_OBJECTIVES = {
    "Потери в меди (Вт)": "min",
    "Радиальная толщина намотки (мм)": "min",
    "B максимальная (Тл)": "min",
    "Lm (мкГн)": "max",
}


def equivalent_wire_diameter_m(area_mm2: float) -> float:
    """Эквивалентный диаметр по площади меди, м (без оболочки и пустот)."""
    if area_mm2 <= 0:
        raise ValueError("Площадь меди провода должна быть положительной.")
    return math.sqrt(4.0 * area_mm2 / math.pi) * 1e-3


def split_into_layers(turns: int, turns_per_layer: int) -> List[int]:
    """Разбивает целое число витков на слои с заданной вместимостью."""
    if turns < 0:
        raise ValueError("Количество витков не может быть отрицательным.")
    if turns_per_layer <= 0:
        raise ValueError("Число витков в слое должно быть положительным.")
    full, rest = divmod(turns, turns_per_layer)
    return [turns_per_layer] * full + ([rest] if rest else [])


def magnetizing_inductance_h(n1: int, gap_mm: float) -> float:
    """Индуктивность намагничивания по упрощённой магнитной цепи, Гн."""
    if n1 <= 0:
        raise ValueError("Число витков первичной обмотки должно быть > 0.")
    if gap_mm < 0:
        raise ValueError("Воздушный зазор не может быть отрицательным.")
    magnetic_length = LE / MU_R + gap_mm * 1e-3
    if magnetic_length <= 0:
        raise ValueError("Длина магнитной цепи должна быть положительной.")
    return MU0 * n1**2 * AE / magnetic_length


def skin_depth_m(frequency_hz: float) -> float:
    """Глубина проникновения тока в медь на заданной частоте, м."""
    if frequency_hz <= 0:
        raise ValueError("Частота должна быть положительной.")
    return math.sqrt(RHO_CU / (math.pi * frequency_hz * MU0))


def max_frequency_for_simple_skin_model_hz() -> float:
    """Частота, при которой радиус жилы равен глубине скин-слоя (r/δ = 1)."""
    radius_m = STRAND_DIAMETER_M / 2.0
    return RHO_CU / (math.pi * MU0 * radius_m**2)


def skin_effect_factor(frequency_hz: float) -> Tuple[float, float, float]:
    """Оценивает Rac/Rdc одной жилы: K ≈ 1 + (r/δ)^4/48 при r/δ <= 1.

    Возвращает (коэффициент, глубина скин-слоя, r/δ). Эффект близости
    соседних жил и витков не учитывается.
    """
    delta_m = skin_depth_m(frequency_hz)
    x = (STRAND_DIAMETER_M / 2.0) / delta_m
    if x > 1.0 + 1e-12:
        limit_khz = max_frequency_for_simple_skin_model_hz() / 1e3
        raise ValueError(
            "Упрощённая формула скин-эффекта применяется при r/δ ≤ 1. "
            f"Для жилы 0,1 мм предел модели — около {limit_khz:.0f} кГц."
        )
    return 1.0 + x**4 / 48.0, delta_m, x


def winding_length_m(
    turns: int,
    wire: Dict[str, Any],
    radial_start_m: float,
) -> Tuple[float, List[int]]:
    """Оценивает длину провода по слоям с учётом роста длины витка."""
    diameter_m = equivalent_wire_diameter_m(float(wire["area_mm2"]))
    layer_turns = split_into_layers(turns, int(wire["turns_per_layer"]))
    total_length_m = 0.0
    for layer_index, turns_in_layer in enumerate(layer_turns):
        center_radius_m = radial_start_m + (layer_index + 0.5) * diameter_m
        mean_turn_m = MEAN_TURN_LENGTH_M + 2.0 * math.pi * center_radius_m
        total_length_m += turns_in_layer * mean_turn_m
    return total_length_m, layer_turns


def _layers_ok(
    primary_name: str,
    secondary_name: str,
    primary_layers: int,
    secondary_layers: int,
) -> bool:
    """Проверяет предел слоёв суммарно по каждому типу провода."""
    counts = Counter(
        [primary_name] * primary_layers + [secondary_name] * secondary_layers
    )
    return all(
        count <= int(WIRE_TYPES[name]["max_layers"])
        for name, count in counts.items()
    )


def evaluate_transformer(
    n1: int,
    turn_ratio: int,
    gap_mm: float,
    primary_name: str,
    secondary_name: str,
    i1_peak_a: float,
    voltage_peak_v: float,
    frequency_hz: float,
) -> Dict[str, Any]:
    """Рассчитывает одну конфигурацию одного трансформатора.

    Допущения: N2 = turn_ratio * N1; весь пиковый ток считается
    намагничивающим; напряжение синусоидальное; учитывается скин-эффект
    отдельной жилы, но не эффект близости и не потери в сердечнике.
    """
    if min(i1_peak_a, voltage_peak_v, frequency_hz) <= 0:
        raise ValueError("Ток, напряжение и частота должны быть > 0.")
    if n1 <= 0 or turn_ratio <= 0 or gap_mm < 0:
        raise ValueError("N1 и отношение N2/N1 > 0, зазор >= 0.")
    if primary_name not in WIRE_TYPES or secondary_name not in WIRE_TYPES:
        raise KeyError("Неизвестный тип провода. Проверьте config.py.")
    primary = WIRE_TYPES[primary_name]
    secondary = WIRE_TYPES[secondary_name]
    n2 = turn_ratio * n1
    d1 = equivalent_wire_diameter_m(float(primary["area_mm2"]))
    d2 = equivalent_wire_diameter_m(float(secondary["area_mm2"]))
    p_layers = len(split_into_layers(n1, int(primary["turns_per_layer"])))
    s_layers = len(split_into_layers(n2, int(secondary["turns_per_layer"])))
    radial_start_m = p_layers * d1
    lm_h = magnetizing_inductance_h(n1, gap_mm)
    b_i = lm_h * i1_peak_a / (n1 * AE)
    b_u = voltage_peak_v / (2.0 * math.pi * frequency_hz * n1 * AE)
    l1, _ = winding_length_m(n1, primary, 0.0)
    l2, _ = winding_length_m(n2, secondary, radial_start_m)
    r1_dc = RHO_CU * l1 / (float(primary["area_mm2"]) * 1e-6)
    r2_dc = RHO_CU * l2 / (float(secondary["area_mm2"]) * 1e-6)
    k_skin, delta_m, x = skin_effect_factor(frequency_hz)
    i1_rms = i1_peak_a / math.sqrt(2.0)
    i2_rms = i1_peak_a / turn_ratio / math.sqrt(2.0)
    return dict(
        gap_mm=float(gap_mm), n1=int(n1), n2=int(n2),
        turn_ratio=int(turn_ratio), primary_name=primary_name,
        secondary_name=secondary_name,
        wire_label=f"{primary_name} / {secondary_name}",
        lm_h=lm_h, al_nh=lm_h / n1**2 * 1e9,
        b_current_t=b_i, b_voltage_t=b_u, b_max_t=max(b_i, b_u),
        p_layers=p_layers, s_layers=s_layers,
        p_length_m=l1, s_length_m=l2,
        r1_dc_ohm=r1_dc, r2_dc_ohm=r2_dc,
        r1_ac_ohm=r1_dc * k_skin, r2_ac_ohm=r2_dc * k_skin,
        i1_rms_a=i1_rms, i2_rms_a=i2_rms,
        j1_a_mm2=i1_rms / float(primary["area_mm2"]),
        j2_a_mm2=i2_rms / float(secondary["area_mm2"]),
        p_cu_w=i1_rms**2 * r1_dc * k_skin + i2_rms**2 * r2_dc * k_skin,
        skin_depth_m=delta_m, skin_x=x, skin_factor=k_skin,
        radial_build_mm=(radial_start_m + s_layers * d2) * 1e3,
    )


def _variant_to_row(variant: Dict[str, Any]) -> Dict[str, Any]:
    """Внутренние поля плюс столбцы интерфейса с переводом единиц."""
    row = dict(variant)
    row.update(
        {name: variant[key] * scale for name, key, scale in _COLUMN_MAP}
    )
    return row


def find_valid_variants(
    i1_peak_a: float,
    voltage_peak_v: float,
    frequency_hz: float,
) -> pd.DataFrame:
    """Перебирает допустимые варианты: предел слоёв и Bmax <= B_SAT."""
    if min(i1_peak_a, voltage_peak_v, frequency_hz) <= 0:
        raise ValueError("Ток, напряжение и частота должны быть > 0.")
    n1_min = max(
        1,
        math.ceil(
            voltage_peak_v / (2.0 * math.pi * frequency_hz * AE * B_SAT)
        ),
    )
    rows: List[Dict[str, Any]] = []
    combinations = product(
        GAPS_MM,
        WIRE_TYPES.items(),
        WIRE_TYPES.items(),
        range(TURN_RATIO_MIN, TURN_RATIO_MAX + 1),
    )
    for gap_mm, (p_name, p), (s_name, s), q in combinations:
        n1_max = min(
            int(p["turns_per_layer"]) * int(p["max_layers"]),
            int(s["turns_per_layer"]) * int(s["max_layers"]) // q,
        )
        for n1 in range(n1_min, n1_max + 1):
            variant = evaluate_transformer(
                n1, q, float(gap_mm), p_name, s_name,
                i1_peak_a, voltage_peak_v, frequency_hz,
            )
            layers_ok = _layers_ok(
                p_name, s_name, variant["p_layers"], variant["s_layers"]
            )
            if layers_ok and variant["b_max_t"] <= B_SAT:
                rows.append(_variant_to_row(variant))
    if not rows:
        return pd.DataFrame(columns=DISPLAY_COLUMNS)
    result = pd.DataFrame(rows)
    result.insert(0, "ID", range(1, len(result) + 1))
    return result


def format_table_for_display(frame: pd.DataFrame) -> pd.DataFrame:
    """Оставляет в таблице интерфейса только столбцы TABLE_COLUMNS."""
    missing = [c for c in TABLE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("Нет ожидаемых столбцов: " + ", ".join(missing))
    return frame.loc[:, TABLE_COLUMNS].copy()


def pareto_mask(
    frame: pd.DataFrame,
    objectives: List[Tuple[str, str]],
) -> pd.Series:
    """Возвращает булеву маску недоминируемых (Парето-оптимальных) строк.

    objectives: список пар (имя_столбца, направление), где направление —
    'min' (минимизировать) или 'max' (максимизировать).
    """
    if frame.empty:
        return pd.Series(False, index=frame.index, dtype=bool)
    if not objectives:
        raise ValueError("Нужно выбрать хотя бы один критерий Парето.")

    for column, direction in objectives:
        if column not in frame.columns:
            raise KeyError(f"Нет столбца для критерия Парето: {column}")
        if direction not in ("min", "max"):
            raise ValueError(
                f"Направление для '{column}' должно быть 'min' или 'max'."
            )

    columns = [col for col, _ in objectives]
    values = frame[columns].to_numpy(dtype=float)
    if np.isnan(values).any():
        raise ValueError("В критериях Парето содержатся NaN.")

    # Переводим все критерии в задачу минимизации.
    signs = np.array(
        [1.0 if direction == "min" else -1.0 for _, direction in objectives]
    )
    v = values * signs

    n = len(v)
    no_worse = np.ones((n, n), dtype=bool)
    strictly_better = np.zeros((n, n), dtype=bool)

    for dim in range(v.shape[1]):
        vi = v[:, dim][:, None]
        vj = v[:, dim][None, :]
        no_worse &= vi <= vj
        strictly_better |= vi < vj

    # dominates[i, j] == True, если i доминирует над j.
    dominates = no_worse & strictly_better
    # Строка j доминируема, если существует i, который доминирует над j.
    dominated = dominates.any(axis=0)
    return pd.Series(~dominated, index=frame.index, dtype=bool)