"""Интерфейс Streamlit для подбора одного трансформатора RM14 / N41."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from calculations import (
    DISPLAY_COLUMNS,
    TABLE_COLUMNS,
    find_valid_variants,
    format_table_for_display,
    max_frequency_for_simple_skin_model_hz,
)
from config import (
    AE, B_SAT, LE, MU_R, RHO_CU, STRAND_DIAMETER_M, WIRE_TYPES,
)

_CSS = """
<style>
  :root { --pink:#e85b9e; --pink2:#a83d75; --bg:#160d14;
          --panel:#261522; --line:#63304f; }
  .stApp { background:var(--bg); color:#f8edf3; }
  [data-testid="stHeader"] { background:rgba(22,13,20,.96); }
  [data-testid="stSidebar"] { display:none !important; }
  .block-container { max-width:1500px; padding-top:1.2rem; }
  h1,h2,h3 { color:#ffe4f1 !important; }
  div[data-testid="stMetric"], div[data-testid="stExpander"] {
    background:var(--panel); border:1px solid var(--line);
    padding:12px; border-radius:12px; }
  div[data-testid="stDataFrame"] { border:1px solid var(--line);
    border-radius:9px; }
  div[data-baseweb="input"] input, div[data-baseweb="select"]>div {
    background:#261522; color:#fff; }
</style>
"""


def _column_configuration() -> dict:
    """Форматы чисел для столбцов TABLE_COLUMNS (порядок совпадает)."""
    formats = ("%d", None, "%d", "%d", "%d", "%.1f", "%.2f")
    config = {}
    for name, fmt in zip(TABLE_COLUMNS, formats):
        if fmt is None:
            config[name] = st.column_config.TextColumn(name)
        else:
            config[name] = st.column_config.NumberColumn(name, format=fmt)
    return config


def _detail_table(selected: pd.Series) -> pd.DataFrame:
    """Подробности варианта: все рассчитанные столбцы вертикально."""
    return (
        selected[DISPLAY_COLUMNS[1:]]
        .to_frame("Значение")
        .rename_axis("Параметр")
        .reset_index()
    )


def render_app() -> None:
    """Создаёт интерфейс, запускает расчёт и показывает варианты."""
    st.set_page_config(
        page_title="Подбор ВЧ-трансформатора RM14 / N41",
        page_icon="🩷",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(_CSS, unsafe_allow_html=True)
    st.title("Подбор высокочастотного трансформатора RM14 / N41")

    input_columns = st.columns(3)
    with input_columns[0]:
        i1_peak_a = st.number_input(
            "Пиковый ток первичной обмотки I₁m, А",
            min_value=0.01, max_value=10000.0,
            value=15.0, step=0.5, format="%.2f",
            help=(
                "В расчёте магнитной индукции весь заданный пиковый ток "
                "консервативно принимается за намагничивающий."
            ),
        )
    with input_columns[1]:
        maximum_frequency_khz = (
            max_frequency_for_simple_skin_model_hz() / 1e3
        )
        frequency_khz = st.number_input(
            "Частота f, кГц",
            min_value=0.01, max_value=float(maximum_frequency_khz),
            value=400.0, step=10.0, format="%.2f",
            help=(
                "Для упрощённой формулы скин-эффекта используется "
                "область r/δ ≤ 1. "
                f"Для жилы 0,1 мм верхняя граница около "
                f"{maximum_frequency_khz:.0f} кГц."
            ),
        )
    with input_columns[2]:
        voltage_peak_v = st.number_input(
            "Амплитуда синусоидального напряжения U₁m, В",
            min_value=0.01, max_value=100000.0,
            value=300.0, step=10.0, format="%.2f",
        )

    try:
        variants = find_valid_variants(
            i1_peak_a, voltage_peak_v, frequency_khz * 1e3
        )
    except (ValueError, KeyError, ArithmeticError) as error:
        st.error(f"Не удалось выполнить расчёт: {error}")
        st.stop()

    # Единственная карточка-сводка заглавной страницы.
    summary_columns = st.columns([7, 3])
    summary_columns[0].metric("Подходящих вариантов", len(variants))

    if variants.empty:
        st.warning(
            "Подходящих вариантов при введённых токе, напряжении и "
            "частоте не найдено. Измените один из трёх входных параметров."
        )
    else:
        # Без явных key Streamlit сам сбрасывает выбор при смене options,
        # поэтому ручная чистка устаревшего состояния не нужна.
        sort_columns = st.multiselect(
            "Параметры сортировки (порядок выбора задаёт приоритет)",
            options=[c for c in DISPLAY_COLUMNS if c != "ID"],
            default=["Потери в меди (Вт)"],
            help=(
                "Выберите один или несколько столбцов. Первый выбранный "
                "столбец имеет высший приоритет."
            ),
        )
        descending_columns = st.multiselect(
            "Сортировать по убыванию",
            options=sort_columns,
        )
        sorted_variants = variants.copy()
        if sort_columns:
            ascending = [
                column not in descending_columns for column in sort_columns
            ]
            sorted_variants = sorted_variants.sort_values(
                by=sort_columns, ascending=ascending, kind="stable"
            )
        sorted_variants = sorted_variants.reset_index(drop=True)

        # Галочки слева от ID служат выбором вариантов для сравнения.
        table_event = st.dataframe(
            format_table_for_display(sorted_variants),
            column_config=_column_configuration(),
            use_container_width=True,
            hide_index=True,
            height=540,
            on_select="rerun",
            selection_mode="multi-row",
        )

        st.subheader("Сравнение и подробности")
        selected_rows = list(table_event.selection.rows)
        if selected_rows:
            comparison = sorted_variants.iloc[selected_rows]
            st.dataframe(
                format_table_for_display(comparison.sort_values("ID")),
                column_config=_column_configuration(),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption(
                "Отметьте галочками строки в таблице выше, "
                "чтобы сравнить варианты."
            )

        id_options = variants["ID"].astype(int).tolist()
        chosen_id = st.selectbox(
            "Показать подробный расчёт варианта",
            options=["Не выбран"] + [str(value) for value in id_options],
        )
        if chosen_id != "Не выбран":
            selected = variants.loc[
                variants["ID"] == int(chosen_id)
            ].iloc[0]
            with st.expander(
                f"Подробности варианта ID {chosen_id}", expanded=True
            ):
                summary = st.columns(4)
                summary[0].metric("N1, витков", int(selected["n1"]))
                summary[1].metric("N2, витков", int(selected["n2"]))
                summary[2].metric("Зазор, мм", f"{selected['gap_mm']:.1f}")
                summary[3].metric("B max, Тл", f"{selected['b_max_t']:.3f}")
                st.dataframe(
                    _detail_table(selected),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Значение": st.column_config.NumberColumn(
                            "Значение", format="%.5g"
                        )
                    },
                )

    with st.expander("Формулы, обозначения и допущения"):
        st.markdown(
            r"""
#### Магнитная цепь
$$L_m=\frac{\mu_0 N_1^2 A_e}{l_e/\mu_r+g},\quad
B_I=\frac{L_m I_{1m}}{N_1 A_e},\quad
B_U=\frac{U_{1m}}{2\pi f N_1 A_e}$$
$$B_{\max}=\max(B_I,B_U)\leq B_{\mathrm{sat}}$$
(проверка $B_U$ предполагает синусоидальное напряжение).

#### Намотка и отношение витков
$N_2=qN_1,\ q\in\{1,\ldots,10\}$ — целое отношение витков, не коэффициент
магнитной связи. Зазоры 0, 1 и 2 мм перебираются автоматически. Предел
слоёв применяется к сумме слоёв каждого типа провода в обеих обмотках.

#### Сопротивление и потери в меди
$$R_{DC}=\rho_{Cu}\frac{l}{S_{Cu}},\quad
\delta=\sqrt{\frac{\rho_{Cu}}{\pi f\mu_0}},\quad x=\frac{r}{\delta}$$
$$K_{\mathrm{skin}}\approx1+\frac{x^4}{48}\ (0\leq x\leq1),\quad
R_{AC}=R_{DC}K_{\mathrm{skin}}$$
$$P_{Cu}=I_{1,RMS}^2R_{1,AC}+I_{2,RMS}^2R_{2,AC}$$
Скин-эффект оценивается для отдельной жилы; эффект близости, потери в
сердечнике и тепловой режим не рассчитываются. Весь пиковый первичный ток
консервативно считается намагничивающим.
"""
        )
        st.warning(
            "Коэффициент магнитной связи k, взаимная индуктивность M и "
            "индуктивность рассеяния Lσ намеренно исключены: проверенной "
            "модели для них в этой версии нет."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    ("Aₑ, мм²", AE * 1e6),
                    ("lₑ, мм", LE * 1e3),
                    ("μᵣ", MU_R),
                    ("Bsat, Тл", B_SAT),
                    ("ρ меди, Ом·м (20 °C)", RHO_CU),
                    ("Диаметр жилы, мм", STRAND_DIAMETER_M * 1e3),
                ],
                columns=["Параметр", "Значение"],
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.dataframe(
            pd.DataFrame(
                [
                    (name, d["area_mm2"], d["turns_per_layer"],
                     d["max_layers"])
                    for name, d in WIRE_TYPES.items()
                ],
                columns=[
                    "Провод", "Сечение меди, мм²", "Витков в слое",
                    "Макс. слоёв всего для провода",
                ],
            ),
            use_container_width=True,
            hide_index=True,
<<<<<<< HEAD
        )
=======
        )
>>>>>>> 5830c1824aa86d847da4ed054bf58fb7cc3edb74
