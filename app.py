import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import phik

from car_preprocessing import prepare_features


# ---------- Настройки страницы ----------

st.set_page_config(
    page_title="Оценка автомобиля",
    page_icon="🚗",
    layout="centered"
)

st.markdown(
    """
    <style>
        .block-container {
            max-width: 1200px;
        }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("Оценка автомобиля")
st.caption("Прогноз стоимости по характеристикам автомобиля.")

ROOT = Path(__file__).resolve().parent

REQUIRED_COLUMNS = [
    "name", "year", "km_driven", "fuel",
    "seller_type", "transmission", "owner",
    "mileage", "engine", "max_power", "torque", "seats"
]

LABELS = {
    "name": "Автомобиль",
    "selling_price": "Цена",
    "year": "Год выпуска",
    "km_driven": "Пробег, км",
    "mileage": "Пробег на единицу топлива, км/л или км/кг",
    "engine": "Объём двигателя, см³",
    "max_power": "Мощность, bhp",
    "torque": "Крутящий момент, Н·м",
    "seats": "Количество мест",
    "max_torque_rpm": "Обороты максимального момента, об/мин",
    "fuel": "Топливо",
    "transmission": "Коробка передач",
    "seller_type": "Продавец",
    "owner": "Количество владельцев",
    "sample": "Выборка"
}

SAMPLE_COLORS = {
    "train": "#A78BFA",
    "test": "#4ADE80"
}


# ---------- Загрузка файлов ----------

@st.cache_resource
def load_artifact():
    with (ROOT / "model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_catalog():
    return pd.read_csv(
        ROOT / "car_catalog.csv",
        keep_default_na=False
    )


@st.cache_data
def load_eda():
    return pd.read_csv(ROOT / "eda.csv")

@st.cache_data
def calculate_phik(data, interval_columns):
    return data.phik_matrix(
        interval_cols=interval_columns,
        bins=10,
        quantile=True,
        njobs=1,
        verbose=False
    )


try:
    artifact = load_artifact()
except (OSError, ImportError, EOFError, pickle.UnpicklingError) as error:
    st.error(f"Не удалось загрузить модель: {error}")
    st.stop()


# Одинаковая обработка для CSV и ручного ввода.
def predict_price(raw_data):
    prepared_data = prepare_features(
        raw_data,
        medians=artifact["medians"],
        year_reference=artifact["year_reference"]
    )

    return artifact["model"].predict(
        prepared_data[artifact["feature_columns"]]
    )


# ---------- Вкладки ----------

prediction_tab, eda_tab, weights_tab, metrics_tab = st.tabs([
    "Оценка стоимости",
    "Анализ данных",
    "Коэффициенты модели",
    "Качество модели"
])


# ---------- Коэффициенты модели ----------

with weights_tab:
    st.subheader("Коэффициенты модели")

    pipeline = artifact["model"].regressor_
    preprocessing = pipeline.named_steps["columntransformer"]
    regression = pipeline.named_steps["elasticnet"]

    weights = pd.DataFrame({
        "Признак": preprocessing.get_feature_names_out(),
        "Коэффициент": regression.coef_
    })

    weights["Признак"] = (
        weights["Признак"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )

    top_n = st.slider(
        "Количество признаков на графике",
        min_value=10,
        max_value=50,
        value=20,
        step=5
    )

    # Отбираем коэффициенты по модулю, сохраняя их знак.
    top_indices = weights["Коэффициент"].abs().nlargest(top_n).index

    top_weights = (
        weights.loc[top_indices]
        .sort_values("Коэффициент")
        .copy()
    )

    top_weights["Знак"] = top_weights["Коэффициент"].apply(
        lambda value: "Положительный" if value >= 0 else "Отрицательный"
    )

    fig = px.bar(
        top_weights,
        x="Коэффициент",
        y="Признак",
        color="Знак",
        orientation="h",
        color_discrete_map={
            "Положительный": "#4ADE80",
            "Отрицательный": "#A78BFA"
        }
    )

    fig.update_layout(
        height=max(450, top_n * 28),
        yaxis_title=None,
        legend_title_text="",
        margin=dict(l=0, r=20, t=20, b=20)
    )
    fig.add_vline(x=0, line_color="gray", line_width=1)

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "График показывает веса признаков в модели. "
        "Показаны самые большие по абсолютной величине веса. "
        "Цвет обозначает знак коэффициента."
    )

# ---------- Качество модели ----------

with metrics_tab:
    st.subheader("Качество модели")

    st.caption(
        "Здесь показано качество модели на обучающей и тестовой выборках. "
        "Загрузка нового CSV не влияет на эти результаты."
    )

    saved_metrics = artifact.get("metrics")

    if not isinstance(saved_metrics, dict) or "test" not in saved_metrics:
        st.info("В model.pickle не найдены сохранённые метрики.")

    else:
        test_metrics = saved_metrics["test"]

        st.write("**Результаты на тестовой выборке**")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Доля прогнозов с ошибкой не более 10%",
                f"{test_metrics['Попадание ±10%']:.1%}".replace(".", ",")
            )
            st.caption(
                "Для такой доли автомобилей прогноз отличается "
                "от реальной цены не более чем на 10%. "
                "Чем выше показатель, тем лучше."
            )

        with col2:
            st.metric(
                "Средний штраф за ошибку в цене",
                f"{test_metrics['Бизнес-штраф']:,.0f}".replace(",", " ")
            )
            st.caption(
                "Недооценка цены учитывается в пять раз сильнее переоценки. "
                "Чем ниже показатель, тем лучше результат."
            )

        with st.expander("Как рассчитывается штраф за ошибку в цене?"):
            st.write(
                "Если модель занижает цену, штраф равен разнице "
                "между реальной и предсказанной ценой. "
                "Если завышает — берём только 20% этой разницы. "
                "Затем рассчитываем средний штраф по всем автомобилям."
            )
            st.write(
                "Например, при занижении цены на 10 000 штраф составит "
                "10 000, а при завышении на ту же сумму — 2 000. "
                "Так мы учитываем, что для нашей задачи занижать цену "
                "хуже, чем завышать. Этот показатель помогает сравнивать "
                "модели, но не отражает реальные денежные потери."
            )

        st.subheader("Качество на обучающей и тестовой выборках")

        metrics_table = pd.DataFrame.from_dict(
            saved_metrics,
            orient="index"
        ).rename(index={
            "train": "Обучающая выборка",
            "test": "Тестовая выборка"
        })

        metrics_table.index.name = "Выборка"

        st.dataframe(
            metrics_table.style.format({
                "R^2": "{:.4f}",
                "MSE": "{:,.0f}",
                "Попадание ±10%": "{:.1%}",
                "Бизнес-штраф": "{:,.0f}"
            }),
            width="stretch"
        )

        st.caption(
            "Модель обучалась на train, поэтому качество на этих данных "
            "обычно выше. Для оценки работы на новых автомобилях "
            "ориентируемся прежде всего на проверочные данные."
        )

        with st.expander("Что означают R² и MSE?"):
            st.write(
                "**R²** показывает, насколько модель точнее прогноза, "
                "при котором всем автомобилям назначают среднюю цену. "
                "1 — ошибок нет, 0 — результат такой же, как у среднего прогноза, "
                "ниже 0 — хуже."
            )
            st.write(
                "**MSE** показывает, насколько сильно модель ошибается "
                "в ценах. Для каждого автомобиля разницу между прогнозом "
                "и реальной ценой возводят в квадрат, затем находят "
                "среднее. Поэтому крупные ошибки особенно сильно "
                "увеличивают показатель. Чем он ниже, тем лучше. "
            )


# ---------- Анализ данных ----------

with eda_tab:
    st.subheader("Анализ данных")

    st.caption(
        "Посмотрите, как распределены цены и характеристики автомобилей, "
        "чем отличаются обучающая и тестовая выборки "
        "и какие признаки связаны между собой."
    )

    try:
        eda_all = load_eda()
    except (OSError, ValueError) as error:
        eda_all = None
        st.info(
            "Сохраните обучающую и тестовую выборки "
            "в eda.csv рядом с app.py."
        )
        st.caption(str(error))

    if eda_all is not None:
        required_eda_columns = {"sample", "selling_price"}

        if not required_eda_columns.issubset(eda_all.columns):
            st.error(
                "В eda.csv нужны столбцы sample и selling_price. "
                "В sample должны быть значения train и test."
            )

        elif not {"train", "test"}.issubset(
            set(eda_all["sample"].dropna())
        ):
            st.error(
                "В eda.csv должны присутствовать обе выборки: train и test."
            )

        elif not pd.api.types.is_numeric_dtype(eda_all["selling_price"]):
            st.error("Столбец selling_price должен содержать числа.")

        else:
            # Для сравнения распределений используем обе выборки.
            eda_all = eda_all[
                eda_all["sample"].isin(["train", "test"])
            ].copy()

            # Остальные графики строим только по train.
            eda = eda_all[
                eda_all["sample"] == "train"
            ].copy()

            numeric_candidates = [
                "selling_price", "year", "km_driven", "mileage",
                "engine", "max_power", "torque",
                "seats", "max_torque_rpm"
            ]

            numeric_columns = [
                col for col in numeric_candidates
                if col in eda_all.columns
                and pd.api.types.is_numeric_dtype(eda_all[col])
            ]

            group_columns = [
                col for col in [
                    "fuel", "transmission", "seller_type", "owner", "seats"
                ]
                if col in eda.columns
            ]

            train_count = (eda_all["sample"] == "train").sum()
            test_count = (eda_all["sample"] == "test").sum()

            st.caption(
                f"Автомобилей: train — {train_count:,}, "
                f"test — {test_count:,}."
            )

            chart_type = st.radio(
                "Тип графика",
                [
                    "Распределение",
                    "Категории",
                    "Boxplot",
                    "Связь с ценой",
                    "Корреляции"
                ],
                horizontal=True,
                key="eda_chart_type"
            )

            fig = None
            explanation = ""

            # ---------- Распределения train и test ----------

            if chart_type == "Распределение":
                feature = st.selectbox(
                    "Признак",
                    options=numeric_columns,
                    format_func=LABELS.get,
                    key="eda_hist_feature"
                )

                bins = st.slider(
                    "Количество интервалов",
                    min_value=10,
                    max_value=80,
                    value=30,
                    step=5
                )

                log_price = False

                if feature == "selling_price":
                    log_price = st.checkbox(
                        "Показать распределение логарифма цены",
                        value=True,
                        key="hist_log_price"
                    )

                plot_data = eda_all.dropna(
                    subset=[feature]
                ).copy()

                x_column = feature
                chart_labels = LABELS.copy()

                if log_price:
                    excluded = (plot_data["selling_price"] <= 0).sum()

                    plot_data = plot_data[
                        plot_data["selling_price"] > 0
                    ].copy()

                    if excluded:
                        st.caption(
                            f"Не показаны строки с ценой ≤ 0: {excluded}."
                        )

                    plot_data["log_price"] = np.log10(
                        plot_data["selling_price"]
                    )

                    x_column = "log_price"
                    chart_labels["log_price"] = "Логарифм цены (log₁₀)"

                fig = px.histogram(
                    plot_data,
                    x=x_column,
                    color="sample",
                    nbins=bins,
                    histnorm="percent",
                    barmode="overlay",
                    opacity=0.55,
                    labels=chart_labels,
                    category_orders={
                        "sample": ["train", "test"]
                    },
                    color_discrete_map=SAMPLE_COLORS
                )

                # Одинаковые границы интервалов у обеих выборок.
                fig.update_traces(bingroup="comparison")

                fig.update_layout(
                    yaxis_title="Доля автомобилей в выборке, %",
                    legend_title_text="Выборка"
                )

                if log_price:
                    explanation += (
                        " По горизонтали показан log₁₀ цены: "
                        "5 соответствует 100 000, а 6 — 1 000 000."
                    )

            # ---------- Распределения категорий ----------

            elif chart_type == "Категории":
                categorical_columns = [
                    col for col in [
                        "fuel", "transmission", "seller_type",
                        "owner", "seats", "name"
                    ]
                    if col in eda_all.columns
                ]

                feature = st.selectbox(
                    "Категориальный признак",
                    options=categorical_columns,
                    format_func=LABELS.get,
                    key="eda_category_feature"
                )

                plot_data = eda_all[["sample", feature]].copy()

                # Пропуски показываем отдельной категорией.
                plot_data["Категория"] = (
                    plot_data[feature]
                    .astype("string")
                    .fillna("Не указано")
                )

                # При большом числе категорий показываем 10 наиболее
                # частых в train, остальные объединяем.
                train_counts = (
                    plot_data.loc[
                        plot_data["sample"] == "train",
                        "Категория"
                    ]
                    .value_counts()
                )

                if plot_data["Категория"].nunique() > 15:
                    top_categories = train_counts.head(10).index.tolist()

                    plot_data["Категория"] = plot_data["Категория"].where(
                        plot_data["Категория"].isin(top_categories),
                        "Остальные категории"
                    )

                    category_order = (
                        top_categories + ["Остальные категории"]
                    )
                else:
                    category_order = train_counts.index.tolist()

                    # Добавляем категории, встретившиеся только в test.
                    category_order += sorted(
                        set(plot_data["Категория"]) - set(category_order)
                    )

                # Доли считаем отдельно внутри train и test.
                counts = pd.crosstab(
                    plot_data["Категория"],
                    plot_data["sample"]
                ).reindex(
                    index=category_order,
                    columns=["train", "test"],
                    fill_value=0
                )

                shares = (
                    counts
                    .div(counts.sum(axis=0), axis="columns")
                    .mul(100)
                    .reset_index()
                    .melt(
                        id_vars="Категория",
                        var_name="Выборка",
                        value_name="Доля, %"
                    )
                )

                fig = px.bar(
                    shares,
                    x="Доля, %",
                    y="Категория",
                    color="Выборка",
                    orientation="h",
                    barmode="group",
                    category_orders={
                        "Категория": category_order,
                        "Выборка": ["train", "test"]
                    },
                    color_discrete_map=SAMPLE_COLORS
                )

                fig.update_layout(
                    yaxis_title=LABELS.get(feature, feature)
                )


            # ---------- Boxplot на train ----------

            elif chart_type == "Boxplot":
                feature = st.selectbox(
                    "Признак",
                    options=numeric_columns,
                    format_func=LABELS.get,
                    key="eda_box_feature"
                )

                group = st.selectbox(
                    "Сравнить по категориям",
                    options=["Без группировки"] + group_columns,
                    format_func=lambda value: LABELS.get(value, value)
                )

                log_price = False

                if feature == "selling_price":
                    log_price = st.checkbox(
                        "Логарифмическая шкала цены",
                        value=True,
                        key="box_log_price"
                    )

                plot_data = eda.dropna(subset=[feature]).copy()

                if log_price:
                    excluded = (plot_data["selling_price"] <= 0).sum()

                    plot_data = plot_data[
                        plot_data["selling_price"] > 0
                    ].copy()

                    if excluded:
                        st.caption(
                            f"Не показаны строки с ценой ≤ 0: {excluded}."
                        )

                if group != "Без группировки":
                    plot_data[group] = (
                        plot_data[group]
                        .astype("string")
                        .fillna("Не указано")
                    )

                # Если группируем числовой признак по самому себе,
                # отдельный столбец сохраняет числовую ось Y.
                group_column = None

                if group != "Без группировки":
                    if group == feature:
                        plot_data = eda.dropna(subset=[feature]).copy()
                        group_column = "_group"
                        plot_data[group_column] = (
                            plot_data[group].astype("string")
                        )
                    else:
                        group_column = group

                box_labels = {
                    **LABELS,
                    "_group": LABELS.get(group, group)
                }

                fig = px.box(
                    plot_data,
                    x=group_column,
                    y=feature,
                    color=group_column,
                    log_y=log_price,
                    points="outliers",
                    labels=box_labels,
                    color_discrete_sequence=[
                        "#A78BFA",  # Фиолетовый.
                        "#4ADE80",  # Зелёный.
                        "#60A5FA",  # Синий.
                        "#FB923C",  # Оранжевый.
                        "#F472B6",  # Розовый.
                        "#2DD4BF",  # Бирюзовый.
                        "#FBBF24",  # Жёлтый.
                        "#F87171",  # Красный.
                        "#94A3B8"  # Серо-голубой.
                    ]
                )

                if log_price:
                    explanation += (
                        " Шкала цены логарифмическая: одинаковые расстояния "
                        "соответствуют одинаковому изменению цены."
                    )

            # ---------- Scatterplot на train ----------

            elif chart_type == "Связь с ценой":
                scatter_columns = [
                    col for col in numeric_columns
                    if col != "selling_price"
                ]

                if not scatter_columns:
                    st.warning(
                        "Для графика нужен хотя бы один "
                        "числовой признак кроме цены."
                    )

                else:
                    feature = st.selectbox(
                        "Признак",
                        options=scatter_columns,
                        format_func=LABELS.get,
                        key="eda_scatter_feature"
                    )

                    log_price = st.checkbox(
                        "Логарифмическая шкала цены",
                        value=True,
                        key="scatter_log_price"
                    )

                    plot_data = eda.dropna(
                        subset=[feature, "selling_price"]
                    ).copy()

                    if log_price:
                        excluded = (plot_data["selling_price"] <= 0).sum()

                        plot_data = plot_data[
                            plot_data["selling_price"] > 0
                        ]

                        if excluded:
                            st.caption(
                                f"Не показаны строки с ценой ≤ 0: {excluded}."
                            )

                    fig = px.scatter(
                        plot_data,
                        x=feature,
                        y="selling_price",
                        log_y=log_price,
                        hover_name=(
                            "name" if "name" in plot_data.columns else None
                        ),
                        opacity=0.4,
                        labels=LABELS,
                        color_discrete_sequence=["#A78BFA"]
                    )

                    fig.update_traces(
                        marker=dict(size=5)
                    )

                    if log_price:
                        explanation += (
                            " Цена показана на логарифмической шкале, "
                            "но при наведении отображается исходное значение."
                        )

            # ---------- Heatmap на train ----------

            else:
                method_labels = {
                    "pearson": "Пирсон",
                    "spearman": "Спирмен",
                    "phik": "PhiK"
                }

                method = st.selectbox(
                    "Способ расчёта",
                    options=list(method_labels),
                    format_func=method_labels.get
                )

                if method == "phik":
                    # Добавляем категории к числовым признакам.
                    categorical_columns = [
                        col for col in [
                            "fuel", "transmission", "seller_type", "owner"
                        ]
                        if col in eda.columns
                    ]

                    phik_columns = list(dict.fromkeys(
                        numeric_columns + categorical_columns
                    ))

                    # Эти столбцы PhiK разделит на интервалы.
                    # seats оставляем категориальным признаком.
                    interval_columns = [
                        col for col in numeric_columns
                        if col != "seats"
                    ]

                    with st.spinner("Рассчитываем матрицу PhiK…"):
                        corr = calculate_phik(
                            eda[phik_columns],
                            interval_columns
                        )

                    fig = px.imshow(
                        corr,
                        text_auto=".2f",
                        aspect="auto",
                        color_continuous_scale=[
                            "#252629",
                            "#6D28D9",
                            "#A78BFA"
                        ],
                        zmin=0,
                        zmax=1,
                        labels={"color": "PhiK"}
                    )

                    explanation = (
                        "PhiK оценивает связь между числовыми и категориальными признаками. "
                        "Чем ближе значение к 1, тем сильнее связь. "
                        "Направление связи не учитывается."
                    )

                else:
                    corr = eda[numeric_columns].corr(method=method)

                    fig = px.imshow(
                        corr,
                        text_auto=".2f",
                        aspect="auto",
                        color_continuous_scale="RdBu_r",
                        zmin=-1,
                        zmax=1,
                        labels={"color": "Корреляция"}
                    )

                    explanation = (
                        "Пирсон оценивает линейную связь, Спирмен — общую тенденцию роста "
                        "или снижения. Плюс означает связь в одном направлении, "
                        "минус — в противоположных. Расчёт выполнен по обучающей выборке."
                    )

            if fig is not None:
                fig.update_layout(
                    height=650 if chart_type == "Корреляции" else 480,
                    margin=dict(l=20, r=20, t=30, b=20)
                )

                st.plotly_chart(fig, width="stretch")
                st.caption(explanation)


# ---------- Прогнозирование ----------

# Этот блок расположен последним: st.stop() при ошибке ввода
# не мешает отобразить остальные вкладки.
with prediction_tab:
    mode = st.radio(
        "Способ ввода",
        ["Загрузить CSV", "Один автомобиль"],
        horizontal=True,
        label_visibility="collapsed"
    )

    # ---------- Прогноз по CSV ----------

    if mode == "Загрузить CSV":
        uploaded_file = st.file_uploader(
            "Файл с характеристиками автомобилей",
            type="csv",
            help="CSV в кодировке UTF-8, разделитель — запятая."
        )

        if uploaded_file is None:
            st.session_state.pop("csv_source", None)
            st.session_state.pop("csv_result", None)

            with st.expander("Какие данные нужны?"):
                st.write(
                    "Одна строка — один автомобиль. "
                    "Укажите полное название и исходные характеристики. "
                    "Цена не требуется."
                )
                st.code(
                    ", ".join(REQUIRED_COLUMNS),
                    language=None
                )

        else:
            file_content = uploaded_file.getvalue()

            # При смене файла удаляем старые прогнозы.
            if st.session_state.get("csv_source") != file_content:
                st.session_state["csv_source"] = file_content
                st.session_state.pop("csv_result", None)

            try:
                raw_data = pd.read_csv(uploaded_file)

            except (
                pd.errors.EmptyDataError,
                pd.errors.ParserError,
                UnicodeDecodeError
            ):
                st.error(
                    "Не удалось прочитать файл. "
                    "Проверьте кодировку UTF-8 и разделитель."
                )
                st.stop()

            if raw_data.empty:
                st.warning("В файле нет строк с данными.")
                st.stop()

            missing_columns = sorted(
                set(REQUIRED_COLUMNS) - set(raw_data.columns)
            )

            if missing_columns:
                st.error(
                    "В файле отсутствуют столбцы: "
                    + ", ".join(missing_columns)
                )
                st.stop()

            st.caption(
                f"Загружено автомобилей: {len(raw_data):,}. "
                "Обязательные столбцы найдены."
            )

            calculate = st.button(
                "Рассчитать стоимость",
                type="primary"
            )

            with st.expander("Посмотреть загруженные данные"):
                st.caption("Первые 20 строк файла.")
                st.dataframe(
                    raw_data.head(20),
                    hide_index=True
                )

            if calculate:
                st.session_state.pop("csv_result", None)

                try:
                    with st.spinner("Рассчитываем стоимость…"):
                        result = raw_data.copy()
                        result["predicted_price"] = predict_price(raw_data)

                    st.session_state["csv_result"] = result

                except (ValueError, TypeError, KeyError) as error:
                    st.error(
                        f"Не удалось рассчитать стоимость: {error}"
                    )

            if "csv_result" in st.session_state:
                result = st.session_state["csv_result"]

                display_result = result[
                    ["name", "year", "km_driven", "predicted_price"]
                ].rename(columns={
                    "name": "Автомобиль",
                    "year": "Год выпуска",
                    "km_driven": "Пробег, км",
                    "predicted_price": "Прогноз цены"
                })

                st.success(
                    f"Расчёт завершён. Оценено автомобилей: {len(result):,}."
                )

                st.subheader("Результаты")
                st.caption(
                    "Цена в денежных единицах исходного датасета."
                )

                st.dataframe(
                    display_result.style.format({
                        "Год выпуска": "{:.0f}",
                        "Пробег, км": "{:,.0f}",
                        "Прогноз цены": "{:,.0f}"
                    }),
                    hide_index=True,
                    width="stretch"
                )

                st.download_button(
                    label="Скачать прогнозы CSV",
                    data=result.to_csv(index=False).encode("utf-8-sig"),
                    file_name="predictions.csv",
                    mime="text/csv",
                    on_click="ignore"
                )

    # ---------- Прогноз для одного автомобиля ----------

    else:
        st.subheader("Оценка одного автомобиля")

        st.caption(
            "Модель обучалась на автомобилях 1983–2020 годов. "
            "Проверьте характеристики перед расчётом."
        )

        try:
            catalog = load_catalog()
        except (OSError, ValueError) as error:
            st.error(
                f"Не удалось загрузить справочник: {error}"
            )
            st.stop()

        catalog_columns = {
            "brand", "model_display", "trim", "name"
        }

        if (
            catalog.empty
            or not catalog_columns.issubset(catalog.columns)
        ):
            st.error(
                "Справочник пуст или не содержит нужных столбцов."
            )
            st.stop()

        # Списки находятся вне формы и обновляются сразу.
        brand = st.selectbox(
            "Марка",
            options=sorted(catalog["brand"].unique())
        )

        brand_rows = catalog[catalog["brand"] == brand]

        selected_model = st.selectbox(
            "Модель",
            options=sorted(brand_rows["model_display"].unique()),
            key=f"model_{brand}"
        )

        model_rows = brand_rows[
            brand_rows["model_display"] == selected_model
        ]

        trim_labels = (
            model_rows.set_index("name")["trim"].to_dict()
        )

        # Показываем комплектацию, сохраняя исходное полное название.
        name = st.selectbox(
            "Комплектация",
            options=model_rows["name"].drop_duplicates().tolist(),
            format_func=lambda value: trim_labels[value] or "Не указана",
            key=f"trim_{brand}_{selected_model}"
        )

        st.caption(f"Выбран автомобиль: {name}")

        if st.session_state.get("single_car_name") != name:
            st.session_state["single_car_name"] = name
            st.session_state.pop("single_result", None)

        fuel_labels = {
            "Diesel": "Дизель",
            "Petrol": "Бензин",
            "CNG": "Метан",
            "LPG": "Пропан-бутан"
        }

        transmission_labels = {
            "Manual": "Механическая",
            "Automatic": "Автоматическая"
        }

        seller_labels = {
            "Individual": "Частный продавец",
            "Dealer": "Дилер",
            "Trustmark Dealer": "Дилер Trustmark"
        }

        owner_labels = {
            "First Owner": "Один",
            "Second Owner": "Два",
            "Third Owner": "Три",
            "Fourth & Above Owner": "Четыре и более",
            "Test Drive Car": "Демонстрационный автомобиль"
        }

        with st.form(f"single_car_form_{name}"):
            col1, col2 = st.columns(2)

            with col1:
                year = st.slider(
                    "Год выпуска",
                    min_value=1983,
                    max_value=2020,
                    value=2015
                )

                km_driven = st.number_input(
                    "Пробег, км",
                    min_value=0,
                    value=70000,
                    step=1000
                )

                fuel = st.selectbox(
                    "Топливо",
                    options=list(fuel_labels),
                    format_func=fuel_labels.get
                )

            with col2:
                transmission = st.selectbox(
                    "Коробка передач",
                    options=list(transmission_labels),
                    format_func=transmission_labels.get
                )

                owner = st.selectbox(
                    "Количество владельцев",
                    options=list(owner_labels),
                    format_func=owner_labels.get
                )

                seller_type = st.selectbox(
                    "Продавец",
                    options=list(seller_labels),
                    format_func=seller_labels.get
                )

            with st.expander(
                "Технические характеристики",
                expanded=True
            ):
                st.caption(
                    "Начальные значения приведены для примера. "
                    "Укажите его реальные характеристики."
                )

                tech1, tech2 = st.columns(2)

                with tech1:
                    engine = st.number_input(
                        "Объём двигателя, см³",
                        min_value=1,
                        value=1248,
                        step=100
                    )

                    max_power = st.number_input(
                        "Мощность, bhp",
                        min_value=0.1,
                        value=74.0,
                        step=1.0
                    )

                    seats_options = [2, 4, 5, 6, 7, 8, 9, 10, 14]

                    seats = st.selectbox(
                        "Количество мест",
                        options=seats_options,
                        index=seats_options.index(5)
                    )

                with tech2:
                    mileage = st.number_input(
                        "Пробег на единицу топлива, км/л или км/кг",
                        min_value=0.1,
                        value=20.0,
                        step=0.1,
                        help=(
                            "Км/л для бензина и дизеля; "
                            "км/кг для газа — как в исходном датасете."
                        )
                    )

                    torque = st.number_input(
                        "Крутящий момент, Н·м",
                        min_value=0.1,
                        value=190.0,
                        step=1.0
                    )

                    rpm = st.number_input(
                        "Обороты двигателя при максимальном "
                        "крутящем моменте, об/мин",
                        min_value=1,
                        value=2000,
                        step=100,
                        help="Для диапазона укажите верхнюю границу."
                    )

            submitted = st.form_submit_button(
                "Оценить автомобиль",
                type="primary"
            )

        if submitted:
            st.session_state.pop("single_result", None)

            mileage_unit = (
                "km/kg" if fuel in ["CNG", "LPG"] else "kmpl"
            )

            raw_car = pd.DataFrame([{
                "name": name,
                "year": year,
                "km_driven": km_driven,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "mileage": f"{mileage} {mileage_unit}",
                "engine": f"{engine} CC",
                "max_power": f"{max_power} bhp",
                "torque": f"{torque}Nm@ {rpm}rpm",
                "seats": seats
            }])

            try:
                price = predict_price(raw_car)[0]

                st.session_state["single_result"] = {
                    "price": price,
                    "name": name,
                    "year": year,
                    "km_driven": km_driven,
                    "data": raw_car
                }

            except (ValueError, TypeError, KeyError) as error:
                st.error(
                    f"Не удалось рассчитать стоимость: {error}"
                )

        if "single_result" in st.session_state:
            single_result = st.session_state["single_result"]

            st.subheader("Последний расчёт")

            st.write(
                f"{single_result['name']} · "
                f"{single_result['year']} год · "
                f"{single_result['km_driven']:,} км"
            )

            st.metric(
                "Прогноз стоимости",
                f"{single_result['price']:,.0f}".replace(",", " ")
            )

            st.caption(
                "Цена в денежных единицах исходного датасета. "
                "Результат относится к последнему отправленному набору "
                "характеристик. После изменения полей нажмите "
                "«Оценить автомобиль» повторно."
            )

            with st.expander("Характеристики последнего расчёта"):
                st.dataframe(
                    single_result["data"],
                    hide_index=True
                )