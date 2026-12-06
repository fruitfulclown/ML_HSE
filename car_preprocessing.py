import pandas as pd


def parse_torque(value):

    if pd.isna(value):
        return float("nan"), float("nan")

    # Убираем пробелы и разделители тысяч.
    text = str(value).lower().replace(" ", "").replace(",", "")

    # Сохраняем допуск и приводим разделители к одному виду.
    text = text.replace("+/-", "±").replace("at", "@").replace("/", "@")
    parts = text.split("@", 1)

    # Например, из 380Nm(38.7kgm) берём 380Nm.
    moment = parts[0].split("(")[0]
    torque = float(moment.replace("nm", "").replace("kgm", ""))

    # Переводим kgm в Н·м, если значение ещё не указано в Н·м.
    if "kgm" in text and "nm" not in text and "(" not in parts[0]:
        torque *= 9.80665

    # Если обороты не указаны, оставляем пропуск.
    rpm = float("nan")

    if len(parts) > 1:
        speed = (
            parts[1]
            .split("(")[0]
            .replace("rpm", "")
            .replace("~", "-")
        )

        if "±" in speed:
            # 3000 +/- 500 → 3500.
            rpm = sum(float(x) for x in speed.split("±"))
        elif speed:
            # 1500-2500 → 2500; одиночное число сохраняем.
            rpm = max(float(x) for x in speed.split("-"))

    return torque, rpm


def prepare_features(data, medians, year_reference):
    """Готовит признаки из сырого CSV для обученной модели.

    Пропуски заполняются медианами из train до создания новых признаков.
    """
    df = data.copy()

    # Убираем единицы измерения и преобразуем значения в числа.
    for col in ["mileage", "engine", "max_power"]:
        df[col] = pd.to_numeric(
            df[col].astype("string").str.split().str[0],
            errors="coerce"
        )

    # Разделяем крутящий момент и обороты двигателя.
    df[["torque", "max_torque_rpm"]] = pd.DataFrame(
        df["torque"].apply(parse_torque).tolist(),
        index=df.index
    )

    # Используем сохранённые медианы ДО расчёта новых признаков.
    df = df.fillna(medians)

    # Извлекаем модель и комплектацию из полного названия.
    words = df["name"].astype("string").str.split()
    df["car_model"] = words.str[:2].str.join(" ")
    df["trim"] = words.str[2:].str.join(" ")

    # Затем сокращаем name до марки.
    df["name"] = words.str[0].replace({
        "Land": "Land Rover",
        "Ashok": "Ashok Leyland"
    })

    # Рассчитываем мощность на литр объёма двигателя.
    engine_liters = df["engine"].where(df["engine"] > 0) / 1000
    df["power_per_liter"] = df["max_power"] / engine_liters

    # Используем тот же опорный год, что при обучении.
    year_offset = df["year"] - year_reference
    df["year_power"] = year_offset * df["max_power"]
    df["year_engine"] = year_offset * df["engine"]

    return df