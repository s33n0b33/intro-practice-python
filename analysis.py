"""Анализ синтетических почасовых показаний электросчётчика."""
from io import StringIO
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.switch_backend("Agg")


def generate():
    """Воспроизводимый эксперимент с двумя интервалами суток."""
    rng = random.Random(42)
    rows = []
    for day in range(28):
        for hour in range(24):
            # Вторая половина месяца холоднее. Днём работают приборы.
            temp = round(8 - day * 0.6 + rng.uniform(-3, 3), 1)
            load = 1.2 + max(0, 10 - temp) * 0.18
            load += 0.8 if 8 <= hour < 20 else 0
            load += rng.uniform(-0.4, 0.4)
            rows.append([day + 1, hour, temp, round(load, 2)])
    frame = pd.DataFrame(rows, columns=["day", "hour", "temp", "kwh"])
    # Три разных нарушения и один точный повтор для проверки фильтра.
    frame.loc[2, "temp"] = np.nan
    frame.loc[3, "kwh"] = -1
    frame.loc[4, "temp"] = 99
    return pd.concat([frame, frame.iloc[[0]]], ignore_index=True)


def clean(raw):
    """Отделить непригодные строки, сохраняя исходные номера."""
    data = raw.apply(pd.to_numeric, errors="coerce")
    # Для суток и часов допустимы только целые номера.
    valid = (data.day.isin(range(1, 29)) & data.hour.isin(range(24))
             & data.temp.between(-40, 45) & data.kwh.between(0, 20))
    # Повторный ключ проверяется только среди пригодных измерений.
    accepted = data.loc[valid].drop_duplicates(["day", "hour"])
    rejected = raw.loc[~raw.index.isin(accepted.index)]
    if accepted.empty:
        raise ValueError("Нет пригодных измерений")
    return accepted.copy(), rejected


def summarize(data):
    """Статистика, группы, суммы и объединение по номеру суток."""
    stats = data[["temp", "kwh"]].agg(
        ["count", "mean", "median", "std", "min", "max"]
    )
    stats.loc["sum", "kwh"] = data.kwh.sum()
    data = data.assign(
        shift=np.where(data.hour.between(8, 19), "День", "Ночь"),
        week=(data.day - 1) // 7 + 1,
        band=pd.cut(data.temp, [-40, 0, 5, 45], include_lowest=True,
                    labels=["До 0 °C", "0–5 °C", "Выше 5 °C"]),
    )
    weekly = data.groupby(["week", "shift"]).kwh.agg(["size", "sum", "mean"])
    bands = data.groupby("band", observed=True).kwh.agg(
        ["size", "sum", "mean"]
    )
    temp = data.groupby("day").temp.mean().rename("mean_temp")
    energy = data.groupby("day").kwh.sum().rename("total_kwh")
    daily = pd.concat([temp, energy], axis=1)
    daily["hours"] = data.groupby("day").size()
    daily["mean_kwh"] = daily.total_kwh / daily.hours
    # После удаления повторов 24 записи означают полный набор часов.
    daily["complete"] = daily.hours.eq(24)
    return data, stats, weekly, bands, daily


def plots(data, weekly, bands, full, folder):
    """Сохранить исходные, промежуточные и объединённые данные."""
    def save(name, title, xlabel, ylabel):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(folder / name, dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(data.temp, data.kwh, s=12, alpha=0.45)
    save("points.png", "Часовые измерения", "Температура, °C",
         "Энергия, кВт·ч")
    fig, ax = plt.subplots(figsize=(8, 4))
    weekly["sum"].unstack().plot.bar(ax=ax, rot=0)
    save("weeks.png", "Расход по неделям", "Неделя", "Энергия, кВт·ч")
    fig, ax = plt.subplots(figsize=(8, 4))
    bands["mean"].plot.bar(ax=ax, rot=0, color="#286880")
    save("bands.png", "Средний расход за час", "Диапазон", "Энергия, кВт·ч")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(full.mean_temp, full.total_kwh, color="#186253")
    save("daily.png", "Полные сутки", "Средняя температура, °C",
         "Суточный расход, кВт·ч")


def save_tables(folder, tables):
    """Сохранить ключи групп и исходные номера отклонённых строк."""
    for name, table in tables.items():
        # У clean ключ уже хранится в столбцах day и hour.
        table.to_csv(folder / f"{name}.csv", index=name != "clean")


def main(root=None):
    if root is None:
        root = Path(__file__).resolve().parent
    output = root / "results"
    output.mkdir(exist_ok=True)
    raw = pd.read_csv(root / "dataset.csv")
    clean_data, rejected = clean(raw)
    data, stats, weekly, bands, daily = summarize(clean_data)
    save_tables(output, {
        "clean": data, "rejected": rejected, "stats": stats,
        "weekly": weekly, "bands": bands, "daily": daily,
    })
    # Для графика и корреляции используем одни и те же полные сутки.
    full = daily.loc[daily.complete]
    correlation = full.mean_temp.corr(full.total_kwh)
    summary = StringIO()
    data.info(buf=summary)
    report = (f"Исходных строк: {len(raw)}\nПринято: {len(data)}\n"
              f"Отклонено: {len(rejected)}\n"
              f"{summary.getvalue()}\n"
              f"{stats.round(3)}\n\n{weekly.round(3)}\n\n"
              f"{bands.round(3)}\n"
              f"Полных суток: {daily.complete.sum()}\n"
              f"Корреляция по полным суткам: {correlation:.3f}\n")
    print(report, end="")
    (output / "report.txt").write_text(report, encoding="utf-8")
    plots(data, weekly, bands, full, output)


if __name__ == "__main__":
    main()
