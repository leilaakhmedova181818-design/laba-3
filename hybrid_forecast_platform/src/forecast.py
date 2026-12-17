"""
Демонстрационный прототип прогноза месячной выручки.
Запуск: python src/forecast.py
Зависимости: pandas, numpy, matplotlib, scikit-learn
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(42)
dates = pd.date_range("2021-01-01", periods=60, freq="MS")
t = np.arange(len(dates))
# Синтетические, но реалистичные данные: тренд + сезонность + шум.
inflation = 5.0 + 0.04 * t + rng.normal(0, 0.35, len(t))
fx_rate = 75 + 0.12 * t + 2.5 * np.sin(2*np.pi*t/12) + rng.normal(0, 0.8, len(t))
revenue = (12_000 + 95*t + 900*np.sin(2*np.pi*t/12)
           - 55*inflation + 8*fx_rate + rng.normal(0, 350, len(t)))

df = pd.DataFrame({
    "date": dates, "revenue": revenue,
    "inflation_pct": inflation, "fx_rate": fx_rate
})
for lag in (1, 2, 3, 12):
    df[f"revenue_lag_{lag}"] = df["revenue"].shift(lag)
df["month"] = df["date"].dt.month
df = df.dropna().reset_index(drop=True)

features = ["inflation_pct", "fx_rate", "month",
            "revenue_lag_1", "revenue_lag_2", "revenue_lag_3", "revenue_lag_12"]
split = int(len(df) * 0.8)
train, test = df.iloc[:split], df.iloc[split:]
model = RandomForestRegressor(n_estimators=250, max_depth=5, random_state=42)
model.fit(train[features], train["revenue"])
test = test.copy()
test["forecast"] = model.predict(test[features])

mae = mean_absolute_error(test["revenue"], test["forecast"])
mape = mean_absolute_percentage_error(test["revenue"], test["forecast"]) * 100
print(f"MAE: {mae:,.2f}")
print(f"MAPE: {mape:.2f}%")

# График сравнения факта и прогноза на тестовом интервале.
plt.figure(figsize=(11, 5))
plt.plot(test["date"], test["revenue"], marker="o", label="Факт")
plt.plot(test["date"], test["forecast"], marker="o", label="Прогноз")
plt.title("Прогноз месячной выручки предприятия")
plt.xlabel("Месяц")
plt.ylabel("Выручка, условные тыс. руб.")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "actual_vs_forecast.png", dpi=160)
test[["date", "revenue", "forecast"]].to_csv(OUT / "forecast_results.csv", index=False)
print(f"График и результаты сохранены в {OUT}")
