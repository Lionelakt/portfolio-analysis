import polars as pl
import numpy as np
import pandas as pd

np.random.seed(42)

actions = ["AAPL", "GOOG", "MSFT", "TSLA", "AMZN"]
n_jours = 252

dates = pd.date_range("2023-01-01", periods=n_jours, freq="B").tolist()

df = pl.DataFrame({
    "date": dates * len(actions),
    "action": sorted(actions * n_jours),
    "prix": np.concatenate([
        p * (1 + np.random.normal(0.0003, 0.015, n_jours)).cumprod()
        for p in [185, 140, 320, 250, 178]
    ]).tolist(),
    "volume": np.random.randint(500_000, 2_000_000, n_jours * len(actions)).tolist()
})

print(df.head(10))