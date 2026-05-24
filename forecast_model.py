New
+159
-0

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from . import YahooFinance


@dataclass
class ModelArtifacts:
    model: GradientBoostingRegressor
    feature_columns: list[str]
    train_rows: int
    test_rows: int
    mae: float
    r2: float


class StockForecastModel:
    """Build a one-month stock price-change forecasting model.

    Features include moving averages, price-weighted volume aggregates,
    one-week and one-month momentum, and external market features from
    gold and VIX weekly changes.
    """

    def __init__(
        self,
        stock_ticker: str,
        market_cap_usd: float,
        category_label: str,
        history_range: str = "5y",
    ) -> None:
        self.stock_ticker = stock_ticker
        self.market_cap_usd = market_cap_usd
        self.category_label = category_label
        self.history_range = history_range
        self.data: Optional[pd.DataFrame] = None
        self.artifacts: Optional[ModelArtifacts] = None

    def load_raw_data(self) -> pd.DataFrame:
        stock = YahooFinance(self.stock_ticker, result_range=self.history_range, interval="1d").result
        gold = YahooFinance("GC=F", result_range=self.history_range, interval="1d").result
        vix = YahooFinance("^VIX", result_range=self.history_range, interval="1d").result

        df = stock[["Open", "High", "Low", "Close", "Volume"]].copy()
        df["gold_close"] = gold["Close"].reindex(df.index).ffill()
        df["vix_close"] = vix["Close"].reindex(df.index).ffill()
        self.data = df.dropna().copy()
        return self.data

    def build_features(self) -> pd.DataFrame:
        if self.data is None:
            self.load_raw_data()

        df = self.data.copy()
        df["ma_20"] = df["Close"].rolling(20).mean()
        df["ma_120"] = df["Close"].rolling(120).mean()
        df["ma_200"] = df["Close"].rolling(200).mean()

        df["price_weighted_volume"] = df["Close"] * df["Volume"]
        df["pwv_1w"] = df["price_weighted_volume"].rolling(5).mean()
        df["pwv_1m"] = df["price_weighted_volume"].rolling(21).mean()

        df["change_1w"] = df["Close"].pct_change(5)
        df["change_1m"] = df["Close"].pct_change(21)
        df["gold_change_1w"] = df["gold_close"].pct_change(5)
        df["vix_change_1w"] = df["vix_close"].pct_change(5)

        df["stock_category"] = self.category_label
        df["is_large_cap_10b"] = float(self.market_cap_usd > 10_000_000_000)

        df["target_1m_price_change"] = df["Close"].shift(-21) / df["Close"] - 1
        df = pd.get_dummies(df, columns=["stock_category"], drop_first=False)

        feature_cols = [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
            "ma_20",
            "ma_120",
            "ma_200",
            "pwv_1w",
            "pwv_1m",
            "change_1w",
            "change_1m",
            "gold_change_1w",
            "vix_change_1w",
            "is_large_cap_10b",
        ] + [c for c in df.columns if c.startswith("stock_category_")]

        engineered = df[feature_cols + ["target_1m_price_change"]].dropna()
        self.data = engineered
        return engineered

    def train(self, random_state: int = 42) -> ModelArtifacts:
        if self.data is None or "target_1m_price_change" not in self.data.columns:
            self.build_features()

        df = self.data.copy()
        X = df.drop(columns=["target_1m_price_change"])
        y = df["target_1m_price_change"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=random_state,
            shuffle=False,
        )

        model = GradientBoostingRegressor(random_state=random_state)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        artifacts = ModelArtifacts(
            model=model,
            feature_columns=list(X.columns),
            train_rows=len(X_train),
            test_rows=len(X_test),
            mae=float(mean_absolute_error(y_test, preds)),
            r2=float(r2_score(y_test, preds)),
        )
        self.artifacts = artifacts
        return artifacts

    def predict_latest(self) -> float:
        if self.artifacts is None:
            raise RuntimeError("Call train() before predict_latest().")

        latest = self.data[self.artifacts.feature_columns].tail(1)
        return float(self.artifacts.model.predict(latest)[0])


def build_multi_stock_dataset(configs: Iterable[dict], history_range: str = "5y") -> pd.DataFrame:
    """Create a combined dataset across several stocks in the same category schema.

    Each config should include: ticker, market_cap_usd, category_label.
    """

    frames: list[pd.DataFrame] = []
    for cfg in configs:
        model = StockForecastModel(
            stock_ticker=cfg["ticker"],
            market_cap_usd=float(cfg["market_cap_usd"]),
            category_label=cfg["category_label"],
            history_range=history_range,
        )
        frames.append(model.build_features())

    return pd.concat(frames, axis=0).dropna()