"""Two-part freight rate model.

    log(rate per mile) = g(structural features)   <- LightGBM
                       + b . market features       <- linear (OLS)

g() learns lane, distance, equipment and weight effects, which are nonlinear
and interact. The market part is linear on purpose: it has to extrapolate into
Nov-Dec, which the training data never covers. Trees cannot extrapolate a trend;
three interpretable coefficients can, and they stayed stable across backtests.

The two parts are fitted by backfitting: fit the trees on the target minus the
market part, refit the market coefficients on the target minus the trees, repeat.

Rate outliers: a first robust fit (Huber loss) scores every training load; loads
priced below 0.7x or above 1.4x of that expectation are treated as pricing
errors and dropped before the final fit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from . import config, features


class FreightRateModel:
    def __init__(self, gbm_params: dict | None = None, market_features: list[str] | None = None,
                 backfit_rounds: int = 3):
        self.gbm_params = dict(config.GBM_PARAMS if gbm_params is None else gbm_params)
        self.market_features = list(features.MARKET if market_features is None else market_features)
        self.backfit_rounds = backfit_rounds

    # ----- fitting -------------------------------------------------------
    def _market_matrix(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.market_features].to_numpy(dtype=float)

    def _fit_parts(self, X: pd.DataFrame, y: np.ndarray, gbm_params: dict):
        M = self._market_matrix(X)
        M_mean = M.mean(axis=0)
        Mc = M - M_mean
        beta = np.zeros(M.shape[1])
        gbm = None
        for _ in range(self.backfit_rounds):
            gbm = LGBMRegressor(**gbm_params).fit(X[features.STRUCTURAL], y - Mc @ beta)
            resid = y - gbm.predict(X[features.STRUCTURAL])
            if M.shape[1]:
                beta = np.linalg.lstsq(Mc, resid - resid.mean(), rcond=None)[0]
        return gbm, beta, M_mean

    def fit(self, df: pd.DataFrame) -> "FreightRateModel":
        X = features.build(df)
        y = np.log(df[config.TARGET].to_numpy() / df["distance"].to_numpy())

        # Pass 1: robust fit on everything, used only to find pricing errors.
        robust = {**self.gbm_params, "objective": "huber", "alpha": 0.1}
        gbm, beta, m_mean = self._fit_parts(X, y, robust)
        expected = gbm.predict(X[features.STRUCTURAL]) + (self._market_matrix(X) - m_mean) @ beta
        ratio = np.exp(y - expected)
        self.outlier_mask_ = (ratio < config.OUTLIER_LOW) | (ratio > config.OUTLIER_HIGH)
        self.outlier_ratio_ = ratio

        # Pass 2: final fit on clean loads only.
        keep = ~self.outlier_mask_
        self.gbm_, self.beta_, self.market_mean_ = self._fit_parts(X[keep], y[keep], self.gbm_params)
        return self

    # ----- prediction ----------------------------------------------------
    def predict_log_rpm(self, df: pd.DataFrame) -> np.ndarray:
        X = features.build(df)
        structural = self.gbm_.predict(X[features.STRUCTURAL])
        market = (self._market_matrix(X) - self.market_mean_) @ self.beta_
        return structural + market

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log_rpm(df)) * df["distance"].to_numpy()

    def market_coefficients(self) -> dict:
        return dict(zip(self.market_features, self.beta_))
