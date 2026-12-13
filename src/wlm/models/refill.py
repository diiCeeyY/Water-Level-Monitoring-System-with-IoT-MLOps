"""Validation-calibrated combination of learned levels and water-balance scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from wlm.tank import TankConfig


@dataclass
class RefillForecast:
    """Keep calibration together with the refitted predictors for serving."""

    models: tuple[Any, Any]
    columns: list[str]
    horizon: str
    tank: TankConfig
    peak_quartiles: np.ndarray | None = None
    weights: np.ndarray | None = None

    def scenarios(self, features, predictions):
        # Refilling, continued drawdown, or no change are distinct alternatives.
        level = features[:, self.columns.index("level")]
        duty = features[:, self.columns.index("pump_frac_6h")]
        rise = features[:, self.columns.index("rise_during_pump_6h")]
        demand = features[:, self.columns.index(f"expected_outflow_next{self.horizon}_L")]
        tank = self.tank
        stalled = (
            (duty * 6 * 60 >= tank.dry_run_timeout_minutes)
            & (rise < tank.dry_run_min_rise_pct)
            & (level <= tank.pump_on_at_or_below_pct + tank.dry_run_min_rise_pct)
        )
        midpoint = (tank.pump_on_at_or_below_pct + tank.pump_off_at_or_above_pct) / 2
        group = np.where(
            stalled,
            (level <= tank.warning_level_pct).astype(int),
            2 + (level >= midpoint).astype(int),
        )
        if self.peak_quartiles is not None:
            peak = features[:, self.columns.index("max_hourly_outflow_24h")]
            group = np.where(stalled, group, 2 + np.digitize(peak, self.peak_quartiles))
        present = np.where(np.isfinite(level), level, predictions[0])
        drained = np.maximum(0, present - demand * 100 / tank.capacity_l)
        full = np.full_like(present, tank.pump_off_at_or_above_pct)
        paths = np.column_stack([*predictions, present, drained, full]).clip(0, 100)
        if self.peak_quartiles is not None:
            # A single day of peak demand is noisy. Outside a stalled cycle
            # cap scenario corrections to the range of the learned forecasts
            # plus at most 8 pp (roughly 94 L in this tank).
            learned = paths[~stalled, :2]
            paths[~stalled] = paths[~stalled].clip(
                learned.min(axis=1)[:, None] - 8, learned.max(axis=1)[:, None] + 8
            )
        return group, paths

    def predict(self, features):
        if self.weights is None:
            raise ValueError("Missing refill calibration.")
        group, paths = self.scenarios(features, [model.predict(features) for model in self.models])
        return (paths * self.weights[group]).sum(axis=1)

    def calibrate(self, features, actual, normal, low_limit, bias_limit):
        """Minimize absolute error with a convex mixture per pump regime.

        Only train-only predictions on validation origins enter this optimization.
        One slack variable per row bounds both signs of the absolute residual.
        The ordinary selector independently checks every constraint afterwards.
        """
        from scipy import sparse
        from scipy.optimize import linprog

        group, paths = self.scenarios(features, [m.validation_predictions_ for m in self.models])
        if not np.isfinite(paths).all() or not normal.any():
            return None
        n, k = paths.shape
        groups = 4 if self.peak_quartiles is None else 6
        design = (paths[:, None, :] * np.eye(groups)[group, :, None]).reshape(n, groups * k)
        error = sparse.eye(n)
        limits = []
        bounds = []
        for mask, limit in ((np.ones(n, dtype=bool), 2.0), (normal, bias_limit)):
            mean_path = design[mask].mean(axis=0)
            mean_target = actual[mask].mean()
            for sign in (-1, 1):
                limits.append(np.r_[sign * mean_path, np.zeros(n)])
                bounds.append(limit - 1e-5 + sign * mean_target)
        low = features[:, self.columns.index("level")] < 40
        if low.any() and low_limit is not None:
            limits.append(np.r_[np.zeros(groups * k), low.astype(float)])
            bounds.append(low_limit * low.sum())
        # Penalize overrides of the two learned models and keep empty regimes on L1.
        penalty = np.tile([0, 0.01, 0.25, 0.5, 0.5], groups)
        penalty *= np.repeat(np.maximum(np.bincount(group, minlength=groups), 1), k)
        result = linprog(
            np.r_[penalty, np.ones(n)],
            A_ub=sparse.vstack(
                [
                    sparse.hstack([design, -error]),
                    sparse.hstack([-design, -error]),
                    sparse.csr_matrix(np.array(limits)),
                ]
            ),
            b_ub=np.r_[actual, -actual, bounds],
            A_eq=sparse.hstack(
                [np.kron(np.eye(groups), np.ones(k)), sparse.csr_matrix((groups, n))]
            ),
            b_eq=np.ones(groups),
            bounds=(0, None),
        )
        if not result.success:
            return None
        self.weights = result.x[: groups * k].reshape(groups, k)
        return (paths * self.weights[group]).sum(axis=1)
