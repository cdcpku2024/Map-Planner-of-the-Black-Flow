"""Layer-1 exit shadow price (resource exchange rate) OLS regression module."""

import json
import math
from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from config import DEFAULT_CONFIG, GameConfig
from env import Bag, MapInstance, generate_map_instance


FEATURE_NAMES = ["intercept", "P1", "HP1", "S1", "F1", "J1"]
FEATURE_LABELS = {
    "intercept": "截距项 (β0)",
    "P1": "一层出口战力 (P1)",
    "HP1": "一层出口生命 (HP1)",
    "S1": "即时银币当量 (S1)",
    "F1": "携带旅行绒件数 (F1)",
    "J1": "携带喷气背包件数 (J1)",
}


def extract_l1_features(hp: int, power: int, silver: int, bag: Bag) -> List[float]:
    """Extract [1, P1, HP1, S1, F1, J1] from a Layer-1 exit state."""
    s1 = float(silver + sum(bag.frost_trees) + sum(bag.travel_furs))
    f1 = float(len(bag.travel_furs))
    j1 = float(bag.jetpacks)
    return [1.0, float(power), float(hp), s1, f1, j1]


@dataclass
class ShadowPriceModel:
    feature_names: List[str]
    beta: List[float]
    se: List[float]
    t_stats: List[float]
    p_values: List[float]
    r2: float
    n_samples: int
    n_jetpack_samples: int
    eff_weights: Dict[str, float]

    def predict_l1_exit(
        self,
        hp: int,
        power: int,
        silver: int,
        bag: Bag,
        cfg: GameConfig = DEFAULT_CONFIG,
    ) -> float:
        """Predict expected final power from Layer-1 exit state using stabilized shadow prices."""
        s1 = float(silver + sum(bag.frost_trees) + sum(bag.travel_furs))
        f1 = float(len(bag.travel_furs))
        j1 = float(bag.jetpacks)
        w = self.eff_weights
        return (
            w["intercept"]
            + w["P1"] * float(power)
            + w["HP1"] * float(hp)
            + w["S1"] * s1
            + w["F1"] * f1
            + w["J1"] * j1
        )

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)


def fit_shadow_price_model(
    n_train: int = 200,
    seed_offset: int = 2000,
    cfg: GameConfig = DEFAULT_CONFIG,
    runner_fn: Optional[Callable[[MapInstance, str, GameConfig], Tuple[int, bool, Optional[Tuple[int, int, int, Bag]]]]] = None,
) -> ShadowPriceModel:
    """Collect L1-exit -> final_score samples on independent training maps and fit OLS."""
    if runner_fn is None:
        from policies import run_episode_with_l1
        runner_fn = run_episode_with_l1

    explore_profiles = ["ce_conservative", "ce_balanced", "ce_aggressive", "greedy"]
    X_rows: List[List[float]] = []
    y_rows: List[float] = []

    for i in range(n_train):
        m = generate_map_instance(seed=seed_offset + i, cfg=cfg)
        for prof in explore_profiles:
            final_score, l1_alive, l1_state = runner_fn(m, prof, cfg)
            if l1_alive and l1_state is not None:
                hp1, p1, s1, bag1 = l1_state
                X_rows.append(extract_l1_features(hp1, p1, s1, bag1))
                y_rows.append(float(final_score))

    X = np.array(X_rows, dtype=float)
    y = np.array(y_rows, dtype=float)
    n, k = X.shape

    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    resid = y - y_hat
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    dof = max(1, n - k)
    sigma2 = ss_res / dof
    cov_beta = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(0.0, np.diag(cov_beta)))
    t_stats = np.where(se > 1e-12, beta / se, 0.0)
    p_values = 2.0 * stats.t.sf(np.abs(t_stats), df=dof)

    n_jetpack_samples = int(np.sum(X[:, 5] > 0))
    eff_weights = {
        "intercept": float(beta[0]),
        "P1": max(float(beta[1]), 0.50),
        "HP1": max(float(beta[2]), 0.10),
        "S1": max(float(beta[3]), 0.15),
        "F1": max(float(beta[4]), 0.30),
        "J1": max(float(beta[5]), 1.20),
    }

    return ShadowPriceModel(
        feature_names=FEATURE_NAMES,
        beta=[float(v) for v in beta],
        se=[float(v) for v in se],
        t_stats=[float(v) for v in t_stats],
        p_values=[float(v) for v in p_values],
        r2=float(r2),
        n_samples=n,
        n_jetpack_samples=n_jetpack_samples,
        eff_weights=eff_weights,
    )
