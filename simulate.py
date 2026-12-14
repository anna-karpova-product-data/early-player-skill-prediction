"""Independent synthetic population and match events; no employer data."""
from __future__ import annotations
import numpy as np
import pandas as pd


def simulate(n: int = 6000, seed: int = 17) -> pd.DataFrame:
    if n < 100:
        raise ValueError('n must be at least 100')
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, 1, n)
    # Weak temporal shift forces validation on later cohorts.
    day = np.arange(n) * 120 // n
    shift = (day >= 90) * 0.15
    records = {'player_id': np.arange(n), 'join_day': day, 'latent_skill': skill}
    for match in range(1, 4):
        played = np.ones(n, dtype=bool) if match == 1 else rng.random(n) < (0.78 if match == 2 else 0.60)
        # Features are observed during each initial match, never after scoring.
        records[f'played_{match}'] = played.astype(int)
        records[f'actions_{match}'] = np.where(played, skill + shift + rng.normal(0, 1.2, n), np.nan)
        records[f'success_{match}'] = np.where(played, skill * 0.7 + rng.normal(0, 1.4, n), np.nan)
    # Players with low skill are less likely to reach the future evaluation window.
    p_observed = 1 / (1 + np.exp(-(-0.1 + 0.65 * skill)))
    observed = rng.random(n) < p_observed
    # Future proxy: an independent performance score in matches 4–10.
    records['future_proxy'] = np.where(observed, skill + rng.normal(0, 0.65, n), np.nan)
    return pd.DataFrame(records)
