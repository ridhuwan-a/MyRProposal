"""Deterministic a priori statistical power & sample-size calculator using `statsmodels.stats.power`."""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

from statsmodels.stats.power import FTestAnovaPower, FTestPowerF2, TTestIndPower

PowerTestType = Literal["regression", "t_test", "anova"]


def compute_sample_size_and_power(
    *,
    test_type: PowerTestType = "regression",
    effect_size: float = 0.15,
    alpha: float = 0.05,
    power: float = 0.80,
    num_predictors: int = 4,
    num_groups: int = 3,
) -> dict[str, Any]:
    """Compute exact minimum sample size (`N`) via `statsmodels.stats.power` for quantitative designs.

    Parameters
    ----------
    test_type:
        - `"regression"`: Multiple regression / structural model F-test (Cohen's `f²`, default `0.15` medium).
        - `"t_test"`: Independent two-sample t-test (Cohen's `d`, default `0.50` medium if <=0.15 overridden? No, caller passes d).
        - `"anova"`: One-way ANOVA across `num_groups` (Cohen's `f`, default `0.25` medium).
    """
    eff = max(0.05, float(effect_size))
    alp = min(0.20, max(0.001, float(alpha)))
    pwr = min(0.99, max(0.50, float(power)))

    if test_type == "t_test":
        n_per_group = math.ceil(
            float(
                TTestIndPower().solve_power(
                    effect_size=eff, alpha=alp, power=pwr, ratio=1.0, alternative="two-sided"
                )
            )
        )
        total_n = n_per_group * 2
        summary = (
            f"A priori two-sample t-test power analysis (statsmodels, d = {eff:.2f}, α = {alp:.2f}, "
            f"power 1 − β = {pwr:.2f}) requires n = {n_per_group} per group (total N = {total_n})."
        )
        return {
            "test_type": "t_test",
            "effect_size": eff,
            "alpha": alp,
            "power": pwr,
            "n_per_group": n_per_group,
            "minimum_n": total_n,
            "methodological_summary": summary,
        }

    if test_type == "anova":
        k_grp = max(2, int(num_groups))
        n_per_group = math.ceil(
            float(
                FTestAnovaPower().solve_power(
                    effect_size=eff, alpha=alp, power=pwr, k_groups=k_grp
                )
            )
        )
        total_n = n_per_group * k_grp
        summary = (
            f"A priori one-way ANOVA power analysis (statsmodels, k = {k_grp} groups, "
            f"f = {eff:.2f}, α = {alp:.2f}, power 1 − β = {pwr:.2f}) requires "
            f"n = {n_per_group} per group (total N = {total_n})."
        )
        return {
            "test_type": "anova",
            "effect_size": eff,
            "alpha": alp,
            "power": pwr,
            "num_groups": k_grp,
            "n_per_group": n_per_group,
            "minimum_n": total_n,
            "methodological_summary": summary,
        }

    # Default: Multiple regression / F-test (df_num = num_predictors, effect_size = Cohen's f²)
    p_cnt = max(1, int(num_predictors))
    df_denom = float(
        FTestPowerF2().solve_power(
            effect_size=eff, df_num=p_cnt, alpha=alp, power=pwr
        )
    )
    if math.isnan(df_denom) or df_denom <= 0:
        # Fallback to Cohen's f² approximation if root finder fails at extreme boundaries
        df_denom = max(20.0, (8.0 + 2.0 * p_cnt) / max(0.02, eff))
    total_n = math.ceil(df_denom + p_cnt + 1)
    summary = (
        f"A priori F-test power analysis (statsmodels, predictors = {p_cnt}, "
        f"f² = {eff:.2f}, α = {alp:.2f}, power 1 − β = {pwr:.2f}) requires a minimum sample of N = {total_n}."
    )
    return {
        "test_type": "regression",
        "effect_size": eff,
        "alpha": alp,
        "power": pwr,
        "num_predictors": p_cnt,
        "minimum_n": total_n,
        "methodological_summary": summary,
    }


def compute_design_power_benchmark(
    *,
    paradigm: Optional[str],
    num_constructs: int = 4,
    methodology_text: str = "",
) -> Optional[dict[str, Any]]:
    """Compute a deterministic `statsmodels` sample-size benchmark for `positivism` or `pragmatism` designs."""
    norm_p = (paradigm or "").strip().lower()
    if norm_p == "interpretivism":
        return None

    low = (methodology_text or "").lower()
    if any(k in low for k in ("anova", "treatment arms", "3 groups", "4 groups")):
        return compute_sample_size_and_power(
            test_type="anova", effect_size=0.25, alpha=0.05, power=0.80, num_groups=3
        )
    if any(k in low for k in ("t-test", "t test", "two-group", "control vs treatment")):
        return compute_sample_size_and_power(
            test_type="t_test", effect_size=0.50, alpha=0.05, power=0.80
        )
    return compute_sample_size_and_power(
        test_type="regression",
        effect_size=0.15,
        alpha=0.05,
        power=0.80,
        num_predictors=max(2, min(8, num_constructs)),
    )
