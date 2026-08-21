"""
TrustTest — Synthetic Experiment Data Generator
================================================
Generates configurable, realistic A/B test datasets with known ground truth.
Use this for:
  1. Meta-validation: test whether the stats engine detects effects with the correct power/alpha
  2. Stress-testing: simulate rare-event, high-variance, or unbalanced scenarios
  3. Demo data: produce datasets for the Streamlit app and notebooks

Usage examples:
    python synthetic_data_generator.py --mode binary --n 10000 --baseline 0.10 --lift 0.02 --output data/ab_test.csv
    python synthetic_data_generator.py --mode continuous --n 5000 --baseline 5.0 --lift 0.30 --output data/revenue.csv
    python synthetic_data_generator.py --mode srm --n 10000 --srm-ratio 0.60 --output data/srm_test.csv
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path


def generate_binary_experiment(
    n_per_group: int,
    baseline_rate: float,
    true_lift: float,         # absolute lift, e.g. 0.02 means +2%
    n_segments: int = 3,
    include_novelty: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a binary-metric A/B experiment (e.g. purchase conversion).

    Returns a DataFrame with columns:
        user_id, variant, converted, segment, day_assigned, revenue_pre_exp
    """
    rng = np.random.default_rng(seed)

    rate_control = baseline_rate
    rate_treatment = baseline_rate + true_lift

    n_total = n_per_group * 2
    variants = np.array(["control"] * n_per_group + ["treatment"] * n_per_group)
    rng.shuffle(variants)

    # Segment labels — different baseline rates per segment to allow Simpson's Paradox demo
    segments = [f"segment_{i}" for i in range(n_segments)]
    segment_weights = rng.dirichlet(np.ones(n_segments))
    user_segments = rng.choice(segments, size=n_total, p=segment_weights)

    # Conversion probabilities (vary by segment to create subgroup heterogeneity)
    segment_baseline = {s: baseline_rate * (0.5 + i * 0.5) for i, s in enumerate(segments)}

    conversions = []
    for v, seg in zip(variants, user_segments):
        seg_base = segment_baseline[seg]
        if v == "control":
            p = seg_base
        else:
            p = seg_base + true_lift  # uniform lift across segments

        converted = rng.binomial(1, np.clip(p, 0, 1))
        conversions.append(converted)

    # Day assigned (uniform across 30 days — for novelty/daily trend analysis)
    days = rng.integers(1, 31, size=n_total)

    # Pre-experiment metric (correlated with outcome — used for CUPED)
    correlation = 0.6
    pre_exp_raw = rng.standard_normal(n_total)
    outcome_noise = rng.standard_normal(n_total)
    # Build correlated pre-exp metric (revenue 7 days before experiment)
    revenue_pre_exp = (baseline_rate * 10 + pre_exp_raw * 2).clip(0)

    df = pd.DataFrame({
        "user_id": [f"user_{i:07d}" for i in range(n_total)],
        "variant": variants,
        "converted": conversions,
        "segment": user_segments,
        "day_assigned": days,
        "revenue_pre_exp": np.round(revenue_pre_exp, 2),
    })

    # Optional: inject novelty decay — treatment effect fades after day 7
    if include_novelty and true_lift != 0:
        mask = (df["variant"] == "treatment") & (df["day_assigned"] > 7)
        # Reduce effect by 60% after day 7
        decay_flip = rng.binomial(1, 0.6, size=mask.sum())
        df.loc[mask, "converted"] = df.loc[mask, "converted"] * (1 - decay_flip * true_lift / rate_treatment)
        df["converted"] = df["converted"].clip(0, 1).round().astype(int)

    return df


def generate_continuous_experiment(
    n_per_group: int,
    baseline_mean: float,
    true_lift: float,        # absolute lift in same units as mean
    noise_std_multiplier: float = 0.5,   # std = baseline_mean * multiplier
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a continuous-metric A/B experiment (e.g. revenue per user).

    Returns a DataFrame with columns:
        user_id, variant, metric_value, revenue_pre_exp
    """
    rng = np.random.default_rng(seed)

    std = baseline_mean * noise_std_multiplier
    n_total = n_per_group * 2
    variants = np.array(["control"] * n_per_group + ["treatment"] * n_per_group)
    rng.shuffle(variants)

    # Correlated pre-experiment metric for CUPED
    pre_noise = rng.standard_normal(n_total)
    exp_noise = rng.standard_normal(n_total)
    correlation = 0.65
    corr_noise = correlation * pre_noise + np.sqrt(1 - correlation ** 2) * exp_noise

    revenue_pre_exp = (baseline_mean + pre_noise * std).clip(0)

    metric_values = []
    for i, v in enumerate(variants):
        mean = baseline_mean if v == "control" else baseline_mean + true_lift
        val = mean + corr_noise[i] * std
        metric_values.append(max(0, val))

    df = pd.DataFrame({
        "user_id": [f"user_{i:07d}" for i in range(n_total)],
        "variant": variants,
        "metric_value": np.round(metric_values, 4),
        "revenue_pre_exp": np.round(revenue_pre_exp, 2),
    })

    return df


def generate_srm_experiment(
    n_total: int,
    treatment_ratio: float = 0.60,   # e.g. 0.60 = treatment got 60% of traffic (broken split)
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate an experiment with a deliberate Sample Ratio Mismatch.
    Used to test/demo the SRM detection logic.
    """
    rng = np.random.default_rng(seed)

    n_treatment = int(n_total * treatment_ratio)
    n_control = n_total - n_treatment

    variants = np.array(["control"] * n_control + ["treatment"] * n_treatment)
    conversions = np.concatenate([
        rng.binomial(1, 0.10, n_control),
        rng.binomial(1, 0.11, n_treatment),
    ])

    df = pd.DataFrame({
        "user_id": [f"user_{i:07d}" for i in range(n_total)],
        "variant": variants,
        "converted": conversions,
    })

    return df


def main():
    parser = argparse.ArgumentParser(description="TrustTest Synthetic Experiment Generator")
    parser.add_argument("--mode", choices=["binary", "continuous", "srm"], default="binary",
                        help="Type of experiment to generate")
    parser.add_argument("--n", type=int, default=10000,
                        help="Users per group (binary/continuous) or total users (srm)")
    parser.add_argument("--baseline", type=float, default=0.10,
                        help="Baseline conversion rate (binary) or mean (continuous)")
    parser.add_argument("--lift", type=float, default=0.02,
                        help="True absolute treatment lift")
    parser.add_argument("--segments", type=int, default=3,
                        help="Number of user segments (binary mode only)")
    parser.add_argument("--no-novelty", action="store_true",
                        help="Disable novelty effect decay injection")
    parser.add_argument("--noise-std", type=float, default=0.5,
                        help="Std multiplier for continuous mode (std = baseline * multiplier)")
    parser.add_argument("--srm-ratio", type=float, default=0.60,
                        help="Treatment traffic fraction for SRM mode")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--output", type=str, default="data/synthetic_ab_test.csv",
                        help="Output CSV path")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "binary":
        df = generate_binary_experiment(
            n_per_group=args.n,
            baseline_rate=args.baseline,
            true_lift=args.lift,
            n_segments=args.segments,
            include_novelty=not args.no_novelty,
            seed=args.seed,
        )
        print(f"\n[Binary Experiment] Generated {len(df):,} users")
        print(f"  True control rate:   {args.baseline:.4f} ({args.baseline*100:.2f}%)")
        print(f"  True treatment rate: {args.baseline + args.lift:.4f} ({(args.baseline + args.lift)*100:.2f}%)")
        print(f"  True lift:           +{args.lift*100:.2f}%")

    elif args.mode == "continuous":
        df = generate_continuous_experiment(
            n_per_group=args.n,
            baseline_mean=args.baseline,
            true_lift=args.lift,
            noise_std_multiplier=args.noise_std,
            seed=args.seed,
        )
        print(f"\n[Continuous Experiment] Generated {len(df):,} users")
        print(f"  True control mean:   {args.baseline:.4f}")
        print(f"  True treatment mean: {args.baseline + args.lift:.4f}")
        print(f"  True lift:           +{args.lift:.4f}")

    elif args.mode == "srm":
        df = generate_srm_experiment(
            n_total=args.n,
            treatment_ratio=args.srm_ratio,
            seed=args.seed,
        )
        print(f"\n[SRM Experiment] Generated {len(df):,} users")
        print(f"  Treatment ratio: {args.srm_ratio:.2f} (expected: 0.50)")
        print(f"  Control: {(df['variant']=='control').sum():,} | Treatment: {(df['variant']=='treatment').sum():,}")

    df.to_csv(args.output, index=False)
    print(f"\n  Saved to: {args.output}")
    print(f"  Shape:    {df.shape}")
    print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
