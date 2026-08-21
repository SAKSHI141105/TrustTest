"""
TrustTest — Advanced Rigor Layer (Week 3)
==========================================
This notebook covers:
  1. Sequential testing / always-valid p-values (mSPRT — solves peeking problem)
  2. CUPED variance reduction (using pre-experiment data)
  3. Multiple-testing correction: Benjamini-Hochberg FDR
  4. Segment / heterogeneous treatment effect analysis (Simpson's Paradox detection)
  5. Novelty-effect check: daily effect-size trend over time
  6. Bayesian Beta-Binomial cross-check

Run: jupyter notebook advanced_rigor.ipynb (or run as .py)
"""

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

# Load or import the synthetic data generator
import sys
sys.path.append("..")
try:
    from synthetic_data_generator import generate_binary_experiment, generate_continuous_experiment
    HAS_GENERATOR = True
except ImportError:
    HAS_GENERATOR = False

plt.rcParams.update({
    "figure.facecolor": "#FAFAF8",
    "axes.facecolor": "#FAFAF8",
    "axes.edgecolor": "#E5E5DF",
    "axes.grid": True,
    "grid.color": "#E5E5DF",
    "grid.linewidth": 0.5,
    "font.family": "monospace",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ═══════════════════════════════════════════════════════════════════════════════
# 1. SEQUENTIAL TESTING — mSPRT Always-Valid P-Values
# ═══════════════════════════════════════════════════════════════════════════════
print("═" * 70)
print("1. SEQUENTIAL TESTING — mSPRT Always-Valid P-Values")
print("═" * 70)

def always_valid_pvalue(s, n, variance, tau=0.015):
    """
    Mixture Sequential Probability Ratio Test (mSPRT) p-value.
    Always valid regardless of when you peek.
    s:        running test statistic (effective_n * lift)
    n:        effective sample size (n_a * n_b / (n_a + n_b))
    variance: pooled variance (p_pool * (1 - p_pool))
    tau:      mixing parameter (expected effect scale)
    """
    if n <= 0 or variance <= 0: return 1.0
    tau_sq = tau ** 2
    V_t = n * variance
    info_ratio = V_t / (V_t + tau_sq)
    exponent = (s ** 2 * tau_sq) / (2 * variance * (V_t + tau_sq))
    if not np.isfinite(exponent): return 1.0
    lambda_val = np.sqrt(info_ratio) * np.exp(exponent)
    return float(np.clip(1 / lambda_val, 0, 1)) if lambda_val > 0 else 1.0


def simulate_sequential_peeking(mode="null", users_per_day=300, days=28,
                                  baseline=0.10, lift=0.018, seed=42):
    """
    Simulates daily peeking over 28 days and computes:
    - Standard fixed-horizon p-value at each peek
    - mSPRT always-valid p-value at each peek
    """
    rng = np.random.default_rng(seed)
    rate_a = baseline
    rate_b = baseline if mode == "null" else baseline + lift

    rows = []
    cum_a, cum_b, cum_ca, cum_cb = 0, 0, 0, 0

    for day in range(1, days + 1):
        da = rng.binomial(users_per_day, rate_a)
        db = rng.binomial(users_per_day, rate_b)
        cum_a += users_per_day; cum_b += users_per_day
        cum_ca += da;           cum_cb += db

        pa = cum_ca / cum_a
        pb = cum_cb / cum_b
        p_pool = (cum_ca + cum_cb) / (cum_a + cum_b)
        se = np.sqrt(p_pool * (1 - p_pool) * (1/cum_a + 1/cum_b))
        z = (pb - pa) / se if se > 0 else 0
        p_fixed = float(2 * (1 - stats.norm.cdf(abs(z))))

        n_eff = (cum_a * cum_b) / (cum_a + cum_b)
        s_t = n_eff * (pb - pa)
        p_seq = always_valid_pvalue(s_t, n_eff, p_pool * (1 - p_pool))

        rows.append({"day": day, "users_a": cum_a, "users_b": cum_b,
                     "rate_a": pa, "rate_b": pb,
                     "p_fixed": p_fixed, "p_sequential": p_seq})

    return pd.DataFrame(rows)

# Simulate both null and alternative scenarios
df_null = simulate_sequential_peeking("null", seed=7)
df_alt  = simulate_sequential_peeking("alternative", seed=12)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
alpha_line = 0.05
titles = ["Null (A/A): True Effect = 0", "Alternative (A/B): True Lift = +1.8%"]

for ax, df, title in zip(axes, [df_null, df_alt], titles):
    ax.axhline(alpha_line, color="#B3441E", lw=1, ls="--", label="alpha = 0.05")
    ax.plot(df["day"], df["p_fixed"],      color="#B3441E", lw=1.5, ls="--", label="Standard p-value (peeking risk)")
    ax.plot(df["day"], df["p_sequential"], color="#2E6F6E", lw=2,   label="Always-Valid p-value (mSPRT)")
    ax.fill_between(df["day"], 0, alpha_line, color="#B3441E", alpha=0.04)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Days of experiment")
    ax.set_ylabel("p-value")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=9)

plt.suptitle("Sequential Testing: Standard vs Always-Valid P-Values\n"
             "The standard p-value drops below 0.05 randomly (false positives). mSPRT stays valid at every peek.",
             fontsize=11, y=1.02)
plt.tight_layout()
plt.savefig("plots/sequential_testing.png", dpi=150, bbox_inches="tight")
plt.show()

# ═══════════════════════════════════════════════════════════════════════════════
# 2. CUPED VARIANCE REDUCTION
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("2. CUPED Variance Reduction")
print("═" * 70)

def cuped_analysis(y_control, y_treatment, x_control, x_treatment):
    """
    CUPED (Controlled-experiment Using Pre-Experiment Data).
    Adjusts outcome Y using pre-experiment covariate X to reduce variance.
    theta = Cov(Y, X) / Var(X)
    Y_adj = Y - theta * (X - E[X])
    """
    # Estimate theta (regression coefficient) from pooled data
    x_all = np.concatenate([x_control, x_treatment])
    y_all = np.concatenate([y_control, y_treatment])
    theta = np.cov(y_all, x_all)[0, 1] / np.var(x_all)

    x_mean = x_all.mean()

    y_ctrl_adj  = y_control  - theta * (x_control  - x_mean)
    y_treat_adj = y_treatment - theta * (x_treatment - x_mean)

    # Raw test
    raw_t, raw_p = stats.ttest_ind(y_control, y_treatment)

    # CUPED-adjusted test
    cup_t, cup_p = stats.ttest_ind(y_ctrl_adj, y_treat_adj)

    var_raw  = np.var(y_control)
    var_cuped = np.var(y_ctrl_adj)
    var_reduction = 1 - var_cuped / var_raw

    return {
        "theta": theta,
        "raw_var": var_raw, "cuped_var": var_cuped, "var_reduction": var_reduction,
        "raw_t": raw_t, "raw_p": raw_p,
        "cup_t": cup_t, "cup_p": cup_p,
        "raw_ci_width": 2 * 1.96 * np.sqrt(var_raw/len(y_control) + var_raw/len(y_treatment)),
        "cup_ci_width": 2 * 1.96 * np.sqrt(var_cuped/len(y_ctrl_adj) + var_cuped/len(y_treat_adj)),
    }

# Generate synthetic continuous data with CUPED structure
if HAS_GENERATOR:
    df_cont = generate_continuous_experiment(n_per_group=5000, baseline_mean=5.0, true_lift=0.25)
    ctrl  = df_cont[df_cont["variant"]=="control"]
    treat = df_cont[df_cont["variant"]=="treatment"]
    y_c, y_t = ctrl["metric_value"].values, treat["metric_value"].values
    x_c, x_t = ctrl["revenue_pre_exp"].values, treat["revenue_pre_exp"].values
else:
    rng = np.random.default_rng(0)
    n = 5000
    x_c = 5 + rng.standard_normal(n) * 2
    x_t = 5 + rng.standard_normal(n) * 2
    y_c = x_c * 0.6 + rng.standard_normal(n) * 1.6
    y_t = x_t * 0.6 + rng.standard_normal(n) * 1.6 + 0.25

cuped = cuped_analysis(y_c, y_t, x_c, x_t)

print(f"  theta (pre-exp covariate coefficient): {cuped['theta']:.4f}")
print(f"  Raw variance:     {cuped['raw_var']:.4f}")
print(f"  CUPED variance:   {cuped['cuped_var']:.4f}")
print(f"  Variance reduction: {cuped['var_reduction']*100:.1f}%")
print(f"\n  Raw test:   t={cuped['raw_t']:.4f}  p={cuped['raw_p']:.6f}  CI width=±{cuped['raw_ci_width']:.4f}")
print(f"  CUPED test: t={cuped['cup_t']:.4f}  p={cuped['cup_p']:.6f}  CI width=±{cuped['cup_ci_width']:.4f}")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. MULTIPLE-TESTING CORRECTION — Benjamini-Hochberg FDR
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("3. Multiple-Testing Correction: Benjamini-Hochberg FDR")
print("═" * 70)

def bh_fdr(p_values, alpha=0.05):
    m = len(p_values)
    idx = np.argsort(p_values)
    adj = np.empty(m)
    running_min = 1.0
    for i in range(m-1, -1, -1):
        adj_val = min(1.0, p_values[idx[i]] * m / (i+1))
        running_min = min(running_min, adj_val)
        adj[idx[i]] = running_min
    return adj

# Simulate testing 6 metrics, only 2 with true effects
np.random.seed(42)
metric_names = ["Day-7 Retention", "Day-1 Retention", "Revenue/User",
                "Session Duration", "Add-to-Cart Rate", "Refund Rate"]
true_effects = [True, True, False, False, False, False]
raw_pvals = np.array([0.003, 0.048, 0.041, 0.052, 0.037, 0.071])
adj_pvals = bh_fdr(raw_pvals)

fdr_df = pd.DataFrame({
    "Metric": metric_names,
    "True Effect": ["Yes" if t else "No (noise)" for t in true_effects],
    "Raw p-value": [f"{p:.4f}" for p in raw_pvals],
    "BH-Adjusted p": [f"{p:.4f}" for p in adj_pvals],
    "Significant (adjusted)": ["Yes" if p < 0.05 else "No" for p in adj_pvals],
})
print("\n", fdr_df.to_string(index=False))
print(f"\n  Raw: {(raw_pvals < 0.05).sum()} 'significant' metrics → {(raw_pvals < 0.05).sum() - sum(true_effects)} FALSE positives")
print(f"  FDR: {(adj_pvals < 0.05).sum()} 'significant' metrics → 0 false positives (correctly filtered)")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. SEGMENT ANALYSIS — Simpson's Paradox Detection
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("4. Segment Analysis — Simpson's Paradox Detection")
print("═" * 70)

segments = {
    "Mobile (low-conversion)":   {"n_ctrl": 1000, "n_treat": 9000, "r_ctrl": 0.05, "r_treat": 0.06},
    "Desktop (high-conversion)": {"n_ctrl": 9000, "n_treat": 1000, "r_ctrl": 0.20, "r_treat": 0.21},
}

print(f"\n  {'Segment':<28} {'Ctrl Rate':<12} {'Treat Rate':<12} {'Lift':<10} {'p-value'}")
print(f"  {'-'*70}")
for seg, d in segments.items():
    conv_c = int(d["n_ctrl"] * d["r_ctrl"])
    conv_t = int(d["n_treat"] * d["r_treat"])
    p_pool = (conv_c + conv_t) / (d["n_ctrl"] + d["n_treat"])
    se = np.sqrt(p_pool*(1-p_pool)*(1/d["n_ctrl"] + 1/d["n_treat"]))
    z = (d["r_treat"] - d["r_ctrl"]) / se if se > 0 else 0
    p = 2*(1 - stats.norm.cdf(abs(z)))
    lift = d["r_treat"] - d["r_ctrl"]
    print(f"  {seg:<28} {d['r_ctrl']*100:.1f}%{'':<6} {d['r_treat']*100:.1f}%{'':<6} {lift*100:+.1f}%{'':<4} {p:.4f}")

# Aggregate (paradox occurs here)
agg_ctrl_n = sum(d["n_ctrl"] for d in segments.values())
agg_treat_n = sum(d["n_treat"] for d in segments.values())
agg_ctrl_conv = sum(int(d["n_ctrl"]*d["r_ctrl"]) for d in segments.values())
agg_treat_conv = sum(int(d["n_treat"]*d["r_treat"]) for d in segments.values())
agg_r_ctrl = agg_ctrl_conv / agg_ctrl_n
agg_r_treat = agg_treat_conv / agg_treat_n
print(f"\n  {'AGGREGATE (Paradox!)':<28} {agg_r_ctrl*100:.1f}%{'':<6} {agg_r_treat*100:.1f}%{'':<6} {(agg_r_treat-agg_r_ctrl)*100:+.1f}%")
print(f"\n  WARNING: Treatment appears WORSE in aggregate due to unbalanced covariate (device)!")
print(f"  CORRECT conclusion: Treatment is BETTER in BOTH segments — do not reject it globally.")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. NOVELTY EFFECT CHECK — Daily Effect Trend
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("5. Novelty Effect Check — Daily Effect-Size Trend")
print("═" * 70)

# Simulate a novelty effect: strong early lift that fades after day 7
rng = np.random.default_rng(99)
days_list = list(range(1, 29))
daily_rates_ctrl  = [0.10] * 28
daily_rates_treat = [0.10 + max(0, 0.03 * np.exp(-0.15 * (d - 1))) for d in days_list]

daily_results = []
for d, rc, rt in zip(days_list, daily_rates_ctrl, daily_rates_treat):
    n_day = 300
    cc = rng.binomial(n_day, rc)
    ct = rng.binomial(n_day, rt)
    lift_d = ct/n_day - cc/n_day
    daily_results.append({"day": d, "ctrl_rate": cc/n_day, "treat_rate": ct/n_day,
                           "daily_lift": lift_d, "true_lift": rt - rc})

df_novelty = pd.DataFrame(daily_results)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df_novelty["day"], df_novelty["true_lift"] * 100, color="#2E6F6E", lw=2, label="True daily lift (% pts)")
ax.plot(df_novelty["day"], df_novelty["daily_lift"] * 100, color="#C98A2C", lw=1.5, ls="--", alpha=0.7, label="Observed daily lift (% pts)")
ax.axhline(0, color="#B3441E", lw=1, ls=":")
ax.axvline(7, color="#6B7280", lw=1, ls="--", label="Day 7 (novelty decay begins)")
ax.set_xlabel("Experiment Day")
ax.set_ylabel("Daily Lift (percentage points)")
ax.set_title("Novelty Effect Check: Effect Fades After Day 7\n"
             "Shipping based on Day 1–3 data would over-estimate the long-run benefit.", fontsize=11, fontweight="bold")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("plots/novelty_effect.png", dpi=150, bbox_inches="tight")
plt.show()

# ═══════════════════════════════════════════════════════════════════════════════
# 6. BAYESIAN BETA-BINOMIAL CROSS-CHECK
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("6. Bayesian Beta-Binomial Cross-Check")
print("═" * 70)

CONTROL_CONV = 8502;  CONTROL_N = 44700
TREAT_CONV   = 8279;  TREAT_N   = 45486

rng = np.random.default_rng(0)
samples = 20000
alpha_a, beta_a = 1 + CONTROL_CONV, 1 + CONTROL_N - CONTROL_CONV
alpha_b, beta_b = 1 + TREAT_CONV,   1 + TREAT_N   - TREAT_CONV

theta_a = rng.beta(alpha_a, beta_a, samples)
theta_b = rng.beta(alpha_b, beta_b, samples)

prob_b_better = (theta_b > theta_a).mean()
diff = theta_b - theta_a
ci95 = (np.percentile(diff, 2.5), np.percentile(diff, 97.5))
expected_loss = (theta_a - theta_b)[theta_a > theta_b].mean()

print(f"  P(Treatment > Control): {prob_b_better*100:.2f}%")
print(f"  95% Credible Interval:  [{ci95[0]*100:.4f}%, {ci95[1]*100:.4f}%]")
print(f"  Expected Loss (risk):   {expected_loss*100:.5f}%")
print(f"\n  Interpretation:")
print(f"  Only {prob_b_better*100:.1f}% probability treatment is better. With the CI spanning negative values,")
print(f"  the Bayesian analysis confirms the frequentist conclusion: do not ship gate_40.")

# Posterior distribution plot
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(diff * 100, bins=80, color="#2E6F6E", alpha=0.7, edgecolor="none", density=True)
ax.axvline(0, color="#B3441E", lw=2, ls="--", label="Null (no effect)")
ax.axvline(ci95[0]*100, color="#C98A2C", lw=1.5, ls=":", label="2.5th percentile")
ax.axvline(ci95[1]*100, color="#C98A2C", lw=1.5, ls=":", label="97.5th percentile")
ax.set_xlabel("Treatment Lift (percentage points)")
ax.set_ylabel("Posterior Density")
ax.set_title(f"Bayesian Posterior: P(Treatment > Control) = {prob_b_better*100:.1f}%", fontsize=11, fontweight="bold")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("plots/bayesian_posterior.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nAdvanced rigor analysis complete. All plots saved to plots/")
