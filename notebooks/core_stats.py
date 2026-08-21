"""
TrustTest — Core Statistical Testing Notebook (Week 2)
=======================================================
This notebook covers:
  1. Fixed-horizon z-test and t-test for binary and continuous metrics
  2. Confidence intervals (manual + scipy)
  3. Effect size: Cohen's h (binary), Cohen's d (continuous)
  4. Power analysis and minimum sample size calculation
  5. SRM chi-square goodness-of-fit test (Python confirmation of SQL flag)

Dataset: Cookie Cats Mobile Game A/B Test (Kaggle)
  - Control: gate_30 (n=44,700, day7_retention)
  - Treatment: gate_40 (n=45,486, day7_retention)

Run: jupyter notebook core_stats.ipynb
"""

# ── Cell 1: Imports ──────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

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

print("Core stats notebook ready.")

# ── Cell 2: Load/Simulate Cookie Cats Data ───────────────────────────────────
# Dataset available at: https://www.kaggle.com/datasets/mursideyarkin/mobile-games-ab-testing-cookie-cats
# If you have the CSV, load with: df = pd.read_csv("data/cookie_cats.csv")
# For this notebook, we use the published summary statistics:

CONTROL_N    = 44700
CONTROL_CONV = 8502   # Day-7 retention: 19.02%
TREAT_N      = 45486
TREAT_CONV   = 8279   # Day-7 retention: 18.20%

p_control   = CONTROL_CONV / CONTROL_N
p_treatment = TREAT_CONV   / TREAT_N

print(f"Control  (gate_30): n={CONTROL_N:,}  conversions={CONTROL_CONV:,}  rate={p_control:.4f} ({p_control*100:.2f}%)")
print(f"Treatment(gate_40): n={TREAT_N:,}    conversions={TREAT_CONV:,}  rate={p_treatment:.4f} ({p_treatment*100:.2f}%)")
print(f"Absolute lift:      {(p_treatment - p_control)*100:+.4f}%")

# ── Cell 3: Two-Proportion Z-Test ────────────────────────────────────────────
alpha = 0.05

# Pooled proportion (under null hypothesis)
p_pool = (CONTROL_CONV + TREAT_CONV) / (CONTROL_N + TREAT_N)
se_null = np.sqrt(p_pool * (1 - p_pool) * (1/CONTROL_N + 1/TREAT_N))

# Z-statistic
z_stat = (p_treatment - p_control) / se_null
p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

print("\n── Fixed-Horizon Two-Proportion Z-Test ──────────────────────────────────")
print(f"  Pooled proportion:  {p_pool:.6f}")
print(f"  Standard error:     {se_null:.6f}")
print(f"  Z-statistic:        {z_stat:.4f}")
print(f"  p-value (2-tailed): {p_value:.6f}")
print(f"  Significant?        {'Yes' if p_value < alpha else 'No'} (alpha={alpha})")

# ── Cell 4: 95% Confidence Interval on the Lift ─────────────────────────────
se_ci = np.sqrt(p_control*(1-p_control)/CONTROL_N + p_treatment*(1-p_treatment)/TREAT_N)
z_crit = stats.norm.ppf(1 - alpha/2)
lift = p_treatment - p_control
ci_lower = lift - z_crit * se_ci
ci_upper = lift + z_crit * se_ci
rel_lift = lift / p_control

print("\n── Confidence Interval & Effect Size ────────────────────────────────────")
print(f"  Absolute lift:      {lift*100:+.4f}%")
print(f"  Relative lift:      {rel_lift*100:+.4f}%")
print(f"  95% CI (absolute):  [{ci_lower*100:.4f}%, {ci_upper*100:.4f}%]")
print(f"  CI excludes zero?   {'Yes (significant)' if ci_lower > 0 or ci_upper < 0 else 'No (crosses zero)'}")

# Cohen's h (for binary metrics — standardized effect size)
h_control   = 2 * np.arcsin(np.sqrt(p_control))
h_treatment = 2 * np.arcsin(np.sqrt(p_treatment))
cohens_h = h_treatment - h_control
print(f"\n  Cohen's h:          {cohens_h:.4f}")
print(f"  Interpretation:     {'Small (|h|<0.2)' if abs(cohens_h) < 0.2 else 'Medium (0.2-0.5)' if abs(cohens_h) < 0.5 else 'Large (|h|>0.5)'}")

# ── Cell 5: Confidence Interval Visualization ────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 2.5))
ax.axvline(0, color="#B3441E", lw=1.5, ls="--", label="Null (no effect)")
ax.barh([0], [ci_upper - ci_lower], left=[ci_lower * 100], height=0.3,
        color="#2E6F6E", alpha=0.3, label="95% CI")
ax.scatter([lift * 100], [0], color="#2E6F6E", s=80, zorder=5, label="Point estimate")
ax.axvline(0, color="#B3441E", lw=1.5, ls="--")
ax.set_yticks([])
ax.set_xlabel("Absolute Lift (%)", fontsize=10)
ax.set_title("Confidence Interval on Treatment Lift (Day-7 Retention)", fontsize=11, fontweight="bold")
ax.legend(fontsize=9, loc="upper right")
plt.tight_layout()
plt.savefig("plots/ci_visualization.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: plots/ci_visualization.png")

# ── Cell 6: SRM Chi-Square Test (Python confirmation) ────────────────────────
total = CONTROL_N + TREAT_N
expected = total / 2
chi2_srm = ((CONTROL_N - expected)**2 / expected) + ((TREAT_N - expected)**2 / expected)
p_srm = 1 - stats.chi2.cdf(chi2_srm, df=1)

print("\n── Sample Ratio Mismatch (SRM) Check ────────────────────────────────────")
print(f"  Observed: Control={CONTROL_N:,} | Treatment={TREAT_N:,}")
print(f"  Expected: Each should be {expected:,.0f}")
print(f"  Chi² statistic: {chi2_srm:.4f}")
print(f"  p-value:        {p_srm:.4f}")
print(f"  SRM detected?   {'YES — CRITICAL. Do not trust results.' if p_srm < 0.001 else 'No — randomization appears valid.'}")

# ── Cell 7: Power Analysis & Sample Size Calculator ──────────────────────────
def sample_size_required(baseline, mde_relative, alpha=0.05, power=0.80):
    """
    Calculate minimum sample size per group for a two-proportion z-test.
    mde_relative: Minimum Detectable Effect as relative lift (e.g., 0.05 = 5% relative lift)
    """
    p1 = baseline
    p2 = baseline * (1 + mde_relative)
    z_alpha = stats.norm.ppf(1 - alpha/2)
    z_beta  = stats.norm.ppf(power)
    n = (z_alpha + z_beta)**2 * (p1*(1-p1) + p2*(1-p2)) / (p2 - p1)**2
    return int(np.ceil(n))

baseline = 0.19  # Cookie Cats Day-7 retention baseline
print("\n── Power Analysis: Sample Size Requirements ─────────────────────────────")
print(f"  Baseline conversion rate: {baseline*100:.1f}%")
print(f"  {'MDE (relative)':<20} {'MDE (absolute)':<20} {'N per group':<15} {'Total N'}")
print(f"  {'-'*70}")
for mde in [0.01, 0.02, 0.05, 0.10, 0.20]:
    n = sample_size_required(baseline, mde)
    abs_mde = baseline * mde
    print(f"  {mde*100:>5.0f}%{'':<14} {abs_mde*100:>5.2f}%{'':<14} {n:>10,}   {n*2:>10,}")

# Cookie Cats test: is it powered?
n_actual = min(CONTROL_N, TREAT_N)
n_needed = sample_size_required(baseline, 0.05)  # Detect 5% relative lift
print(f"\n  For 5% relative MDE at 80% power: need {n_needed:,} per group")
print(f"  Actual minimum group size: {n_actual:,}")
print(f"  Status: {'ADEQUATELY POWERED' if n_actual >= n_needed else 'UNDERPOWERED'}")

# ── Cell 8: Power Curve Visualization ───────────────────────────────────────
mde_range = np.linspace(0.01, 0.30, 100)
n_required = [sample_size_required(baseline, mde) for mde in mde_range]

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(mde_range * 100, n_required, color="#2E6F6E", lw=2)
ax.axhline(n_actual, color="#C98A2C", ls="--", lw=1.5, label=f"Actual N per group ({n_actual:,})")
ax.fill_between(mde_range * 100, n_required, n_actual,
                where=[n <= n_actual for n in n_required],
                color="#2E6F6E", alpha=0.1, label="MDE detectable with current N")
ax.set_xlabel("Minimum Detectable Effect — Relative Lift (%)", fontsize=10)
ax.set_ylabel("Required N per group", fontsize=10)
ax.set_title("Required Sample Size vs Minimum Detectable Effect\n(Baseline=19%, alpha=0.05, power=80%)", fontsize=11, fontweight="bold")
ax.legend(fontsize=9)
ax.set_ylim(0, max(n_required) * 1.1)
plt.tight_layout()
plt.savefig("plots/power_curve.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: plots/power_curve.png")
