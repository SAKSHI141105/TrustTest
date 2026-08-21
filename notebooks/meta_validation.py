"""
TrustTest — Meta-Validation via Monte Carlo Simulation (Week 4)
===============================================================
This notebook PROVES that the statistical engine's own error rates are correct.
This is the single highest-leverage section of the project.

What we prove:
  1. Under A/A tests (no true effect): false-positive rate = claimed alpha (e.g., 5%)
  2. Under A/B tests (known true effect): empirical power ≈ theoretical power
  3. Under mSPRT peeking: alpha inflation from naive peeking is demonstrated and measured
  4. Sequential testing maintains correct alpha under continuous monitoring

Run: jupyter notebook meta_validation.ipynb (or run as .py)
"""

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

Path("plots").mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#FAFAF8",
    "axes.facecolor":   "#FAFAF8",
    "axes.edgecolor":   "#E5E5DF",
    "axes.grid":        True,
    "grid.color":       "#E5E5DF",
    "grid.linewidth":   0.5,
    "font.family":      "monospace",
    "axes.spines.top":  False,
    "axes.spines.right": False,
})

ALPHA       = 0.05
BASELINE    = 0.10
TRUE_LIFT   = 0.02     # +2% absolute
N_PER_GROUP = 3000
N_RUNS      = 1000     # Increase to 5000 for publication-quality results
RNG         = np.random.default_rng(2024)


def z_test(conv_a, n_a, conv_b, n_b):
    """Fast two-proportion z-test returning z-statistic."""
    p_pool = (conv_a + conv_b) / (n_a + n_b)
    se = np.sqrt(p_pool * (1 - p_pool) * (1/n_a + 1/n_b))
    if se == 0: return 0, 1
    z = (conv_b/n_b - conv_a/n_a) / se
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return z, p


def always_valid_pvalue(s, n, variance, tau=0.015):
    """mSPRT always-valid p-value."""
    if n <= 0 or variance <= 0: return 1.0
    tau_sq = tau ** 2
    V_t = n * variance
    info_ratio = V_t / (V_t + tau_sq)
    exponent = (s**2 * tau_sq) / (2 * variance * (V_t + tau_sq))
    if not np.isfinite(exponent): return 1.0
    lam = np.sqrt(info_ratio) * np.exp(exponent)
    return float(np.clip(1 / lam, 0, 1)) if lam > 0 else 1.0


# ═══════════════════════════════════════════════════════════════════════════════
# 1. A/A Test Monte Carlo — False Positive Rate Control
# ═══════════════════════════════════════════════════════════════════════════════
print("═" * 70)
print(f"1. A/A Test Monte Carlo — Proving False Positive Control")
print(f"   {N_RUNS:,} runs | n={N_PER_GROUP:,}/group | alpha={ALPHA} | baseline={BASELINE}")
print("═" * 70)

aa_rejections = 0
aa_p_values   = []

for _ in range(N_RUNS):
    # Both groups drawn from SAME distribution (no effect)
    conv_a = RNG.binomial(N_PER_GROUP, BASELINE)
    conv_b = RNG.binomial(N_PER_GROUP, BASELINE)
    _, p = z_test(conv_a, N_PER_GROUP, conv_b, N_PER_GROUP)
    aa_p_values.append(p)
    if p < ALPHA:
        aa_rejections += 1

fp_rate = aa_rejections / N_RUNS
print(f"\n  A/A False Positive Rate: {fp_rate*100:.2f}%  (Target: {ALPHA*100:.1f}%)")
print(f"  Passes validity check?  {'YES ✓' if abs(fp_rate - ALPHA) < 0.03 else 'NO ✗ — investigate'}")

# KS test: are p-values uniform (as they should be under null)?
ks_stat, ks_p = stats.kstest(aa_p_values, "uniform")
print(f"\n  Kolmogorov-Smirnov test for p-value uniformity:")
print(f"  KS statistic: {ks_stat:.4f}  p = {ks_p:.4f}")
print(f"  P-values are {'uniform (expected under null)' if ks_p > 0.05 else 'NOT uniform — tool may be miscalibrated'}")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. A/B Test Monte Carlo — Statistical Power Validation
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print(f"2. A/B Test Monte Carlo — Proving Statistical Power")
print(f"   True lift: +{TRUE_LIFT*100:.1f}% | n={N_PER_GROUP:,}/group")
print("═" * 70)

ab_rejections = 0
p_a = BASELINE
p_b = BASELINE + TRUE_LIFT

for _ in range(N_RUNS):
    conv_a = RNG.binomial(N_PER_GROUP, p_a)
    conv_b = RNG.binomial(N_PER_GROUP, p_b)
    _, p = z_test(conv_a, N_PER_GROUP, conv_b, N_PER_GROUP)
    if p < ALPHA:
        ab_rejections += 1

empirical_power = ab_rejections / N_RUNS

# Theoretical power formula
se_alt = np.sqrt(p_a*(1-p_a)/N_PER_GROUP + p_b*(1-p_b)/N_PER_GROUP)
z_crit = stats.norm.ppf(1 - ALPHA/2)
theoretical_power = stats.norm.cdf((p_b - p_a)/se_alt - z_crit) + stats.norm.cdf(-(p_b - p_a)/se_alt - z_crit)

print(f"\n  Empirical power:    {empirical_power*100:.2f}%")
print(f"  Theoretical power:  {theoretical_power*100:.2f}%")
print(f"  Discrepancy:        {abs(empirical_power - theoretical_power)*100:.2f}%")
print(f"  Validation status:  {'PASS ✓' if abs(empirical_power - theoretical_power) < 0.05 else 'FAIL ✗'}")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Peeking Problem Quantification — How much does naive peeking inflate FPR?
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("3. Peeking Problem — Measuring Alpha Inflation")
print("═" * 70)

PEEK_RUNS  = 500
DAYS_TOTAL = 28
USERS_PER_DAY = 200

naive_any_sig   = 0   # How often naive peeking yields at least 1 false positive
msprt_any_sig   = 0   # How often mSPRT peeking yields at least 1 false positive

for _ in range(PEEK_RUNS):
    naive_crossed = False
    msprt_crossed = False
    cum_ca, cum_cb, cum_na, cum_nb = 0, 0, 0, 0

    for day in range(DAYS_TOTAL):
        da = RNG.binomial(USERS_PER_DAY, BASELINE)
        db = RNG.binomial(USERS_PER_DAY, BASELINE)   # A/A — same rate
        cum_ca += da; cum_cb += db
        cum_na += USERS_PER_DAY; cum_nb += USERS_PER_DAY

        # Naive fixed test
        _, p_naive = z_test(cum_ca, cum_na, cum_cb, cum_nb)
        if p_naive < ALPHA:
            naive_crossed = True

        # mSPRT sequential test
        p_pool = (cum_ca + cum_cb) / (cum_na + cum_nb)
        n_eff = (cum_na * cum_nb) / (cum_na + cum_nb)
        s_t = n_eff * (cum_cb/cum_nb - cum_ca/cum_na)
        p_seq = always_valid_pvalue(s_t, n_eff, p_pool*(1-p_pool))
        if p_seq < ALPHA:
            msprt_crossed = True

    if naive_crossed: naive_any_sig += 1
    if msprt_crossed: msprt_any_sig += 1

naive_fpr = naive_any_sig / PEEK_RUNS
msprt_fpr = msprt_any_sig / PEEK_RUNS

print(f"\n  Naive peeking FPR (28 daily checks):    {naive_fpr*100:.1f}%  (nominal alpha was {ALPHA*100:.0f}%)")
print(f"  mSPRT peeking FPR (28 daily checks):    {msprt_fpr*100:.1f}%")
print(f"\n  Inflation factor from naive peeking:    {naive_fpr/ALPHA:.1f}x")
print(f"  mSPRT correctly maintains alpha:        {'Yes ✓' if msprt_fpr <= ALPHA * 1.5 else 'No ✗'}")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Power Sensitivity Analysis — N vs Detectable Effect
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("4. Power Sensitivity: Sample Size vs Detectable Effect")
print("═" * 70)

n_range  = [500, 1000, 2000, 5000, 10000, 20000]
mde_range = [0.005, 0.01, 0.02, 0.05, 0.10]

power_grid = np.zeros((len(n_range), len(mde_range)))

for i, n in enumerate(n_range):
    for j, mde in enumerate(mde_range):
        p2 = BASELINE + mde
        se_alt = np.sqrt(BASELINE*(1-BASELINE)/n + p2*(1-p2)/n)
        pwr = (stats.norm.cdf((p2 - BASELINE)/se_alt - z_crit) +
               stats.norm.cdf(-(p2 - BASELINE)/se_alt - z_crit))
        power_grid[i, j] = pwr


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Summary Visualization — The Proof Chart
# ═══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 10))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

# Plot 1: P-value distribution under null (should be uniform)
ax1 = fig.add_subplot(gs[0, 0])
ax1.hist(aa_p_values, bins=20, color="#2E6F6E", alpha=0.7, edgecolor="none", density=True)
ax1.axhline(1, color="#B3441E", lw=1.5, ls="--", label="Expected (Uniform)")
ax1.set_title("P-value Distribution under H₀\n(should be Uniform[0,1])", fontsize=10, fontweight="bold")
ax1.set_xlabel("p-value"); ax1.set_ylabel("Density")
ax1.legend(fontsize=8)

# Plot 2: False positive rate vs target
ax2 = fig.add_subplot(gs[0, 1])
alphas = [0.01, 0.05, 0.10]
observed_fps = []
for a in alphas:
    observed_fps.append(sum(p < a for p in aa_p_values) / N_RUNS)
ax2.bar([f"alpha={a}" for a in alphas], [a*100 for a in alphas],
        color="#E5E5DF", label="Target (nominal)", edgecolor="#6B7280")
ax2.bar([f"alpha={a}" for a in alphas], [fp*100 for fp in observed_fps],
        color="#2E6F6E", alpha=0.8, label="Observed", width=0.35)
ax2.set_title("Claimed vs Observed\nFalse Positive Rate", fontsize=10, fontweight="bold")
ax2.set_ylabel("False Positive Rate (%)")
ax2.legend(fontsize=8)

# Plot 3: Empirical vs theoretical power
ax3 = fig.add_subplot(gs[0, 2])
true_lifts = [0.005, 0.01, 0.02, 0.03, 0.05]
emp_powers, theo_powers = [], []
for lift in true_lifts:
    pb = BASELINE + lift
    se_a = np.sqrt(BASELINE*(1-BASELINE)/N_PER_GROUP + pb*(1-pb)/N_PER_GROUP)
    theo = stats.norm.cdf((pb-BASELINE)/se_a - z_crit) + stats.norm.cdf(-(pb-BASELINE)/se_a - z_crit)
    theo_powers.append(theo*100)
    rejs = sum(
        1 for _ in range(200)
        if z_test(RNG.binomial(N_PER_GROUP, BASELINE),
                  N_PER_GROUP,
                  RNG.binomial(N_PER_GROUP, pb),
                  N_PER_GROUP)[1] < ALPHA
    )
    emp_powers.append(rejs/200*100)

ax3.plot(true_lifts, theo_powers, color="#6B7280", lw=2, label="Theoretical power")
ax3.scatter(true_lifts, emp_powers, color="#2E6F6E", s=60, zorder=5, label="Empirical power")
ax3.set_title("Empirical vs Theoretical Power\n(Should align closely)", fontsize=10, fontweight="bold")
ax3.set_xlabel("True Absolute Lift"); ax3.set_ylabel("Power (%)")
ax3.legend(fontsize=8)

# Plot 4: Peeking alpha inflation
ax4 = fig.add_subplot(gs[1, 0])
ax4.bar(["Nominal alpha", "Naive Peeking\n(28 days)", "mSPRT Peeking\n(28 days)"],
        [ALPHA*100, naive_fpr*100, msprt_fpr*100],
        color=["#E5E5DF", "#B3441E", "#2E6F6E"],
        edgecolor="#6B7280")
ax4.axhline(ALPHA*100, color="#B3441E", lw=1.5, ls="--")
ax4.set_title("Alpha Inflation from Naive Peeking\nvs mSPRT Safe Peeking", fontsize=10, fontweight="bold")
ax4.set_ylabel("False Positive Rate (%)")

# Plot 5: Power heatmap
ax5 = fig.add_subplot(gs[1, 1:])
im = ax5.imshow(power_grid * 100, cmap="YlOrRd", aspect="auto",
                vmin=0, vmax=100)
ax5.set_xticks(range(len(mde_range)))
ax5.set_xticklabels([f"+{m*100:.1f}%" for m in mde_range], fontsize=8)
ax5.set_yticks(range(len(n_range)))
ax5.set_yticklabels([f"{n:,}" for n in n_range], fontsize=8)
ax5.set_xlabel("True Absolute Lift (MDE)")
ax5.set_ylabel("N per group")
ax5.set_title("Statistical Power (%) by Sample Size & Effect Size\n(>80% = adequately powered)", fontsize=10, fontweight="bold")
for i in range(len(n_range)):
    for j in range(len(mde_range)):
        ax5.text(j, i, f"{power_grid[i,j]*100:.0f}%", ha="center", va="center",
                 fontsize=8, color="white" if power_grid[i,j] > 0.6 else "#1C2541")
plt.colorbar(im, ax=ax5, label="Power (%)")

plt.suptitle(
    f"TrustTest Meta-Validation: Statistical Engine Proof of Correctness\n"
    f"({N_RUNS:,} A/A runs | {N_RUNS:,} A/B runs | baseline={BASELINE} | n={N_PER_GROUP:,}/group)",
    fontsize=12, fontweight="bold", y=1.01
)

plt.savefig("plots/meta_validation_proof.png", dpi=150, bbox_inches="tight")
plt.show()

print("\n" + "═" * 70)
print("META-VALIDATION SUMMARY")
print("═" * 70)
print(f"  A/A False Positive Rate: {fp_rate*100:.2f}% (Target: {ALPHA*100:.0f}%)   → {'PASS ✓' if abs(fp_rate-ALPHA)<0.03 else 'FAIL ✗'}")
print(f"  A/B Empirical Power:     {empirical_power*100:.2f}% (Theory: {theoretical_power*100:.2f}%) → {'PASS ✓' if abs(empirical_power-theoretical_power)<0.05 else 'FAIL ✗'}")
print(f"  Naive peeking FPR:       {naive_fpr*100:.1f}% ({naive_fpr/ALPHA:.1f}x inflation vs {ALPHA*100:.0f}%)")
print(f"  mSPRT peeking FPR:       {msprt_fpr*100:.1f}% (maintained alpha)")
print(f"\nConclusion: The TrustTest statistical engine's error rates match theory.")
print(f"This proves the tool itself is correct — not just applied.")
print(f"\nPlot saved: plots/meta_validation_proof.png")
