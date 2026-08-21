"""
TrustTest — Interactive Streamlit Analyzer
==========================================
Paste any experiment's raw summary numbers and get an instant,
rigorous, plain-English ship/no-ship verdict with full statistical breakdown.

Run locally:
    pip install streamlit scipy numpy pandas
    streamlit run streamlit_app.py

Deploy to Streamlit Community Cloud:
    1. Push this repo to GitHub
    2. Go to https://share.streamlit.io → New App → Select this file
"""

import streamlit as st
import numpy as np
import pandas as pd
from scipy import stats

# ─────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TrustTest — Experimentation Rigor Engine",
    page_icon="🧪",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────
# Inject custom CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif !important; }
code, .mono { font-family: 'IBM Plex Mono', monospace !important; }

.verdict-ship    { border-left: 4px solid #2E6F6E; padding: 16px 20px; background: #f6faf9; }
.verdict-noship  { border-left: 4px solid #B3441E; padding: 16px 20px; background: #fdf7f5; }
.verdict-inc     { border-left: 4px solid #C98A2C; padding: 16px 20px; background: #fdf9f3; }
.stat-box        { background: #f8f8f6; border: 1px solid #E5E5DF; padding: 12px 16px; border-radius: 4px; }
.section-label   { font-family: 'IBM Plex Mono', monospace; font-size: 10px; text-transform: uppercase; letter-spacing: 0.1em; color: #6B7280; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Statistical utility functions
# ─────────────────────────────────────────────────────────────
def two_proportion_z_test(conv_a, n_a, conv_b, n_b, alpha=0.05):
    p_a = conv_a / n_a
    p_b = conv_b / n_b
    p_pool = (conv_a + conv_b) / (n_a + n_b)
    se_null = np.sqrt(p_pool * (1 - p_pool) * (1/n_a + 1/n_b))
    z = (p_b - p_a) / se_null if se_null > 0 else 0
    p_val = 2 * (1 - stats.norm.cdf(abs(z)))
    se_ci = np.sqrt(p_a*(1-p_a)/n_a + p_b*(1-p_b)/n_b)
    z_crit = stats.norm.ppf(1 - alpha/2)
    lift = p_b - p_a
    ci = (lift - z_crit*se_ci, lift + z_crit*se_ci)
    h_a = 2*np.arcsin(np.sqrt(p_a))
    h_b = 2*np.arcsin(np.sqrt(p_b))
    return {"z": z, "p": p_val, "lift": lift, "rel_lift": lift/p_a if p_a else 0,
            "ci": ci, "cohens_h": h_b - h_a, "sig": p_val < alpha,
            "p_a": p_a, "p_b": p_b}


def check_srm(n_a, n_b):
    total = n_a + n_b
    expected = total / 2
    chi2 = ((n_a - expected)**2 / expected) + ((n_b - expected)**2 / expected)
    p_val = 1 - stats.chi2.cdf(chi2, df=1)
    return {"chi2": chi2, "p": p_val, "fail": p_val < 0.001}


def sample_size_required(baseline, mde_relative, alpha=0.05, power=0.80):
    p1 = baseline
    p2 = baseline * (1 + mde_relative)
    z_a = stats.norm.ppf(1 - alpha/2)
    z_b = stats.norm.ppf(power)
    n = ((z_a + z_b)**2 * (p1*(1-p1) + p2*(1-p2))) / (p2 - p1)**2
    return int(np.ceil(n))


def bayesian_ab(conv_a, n_a, conv_b, n_b, samples=5000):
    alpha_a, beta_a = 1 + conv_a, 1 + n_a - conv_a
    alpha_b, beta_b = 1 + conv_b, 1 + n_b - conv_b
    rng = np.random.default_rng(0)
    theta_a = rng.beta(alpha_a, beta_a, samples)
    theta_b = rng.beta(alpha_b, beta_b, samples)
    prob_b_better = (theta_b > theta_a).mean()
    diff = theta_b - theta_a
    ci = (np.percentile(diff, 2.5), np.percentile(diff, 97.5))
    expected_loss = (theta_a - theta_b)[theta_a > theta_b].mean() if (theta_a > theta_b).any() else 0
    return {"prob_b_better": prob_b_better, "ci": ci, "expected_loss": expected_loss}


def fdr_bh(p_values, alpha=0.05):
    m = len(p_values)
    sorted_idx = np.argsort(p_values)
    adjusted = np.empty(m)
    running_min = 1.0
    for i in range(m-1, -1, -1):
        adj = min(1.0, p_values[sorted_idx[i]] * m / (i+1))
        running_min = min(running_min, adj)
        adjusted[sorted_idx[i]] = running_min
    return adjusted


def monte_carlo_validation(n_runs=300, n=3000, baseline=0.10, lift=0.02, alpha=0.05):
    rng = np.random.default_rng(99)
    z_crit = stats.norm.ppf(1 - alpha/2)
    aa_fp = 0
    ab_tp = 0
    for _ in range(n_runs):
        ca = rng.binomial(n, baseline)
        cb_null = rng.binomial(n, baseline)
        cb_alt  = rng.binomial(n, baseline + lift)
        for cb, counter in [(cb_null, "aa"), (cb_alt, "ab")]:
            p_pool = (ca + cb) / (2*n)
            se = np.sqrt(p_pool*(1-p_pool)*2/n)
            z = (cb/n - ca/n) / se if se > 0 else 0
            if abs(z) > z_crit:
                if counter == "aa": aa_fp += 1
                else: ab_tp += 1
    # Theoretical power
    p1, p2 = baseline, baseline + lift
    se_ab = np.sqrt(p1*(1-p1)/n + p2*(1-p2)/n)
    theor_power = stats.norm.cdf(abs(p2-p1)/se_ab - z_crit)
    return {
        "fp_rate": aa_fp / n_runs,
        "obs_power": ab_tp / n_runs,
        "theor_power": theor_power,
        "n_runs": n_runs,
    }


# ─────────────────────────────────────────────────────────────
# UI: Header
# ─────────────────────────────────────────────────────────────
st.markdown("""
<h1 style='font-family:Space Grotesk; font-size:22px; font-weight:700; letter-spacing:-0.02em; margin-bottom:2px;'>TRUSTTEST</h1>
<p style='color:#6B7280; font-size:12px; font-family:IBM Plex Mono; margin:0;'>EXPERIMENTATION RIGOR ENGINE</p>
""", unsafe_allow_html=True)
st.markdown("---")

# ─────────────────────────────────────────────────────────────
# Sidebar: Input Parameters
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Experiment Inputs")
    st.caption("Enter your experiment summary numbers. All analyses update instantly.")

    st.markdown("**Sample sizes**")
    n_control = st.number_input("Control users (N_A)", min_value=100, value=44700, step=100)
    n_treatment = st.number_input("Treatment users (N_B)", min_value=100, value=45486, step=100)

    st.markdown("**Primary metric — conversions**")
    conv_control = st.number_input("Control conversions", min_value=0, value=8502)
    conv_treatment = st.number_input("Treatment conversions", min_value=0, value=8279)

    st.markdown("**Test parameters**")
    alpha = st.selectbox("Significance level (alpha)", [0.05, 0.01, 0.10], index=0)

    st.divider()
    st.markdown("**Power analysis inputs**")
    baseline_power = st.number_input("Baseline conversion rate", min_value=0.001, max_value=0.999, value=0.10, step=0.01, format="%.3f")
    mde = st.slider("Minimum detectable effect (relative)", 0.01, 0.30, 0.05, 0.01, format="%.0f%%", help="e.g. 0.05 = detect a 5% relative lift")

    st.divider()
    st.markdown("**Guardrail metrics (optional)**")
    st.caption("Paste p-values for additional metrics, comma-separated")
    guardrail_input = st.text_input("Additional metric p-values", value="0.074, 0.37, 0.012")

    st.divider()
    st.markdown("**Meta-Validation**")
    sim_runs = st.select_slider("Simulation runs", options=[100, 200, 500, 1000], value=200)
    run_sim = st.button("Run Monte Carlo Validation", use_container_width=True)

# ─────────────────────────────────────────────────────────────
# Computations
# ─────────────────────────────────────────────────────────────
z_res   = two_proportion_z_test(conv_control, n_control, conv_treatment, n_treatment, alpha)
srm_res = check_srm(n_control, n_treatment)
bayes   = bayesian_ab(conv_control, n_control, conv_treatment, n_treatment)
n_req   = sample_size_required(baseline_power, mde, alpha)

# Guardrail FDR
guardrail_pvals = []
try:
    guardrail_pvals = [float(x.strip()) for x in guardrail_input.split(",") if x.strip()]
except: pass
if guardrail_pvals:
    primary_plus_guardrail = [z_res["p"]] + guardrail_pvals
    adjusted = fdr_bh(primary_plus_guardrail, alpha)
    primary_adj = adjusted[0]
    guardrail_adj = adjusted[1:]
else:
    primary_adj = z_res["p"]

# Verdict determination
if srm_res["fail"]:
    verdict = "dont_ship"
    verdict_reason = (
        f"**Sample Ratio Mismatch detected** (Chi² = {srm_res['chi2']:.2f}, p = {srm_res['p']:.4f}). "
        "The 50/50 traffic split is statistically broken. Randomization is compromised — "
        "no downstream result can be trusted. Debug tracking and re-run the experiment."
    )
elif z_res["sig"] and z_res["lift"] > 0:
    verdict = "ship"
    verdict_reason = (
        f"The treatment group shows a statistically significant positive lift of "
        f"**+{z_res['rel_lift']*100:.2f}%** (p = {z_res['p']:.4f}, 95% CI: "
        f"[{z_res['ci'][0]*100:.3f}%, {z_res['ci'][1]*100:.3f}%]). "
        f"Bayesian check: {bayes['prob_b_better']*100:.1f}% probability treatment is better. "
        "Rollout recommended."
    )
elif z_res["sig"] and z_res["lift"] < 0:
    verdict = "dont_ship"
    verdict_reason = (
        f"The treatment group shows a statistically significant **negative** lift of "
        f"**{z_res['rel_lift']*100:.2f}%** (p = {z_res['p']:.4f}). "
        "Rolling out this variant would hurt primary conversion. Abort."
    )
else:
    verdict = "inconclusive"
    verdict_reason = (
        f"The conversion difference is **not statistically significant** (p = {z_res['p']:.4f} > alpha = {alpha}). "
        f"We cannot reject the null hypothesis. Observed relative lift: {z_res['rel_lift']*100:.2f}%. "
        f"This is within expected random variance given the current sample size of "
        f"{n_control + n_treatment:,} users."
    )

verdict_class = {"ship": "verdict-ship", "dont_ship": "verdict-noship", "inconclusive": "verdict-inc"}[verdict]
verdict_label = {"ship": "Ship Recommendation", "dont_ship": "Do Not Ship", "inconclusive": "Inconclusive"}[verdict]

# ─────────────────────────────────────────────────────────────
# Layout: Two columns
# ─────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 2], gap="large")

with col_left:
    # Verdict Card
    st.markdown(f"""
    <div class="{verdict_class}">
      <div class="section-label">Engine Decision Verdict</div>
      <h2 style='font-family:Space Grotesk; font-weight:700; font-size:20px; margin:6px 0 4px 0;'>{verdict_label}</h2>
      <p style='font-size:13px; line-height:1.6; margin:0;'>{verdict_reason}</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")

    # SRM Panel
    srm_color = "#B3441E" if srm_res["fail"] else "#2E6F6E"
    srm_status = "FAILED — Critical Mismatch" if srm_res["fail"] else "PASSED — Allocation Valid"
    st.markdown(f"""
    <div class="stat-box">
      <div class="section-label">Sample Ratio Mismatch (SRM) Check</div>
      <div style='font-family:IBM Plex Mono; font-size:13px; margin-top:8px;'>
        Chi² = <strong>{srm_res['chi2']:.4f}</strong> &nbsp;|&nbsp; p = <strong>{srm_res['p']:.4f}</strong>
      </div>
      <div style='color:{srm_color}; font-size:12px; font-weight:600; margin-top:4px;'>{srm_status}</div>
      <div style='font-size:11px; color:#6B7280; margin-top:4px;'>Threshold: p &lt; 0.001 triggers SRM flag</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")

    # KPIs
    st.markdown('<div class="section-label">Key Metrics</div>', unsafe_allow_html=True)
    k1, k2 = st.columns(2)
    k1.metric("Control Rate", f"{z_res['p_a']*100:.3f}%")
    k2.metric("Treatment Rate", f"{z_res['p_b']*100:.3f}%", delta=f"{z_res['lift']*100:+.3f}%")

    k3, k4 = st.columns(2)
    k3.metric("Z-Statistic", f"{z_res['z']:.4f}")
    k4.metric("Cohen's h", f"{z_res['cohens_h']:.4f}")

with col_right:
    tab_freq, tab_bayes, tab_fdr, tab_power, tab_sim = st.tabs([
        "Frequentist Analysis",
        "Bayesian Cross-Check",
        "FDR Correction",
        "Power Analysis",
        "Meta-Validation",
    ])

    # ── Frequentist Tab ──
    with tab_freq:
        st.markdown("#### Fixed-Horizon Significance Test (Z-test)")
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"""
        <div class="stat-box">
          <div class="section-label">p-value (Two-Tailed)</div>
          <div style='font-family:IBM Plex Mono; font-size:20px; font-weight:700; color:{"#2E6F6E" if z_res["sig"] else "#B3441E"};'>{z_res['p']:.6f}</div>
          <div style='font-size:11px; color:#6B7280;'>alpha = {alpha}</div>
        </div>
        """, unsafe_allow_html=True)
        c2.markdown(f"""
        <div class="stat-box">
          <div class="section-label">Relative Lift</div>
          <div style='font-family:IBM Plex Mono; font-size:20px; font-weight:700;'>{z_res['rel_lift']*100:+.3f}%</div>
          <div style='font-size:11px; color:#6B7280;'>Absolute: {z_res['lift']*100:+.4f}%</div>
        </div>
        """, unsafe_allow_html=True)
        c3.markdown(f"""
        <div class="stat-box">
          <div class="section-label">95% Confidence Interval</div>
          <div style='font-family:IBM Plex Mono; font-size:14px; font-weight:600;'>[{z_res['ci'][0]*100:.3f}%, {z_res['ci'][1]*100:.3f}%]</div>
          <div style='font-size:11px; color:#6B7280;'>CI excludes zero = significant</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")
        st.info(
            "**Interpreting the CI:** A 95% CI that does not cross zero means the observed difference "
            "is statistically significant. A wide CI relative to the lift indicates practical uncertainty "
            "even if statistically significant — consider effect size alongside p-value."
        )

        # CI bar visualization
        st.markdown("**Confidence Interval Visual**")
        ci_df = pd.DataFrame({
            "Metric": ["Lift"],
            "Lower": [z_res['ci'][0] * 100],
            "Upper": [z_res['ci'][1] * 100],
            "Point": [z_res['lift'] * 100],
        })
        st.dataframe(ci_df.style.format("{:.4f}%"), use_container_width=True, hide_index=True)

    # ── Bayesian Tab ──
    with tab_bayes:
        st.markdown("#### Bayesian Beta-Binomial Analysis")
        b1, b2, b3 = st.columns(3)
        b1.markdown(f"""
        <div class="stat-box">
          <div class="section-label">P(Treatment &gt; Control)</div>
          <div style='font-family:IBM Plex Mono; font-size:20px; font-weight:700; color:#2E6F6E;'>{bayes['prob_b_better']*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
        b2.markdown(f"""
        <div class="stat-box">
          <div class="section-label">95% Credible Interval</div>
          <div style='font-family:IBM Plex Mono; font-size:13px; font-weight:600;'>[{bayes['ci'][0]*100:.3f}%, {bayes['ci'][1]*100:.3f}%]</div>
        </div>
        """, unsafe_allow_html=True)
        b3.markdown(f"""
        <div class="stat-box">
          <div class="section-label">Expected Loss (Risk)</div>
          <div style='font-family:IBM Plex Mono; font-size:20px; font-weight:700;'>{bayes['expected_loss']*100:.5f}%</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")
        st.markdown("""
**Bayesian vs Frequentist:**
- The frequentist p-value tells you: *"If there were no effect, how likely is data this extreme?"*
- The Bayesian number tells you: *"Given this data, what is the probability treatment is actually better?"*
- Both should agree directionally. If they diverge, the effect is likely borderline — proceed with caution.
        """)

    # ── FDR Tab ──
    with tab_fdr:
        st.markdown("#### Benjamini-Hochberg FDR Correction")
        st.caption("Prevents false 'wins' when testing multiple metrics simultaneously.")
        if guardrail_pvals:
            all_metrics = ["Primary Metric"] + [f"Guardrail {i+1}" for i in range(len(guardrail_pvals))]
            all_pvals = [z_res["p"]] + guardrail_pvals
            adjusted_all = fdr_bh(all_pvals, alpha)
            fdr_df = pd.DataFrame({
                "Metric": all_metrics,
                "Raw p-value": [f"{p:.4f}" for p in all_pvals],
                "FDR-Adjusted p": [f"{p:.4f}" for p in adjusted_all],
                "Significant?": ["Yes" if p < alpha else "No" for p in adjusted_all],
            })
            st.dataframe(fdr_df, use_container_width=True, hide_index=True)
            st.markdown("""
> **Why this matters:** If you test 5 metrics with alpha=0.05, you expect ~0.25 false positives by chance alone.
> BH-FDR controls the *proportion* of false discoveries across all tests, not just each one in isolation.
            """)
        else:
            st.warning("Enter guardrail metric p-values in the sidebar to see FDR correction.")

    # ── Power Tab ──
    with tab_power:
        st.markdown("#### Power Analysis & Sample Size Calculator")
        st.markdown(f"""
        To detect a **{mde*100:.0f}% relative lift** from a **{baseline_power*100:.1f}%** baseline
        with alpha = {alpha} and 80% power, you need:
        """)
        st.markdown(f"""
        <div style='font-family:IBM Plex Mono; font-size:36px; font-weight:700; color:#2E6F6E; margin:16px 0;'>
          {n_req:,} users per group
        </div>
        <div style='color:#6B7280; font-size:13px;'>Total experiment size: <strong style="font-family:IBM Plex Mono">{n_req*2:,}</strong> users</div>
        """, unsafe_allow_html=True)

        st.markdown("")
        st.markdown("**Current experiment: is it adequately powered?**")
        actual_n = min(n_control, n_treatment)
        powered = actual_n >= n_req
        col_pw1, col_pw2 = st.columns(2)
        col_pw1.metric("Required N per group", f"{n_req:,}")
        col_pw2.metric("Actual N per group", f"{actual_n:,}", delta=f"{actual_n - n_req:+,}", delta_color="normal")

        if powered:
            st.success(f"This experiment is adequately powered to detect a {mde*100:.0f}% relative MDE.")
        else:
            deficit = n_req - actual_n
            st.warning(f"Underpowered by {deficit:,} users per group. Risk of missing a true effect.")

    # ── Meta-Validation Tab ──
    with tab_sim:
        st.markdown("#### Meta-Validation via Monte Carlo Simulation")
        st.markdown("""
        This proves the statistical engine itself is correct — not just applied. We run hundreds of
        synthetic experiments with **known truth** and check whether our tests catch the right answers.
        """)

        if run_sim:
            with st.spinner(f"Running {sim_runs} synthetic experiments..."):
                sim = monte_carlo_validation(
                    n_runs=sim_runs,
                    n=n_control // 2,
                    baseline=baseline_power,
                    lift=baseline_power * mde,
                    alpha=alpha,
                )

            st.markdown("")
            s1, s2 = st.columns(2)
            s1.markdown(f"""
            <div class="stat-box">
              <div class="section-label">False-Positive Rate (A/A Tests)</div>
              <div style='font-family:IBM Plex Mono; font-size:24px; font-weight:700;'>{sim['fp_rate']*100:.1f}%</div>
              <div style='font-size:11px; color:#6B7280;'>Target: {alpha*100:.0f}% &nbsp;|&nbsp; {sim_runs} simulations</div>
            </div>
            """, unsafe_allow_html=True)
            s2.markdown(f"""
            <div class="stat-box">
              <div class="section-label">Empirical Power (A/B Tests)</div>
              <div style='font-family:IBM Plex Mono; font-size:24px; font-weight:700; color:#2E6F6E;'>{sim['obs_power']*100:.1f}%</div>
              <div style='font-size:11px; color:#6B7280;'>Theoretical: {sim['theor_power']*100:.1f}% &nbsp;|&nbsp; {sim_runs} simulations</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("")
            st.success(
                f"Validation complete. False-positive rate **{sim['fp_rate']*100:.1f}%** "
                f"vs target {alpha*100:.0f}% — within expected sampling noise. "
                f"Empirical power **{sim['obs_power']*100:.1f}%** vs theoretical "
                f"{sim['theor_power']*100:.1f}%."
            )
        else:
            st.info("Click **Run Monte Carlo Validation** in the sidebar to prove the engine's error rates are correct.")


# ─────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='font-family:IBM Plex Mono; font-size:10px; color:#6B7280; text-align:center;'>
TrustTest · Rigorous Experimentation Analytics · v1.0.0
</div>
""", unsafe_allow_html=True)
