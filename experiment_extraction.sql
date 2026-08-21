-- =====================================================================
-- TrustTest SQL Layer: Experiment Data Extraction & Health Checks
-- Targets PostgreSQL, BigQuery, and Snowflake dialets
-- =====================================================================

-- 1. BASE ASSIGNMENT & PRIMARY METRICS EXTRACTION
-- Aggregates user assignments, conversion events, and continuous metrics (e.g. revenue)
WITH user_assignments AS (
  SELECT
    user_id,
    variant_name, -- 'control' or 'treatment'
    assigned_at,
    -- Segment covariates for Simpson's Paradox / Heterogeneous treatment effect checks
    device_category, -- 'mobile', 'desktop', 'tablet'
    country
  FROM raw_data.experiment_assignments
  WHERE experiment_id = 'checkout_redesign_v1'
),

user_activities AS (
  SELECT
    user_id,
    -- Binary conversion metric (Purchase)
    MAX(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS converted,
    -- Continuous revenue metric
    COALLESCE(SUM(revenue_amount), 0) AS revenue_per_user,
    -- Continuous engagement metric (session length)
    COALESCE(SUM(session_duration_sec), 0) AS engagement_seconds
  FROM raw_data.user_events
  WHERE event_timestamp >= '2026-07-01 00:00:00'
  GROUP BY 1
)

SELECT
  ua.user_id,
  ua.variant_name,
  ua.device_category,
  ua.country,
  COALESCE(act.converted, 0) AS converted,
  COALESCE(act.revenue_per_user, 0.0) AS revenue,
  COALESCE(act.engagement_seconds, 0) AS engagement
FROM user_assignments ua
LEFT JOIN user_activities act ON ua.user_id = act.user_id;


-- 2. DATABASE-LEVEL SAMPLE RATIO MISMATCH (SRM) HEALTH CHECK
-- Computes the Chi-Square Goodness of Fit statistic on the 50/50 assignment split.
-- If Chi-Square value is > 10.828, it represents a p-value < 0.001 (Critical SRM Violation).
WITH srm_calc AS (
  SELECT
    variant_name,
    COUNT(1) AS observed_count,
    SUM(COUNT(1)) OVER() * 0.5 AS expected_count
  FROM raw_data.experiment_assignments
  WHERE experiment_id = 'checkout_redesign_v1'
  GROUP BY 1
),

chi_square_stats AS (
  SELECT
    SUM(POWER(observed_count - expected_count, 2) / expected_count) AS chi_square_stat
  FROM srm_calc
)

SELECT
  chi_square_stat,
  CASE
    WHEN chi_square_stat >= 10.828 THEN 'FAIL: Severe Sample Ratio Mismatch (p < 0.001). Do not analyze results!'
    WHEN chi_square_stat >= 3.841 THEN 'WARNING: Moderate allocation drift detected (p < 0.05).'
    ELSE 'PASS: Randomization split is statistically balanced.'
  END AS srm_status
FROM chi_square_stats;


-- 3. DAILY PROGRESS EXTRACTION
-- Outputs metrics day-by-day to feed the mSPRT Sequential testing engine (safe peeking)
SELECT
  DATE(assigned_at) AS experiment_day,
  variant_name,
  COUNT(DISTINCT user_id) AS cumulative_users,
  SUM(converted) AS cumulative_conversions,
  SUM(revenue_per_user) AS cumulative_revenue
FROM (
  SELECT
    ua.assigned_at,
    ua.variant_name,
    ua.user_id,
    COALESCE(act.converted, 0) AS converted,
    COALESCE(act.revenue_per_user, 0) AS revenue_per_user
  FROM raw_data.experiment_assignments ua
  LEFT JOIN raw_data.user_events act ON ua.user_id = act.user_id
  WHERE ua.experiment_id = 'checkout_redesign_v1'
) sub
GROUP BY 1, 2
ORDER BY 1, 2;
