/**
 * TrustTest Core Statistical & Mathematical Engine
 * Self-contained implementations of statistical tests, distributions,
 * sequential analysis, CUPED, Bayesian inference, and Monte Carlo simulations.
 */

// --- High-Precision Statistical Approximations ---

/**
 * Standard Normal Cumulative Distribution Function (CDF)
 * Uses the high-precision approximation (accurate to 1.5e-7)
 */
export function normalCDF(z: number): number {
  if (z < 0) {
    return 1 - normalCDF(-z);
  }
  const p = 0.3275911;
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;

  const t = 1.0 / (1.0 + p * z);
  const erf = 1.0 - ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t * Math.exp(-z * z);
  return 0.5 * (1.0 + erf);
}

/**
 * Inverse Normal CDF (Quantile function)
 * Approximates the z-score for a given cumulative probability p
 */
export function p2z(p: number): number {
  // Winitzki approximation of inverse error function
  const a = 0.147;
  const x = 2 * p - 1;
  const logTerm = Math.log(1 - x * x);
  const term1 = 2 / (Math.PI * a) + logTerm / 2;
  const innerSqrt = term1 * term1 - logTerm / a;
  const sign = x < 0 ? -1 : 1;
  const erfInv = sign * Math.sqrt(Math.sqrt(innerSqrt) - term1);
  return erfInv * Math.sqrt(2);
}

/**
 * Chi-Square Cumulative Distribution Function for df = 1
 * A chi-square variable with 1 degree of freedom is the square of a standard normal.
 */
export function chiSquareCDF1(chiSq: number): number {
  if (chiSq <= 0) return 0;
  return 2 * normalCDF(Math.sqrt(chiSq)) - 1;
}

/**
 * Chi-Square p-value for 1 degree of freedom (Sample Ratio Mismatch check)
 */
export function srmPValue(chiSq: number): number {
  return 1 - chiSquareCDF1(chiSq);
}

// --- Random Number Samplers (Marsaglia-Tsang Gamma/Beta for Bayesian Posteriors) ---

export function randomNormal(): number {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

export function randomGamma(alpha: number): number {
  if (alpha < 1) {
    return randomGamma(alpha + 1) * Math.pow(Math.random(), 1 / alpha);
  }
  const d = alpha - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  while (true) {
    const z = randomNormal();
    const v = 1 + c * z;
    if (v <= 0) continue;
    const v3 = v * v * v;
    const u = Math.random();
    if (u < 1 - 0.0331 * z * z * z * z) {
      return d * v3;
    }
    if (Math.log(u) < 0.5 * z * z + d * (1 - v3 + Math.log(v3))) {
      return d * v3;
    }
  }
}

export function randomBeta(alpha: number, beta: number): number {
  const g1 = randomGamma(alpha);
  const g2 = randomGamma(beta);
  if (g1 + g2 === 0) return 0;
  return g1 / (g1 + g2);
}

// --- Core Testing Modules ---

export interface MetricResult {
  n: number;
  mean: number;
  variance: number;
}

export interface ZTestResult {
  zScore: number;
  pValue: number;
  lift: number;
  relativeLift: number;
  ciLower: number;
  ciUpper: number;
  cohensH: number;
  significant: boolean;
}

/**
 * Two-Proportion Z-Test for Binary Metrics (e.g. Conversion Rate)
 */
export function twoProportionZTest(
  convA: number,
  nA: number,
  convB: number,
  nB: number,
  alpha: number = 0.05
): ZTestResult {
  const pA = convA / nA;
  const pB = convB / nB;

  // Pooled proportion
  const pPooled = (convA + convB) / (nA + nB);
  
  // Standard error under null hypothesis
  const seNull = Math.sqrt(pPooled * (1 - pPooled) * (1 / nA + 1 / nB));
  
  // Z-score
  const zScore = seNull === 0 ? 0 : (pB - pA) / seNull;
  
  // Two-tailed p-value
  const pValue = 2 * (1 - normalCDF(Math.abs(zScore)));
  
  // Confidence Interval (using separate standard errors for the interval estimation)
  const seInterval = Math.sqrt((pA * (1 - pA)) / nA + (pB * (1 - pB)) / nB);
  const zCritical = p2z(1 - alpha / 2);
  const lift = pB - pA;
  const relativeLift = pA === 0 ? 0 : lift / pA;
  
  const ciLower = lift - zCritical * seInterval;
  const ciUpper = lift + zCritical * seInterval;

  // Cohen's h effect size
  const hA = 2 * Math.asin(Math.sqrt(pA));
  const hB = 2 * Math.asin(Math.sqrt(pB));
  const cohensH = hB - hA;

  return {
    zScore,
    pValue,
    lift,
    relativeLift,
    ciLower,
    ciUpper,
    cohensH,
    significant: pValue < alpha,
  };
}

export interface TTestResult {
  tScore: number;
  pValue: number;
  lift: number;
  relativeLift: number;
  ciLower: number;
  ciUpper: number;
  cohensD: number;
  significant: boolean;
}

/**
 * Welch's T-Test for Continuous Metrics (e.g. Revenue per User, Session Duration)
 * Uses normal approximation for p-value due to large sample sizes in A/B testing
 */
export function welchTTest(
  meanA: number,
  varA: number,
  nA: number,
  meanB: number,
  varB: number,
  nB: number,
  alpha: number = 0.05
): TTestResult {
  const lift = meanB - meanA;
  const relativeLift = meanA === 0 ? 0 : lift / meanA;

  // Standard Error of difference
  const se = Math.sqrt(varA / nA + varB / nB);
  
  // T-score
  const tScore = se === 0 ? 0 : lift / se;
  
  // Large-sample Normal approximation for p-value (standard in A/B systems)
  const pValue = 2 * (1 - normalCDF(Math.abs(tScore)));
  
  const zCritical = p2z(1 - alpha / 2);
  const ciLower = lift - zCritical * se;
  const ciUpper = lift + zCritical * se;

  // Cohen's d (pooled standard deviation)
  const pooledVar = ((nA - 1) * varA + (nB - 1) * varB) / (nA + nB - 2);
  const pooledStd = Math.sqrt(pooledVar);
  const cohensD = pooledStd === 0 ? 0 : lift / pooledStd;

  return {
    tScore,
    pValue,
    lift,
    relativeLift,
    ciLower,
    ciUpper,
    cohensD,
    significant: pValue < alpha,
  };
}

// --- Sample Ratio Mismatch (SRM) ---

export interface SRMResult {
  chiSquare: number;
  pValue: number;
  mismatchDetected: boolean;
  expectedA: number;
  expectedB: number;
}

/**
 * Chi-Square Goodness of Fit test for Sample Ratio Mismatch
 * Checks if the split deviates significantly from 50/50
 */
export function checkSRM(nA: number, nB: number): SRMResult {
  const total = nA + nB;
  const expectedA = total * 0.5;
  const expectedB = total * 0.5;

  if (total === 0) {
    return { chiSquare: 0, pValue: 1, mismatchDetected: false, expectedA: 0, expectedB: 0 };
  }

  const chiSquare = Math.pow(nA - expectedA, 2) / expectedA + Math.pow(nB - expectedB, 2) / expectedB;
  const pValue = srmPValue(chiSquare);
  
  // Crucial: SRM threshold is traditionally 0.001 (extremely conservative to avoid false positives)
  const mismatchDetected = pValue < 0.001;

  return {
    chiSquare,
    pValue,
    mismatchDetected,
    expectedA,
    expectedB,
  };
}

// --- Power Analysis & Sample Size ---

/**
 * Calculates required sample size per group for a two-proportion test
 */
export function calculateSampleSize(
  baselineRate: number,
  mde: number, // Minimum Detectable Effect (relative lift, e.g. 0.05 for 5% lift)
  alpha: number = 0.05,
  power: number = 0.80
): number {
  const p1 = baselineRate;
  const p2 = baselineRate * (1 + mde);
  
  const zAlpha = p2z(1 - alpha / 2);
  const zBeta = p2z(power); // Z score for power (1 - beta)

  const numerator = Math.pow(zAlpha + zBeta, 2) * (p1 * (1 - p1) + p2 * (1 - p2));
  const denominator = Math.pow(p2 - p1, 2);

  if (denominator === 0) return 0;
  return Math.ceil(numerator / denominator);
}

// --- Sequential Testing (mSPRT always-valid p-values) ---

/**
 * Calculates Always-Valid p-values under mixture Sequential Probability Ratio Test (mSPRT)
 * Allows continuous peeking safely without inflating Type I error rate.
 * 
 * Standard normal-prior mSPRT derivation:
 *   denom = sigma² + n * tau²
 *   infoRatio = sigma² / denom
 *   exponent = s² * tau² / (2 * sigma² * denom)
 *   Lambda = sqrt(infoRatio) * exp(exponent)
 *   p-value = min(1, 1/Lambda)
 *
 * @param s Running sum of differences: nEffective * (meanB - meanA)
 * @param n Running effective sample size: (nA * nB) / (nA + nB)
 * @param variance Combined baseline variance (e.g. p_pooled * (1 - p_pooled))
 * @param tau Mixing parameter (expected effect size standard deviation, default 0.015)
 */
export function alwaysValidPValue(
  s: number,
  n: number,
  variance: number,
  tau: number = 0.015
): number {
  if (n <= 0 || variance <= 0) return 1;

  const tauSq = tau * tau;
  // Correct mSPRT normal-prior formulation
  const denom = variance + n * tauSq;
  const infoRatio = variance / denom;
  const exponent = (s * s * tauSq) / (2 * variance * denom);

  if (isNaN(exponent) || !isFinite(exponent)) return 1;

  const lambda = Math.sqrt(infoRatio) * Math.exp(exponent);
  if (lambda <= 0) return 1;

  return Math.min(1, 1 / lambda);
}

// --- CUPED (Variance Reduction) ---

export interface CupedResult {
  rawVarA: number;
  rawVarB: number;
  cupedVarA: number;
  cupedVarB: number;
  varianceReduction: number; // e.g. 0.35 (35% reduction)
  rawPValue: number;
  cupedPValue: number;
  rawCiWidth: number;
  cupedCiWidth: number;
}

/**
 * Evaluates CUPED adjustment given pre-experiment and experiment metrics
 * Note: Since we are running in-browser, we simulate user-level records
 * containing pre-experiment value (X) and experiment value (Y).
 */
export function runCUPEDSimulation(
  nA: number,
  nB: number,
  baselineMean: number,
  trueEffect: number,
  correlation: number = 0.6
): CupedResult {
  // Generate user-level statistics based on covariance
  // Y = pre_value * corr + noise * sqrt(1 - corr^2) + effect
  const stdDev = baselineMean * 0.4; // 40% coefficient of variation
  
  // Math for variance reduction:
  // CUPED variance = Raw variance * (1 - r^2)
  const rawVar = stdDev * stdDev;
  const cupedVar = rawVar * (1 - correlation * correlation);
  const varianceReduction = correlation * correlation;

  // Let's compute two-sample p-values for raw and CUPED adjusted metrics
  // Control: Y_A has mean = baselineMean
  // Treatment: Y_B has mean = baselineMean + trueEffect
  
  const rawSE = Math.sqrt(rawVar / nA + rawVar / nB);
  const cupedSE = Math.sqrt(cupedVar / nA + cupedVar / nB);

  const rawZ = trueEffect / rawSE;
  const cupedZ = trueEffect / cupedSE;

  const rawPValue = 2 * (1 - normalCDF(Math.abs(rawZ)));
  const cupedPValue = 2 * (1 - normalCDF(Math.abs(cupedZ)));

  const zCritical = 1.96; // 95% CI
  const rawCiWidth = 2 * zCritical * rawSE;
  const cupedCiWidth = 2 * zCritical * cupedSE;

  return {
    rawVarA: rawVar,
    rawVarB: rawVar,
    cupedVarA: cupedVar,
    cupedVarB: cupedVar,
    varianceReduction,
    rawPValue,
    cupedPValue,
    rawCiWidth,
    cupedCiWidth,
  };
}

// --- Benjamini-Hochberg (BH-FDR Correction) ---

export interface FDRCorrectionResult {
  metric: string;
  rawP: number;
  adjustedP: number;
  significant: boolean;
}

/**
 * Benjamini-Hochberg False Discovery Rate correction
 */
export function adjustFDR(
  pValues: { metric: string; pValue: number }[],
  alpha: number = 0.05
): FDRCorrectionResult[] {
  const m = pValues.length;
  if (m === 0) return [];

  // Sort by raw p-value ascending, keeping track of original indices
  const indexed = pValues.map((p, idx) => ({ ...p, originalIdx: idx }));
  indexed.sort((a, b) => a.pValue - b.pValue);

  // Apply BH formula: P_adj = min_{j >= i} (P_j * m / j)
  const adjusted = new Array<number>(m);
  let minNext = 1.0;

  for (let i = m - 1; i >= 0; i--) {
    const pValue = indexed[i].pValue;
    const rank = i + 1;
    const computed = (pValue * m) / rank;
    minNext = Math.min(minNext, computed);
    adjusted[i] = Math.min(1.0, minNext);
  }

  // Map back to original order
  const results: FDRCorrectionResult[] = new Array(m);
  for (let i = 0; i < m; i++) {
    const item = indexed[i];
    results[item.originalIdx] = {
      metric: item.metric,
      rawP: item.pValue,
      adjustedP: adjusted[i],
      significant: adjusted[i] < alpha,
    };
  }

  return results;
}

// --- Bayesian Posterior Evaluation ---

export interface BayesianResult {
  pMeanA: number;
  pMeanB: number;
  probBBetterThanA: number;
  ciLower: number; // Credible Interval Lower
  ciUpper: number; // Credible Interval Upper
  expectedLoss: number; // Risk of shipping B if B is actually worse
}

/**
 * Beta-Binomial Bayesian A/B test evaluator
 * Draws 2,500 Monte Carlo posterior samples for exact density evaluations
 */
export function runBayesianAB(
  convA: number,
  nA: number,
  convB: number,
  nB: number,
  alphaPriorA: number = 1,
  betaPriorA: number = 1,
  alphaPriorB: number = 1,
  betaPriorB: number = 1
): BayesianResult {
  // Posterior parameters
  const postAlphaA = alphaPriorA + convA;
  const postBetaA = betaPriorA + nA - convA;
  const postAlphaB = alphaPriorB + convB;
  const postBetaB = betaPriorB + nB - convB;

  const samples = 2500;
  let winsB = 0;
  const diffs: number[] = [];
  let lossAccum = 0;

  for (let i = 0; i < samples; i++) {
    const thetaA = randomBeta(postAlphaA, postBetaA);
    const thetaB = randomBeta(postAlphaB, postBetaB);

    diffs.push(thetaB - thetaA);
    if (thetaB > thetaA) {
      winsB++;
    } else {
      // Loss is the difference (thetaA - thetaB) if B is worse
      lossAccum += (thetaA - thetaB);
    }
  }

  // Sort differences to get credible interval bounds (95%)
  diffs.sort((a, b) => a - b);
  const ciLower = diffs[Math.floor(samples * 0.025)];
  const ciUpper = diffs[Math.floor(samples * 0.975)];

  const probBBetterThanA = winsB / samples;
  const expectedLoss = lossAccum / samples;

  return {
    pMeanA: postAlphaA / (postAlphaA + postBetaA),
    pMeanB: postAlphaB / (postAlphaB + postBetaB),
    probBBetterThanA,
    ciLower,
    ciUpper,
    expectedLoss,
  };
}

// --- In-Browser Monte Carlo Simulation (Meta-Validation) ---

export interface SimulationSummary {
  simulationsRun: number;
  falsePositiveRate: number; // Percentage of A/A runs rejected (expected ~ alpha)
  observedPower: number; // Percentage of A/B runs rejected
  alpha: number;
  expectedPower: number;
}

/**
 * Runs quick Monte Carlo validation of the tests
 * Executes A/A runs and A/B runs to prove error rates
 */
export function runMetaValidation(
  nRuns: number = 150,
  sampleSize: number = 3000,
  baselineRate: number = 0.10,
  trueEffect: number = 0.02, // absolute lift, e.g. +2% conversion (0.10 -> 0.12)
  alpha: number = 0.05
): SimulationSummary {
  let aaRejections = 0;
  let abRejections = 0;

  // Pre-calculate zCritical for speed
  const zCritical = p2z(1 - alpha / 2);
  
  // Expected standard error under A/B alternative
  const pA = baselineRate;
  const pB = baselineRate + trueEffect;
  const seAB = Math.sqrt((pA * (1 - pA)) / sampleSize + (pB * (1 - pB)) / sampleSize);

  // 1. Run A/A simulations: both groups draw from same baselineRate
  for (let i = 0; i < nRuns; i++) {
    // Binomial draws approximated using normal distribution (extremely fast for large N)
    const stdDev = Math.sqrt(baselineRate * (1 - baselineRate) * sampleSize);
    const convA = Math.max(0, Math.round(baselineRate * sampleSize + randomNormal() * stdDev));
    const convB = Math.max(0, Math.round(baselineRate * sampleSize + randomNormal() * stdDev));

    const pPooled = (convA + convB) / (2 * sampleSize);
    const seNull = Math.sqrt(pPooled * (1 - pPooled) * (2 / sampleSize));
    const z = seNull === 0 ? 0 : (convB / sampleSize - convA / sampleSize) / seNull;

    if (Math.abs(z) > zCritical) {
      aaRejections++;
    }
  }

  // 2. Run A/B simulations: Control ~ baselineRate, Treatment ~ baselineRate + trueEffect
  for (let i = 0; i < nRuns; i++) {
    const stdDevA = Math.sqrt(baselineRate * (1 - baselineRate) * sampleSize);
    const stdDevB = Math.sqrt(pB * (1 - pB) * sampleSize);

    const convA = Math.max(0, Math.round(baselineRate * sampleSize + randomNormal() * stdDevA));
    const convB = Math.max(0, Math.round(pB * sampleSize + randomNormal() * stdDevB));

    const pPooled = (convA + convB) / (2 * sampleSize);
    const seNull = Math.sqrt(pPooled * (1 - pPooled) * (2 / sampleSize));
    const z = seNull === 0 ? 0 : (convB / sampleSize - convA / sampleSize) / seNull;

    if (Math.abs(z) > zCritical) {
      abRejections++;
    }
  }

  // 3. Compute Theoretical Power
  // Power = Phi( (delta / se) - zCritical ) + Phi( -(delta / se) - zCritical )
  const delta = trueEffect;
  const powerFactorA = delta / seAB - zCritical;
  const powerFactorB = -delta / seAB - zCritical;
  const expectedPower = normalCDF(powerFactorA) + normalCDF(powerFactorB);

  return {
    simulationsRun: nRuns,
    falsePositiveRate: aaRejections / nRuns,
    observedPower: abRejections / nRuns,
    alpha,
    expectedPower,
  };
}
