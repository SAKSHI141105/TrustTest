import { twoProportionZTest, alwaysValidPValue } from "./statsEngine";

export interface ExperimentSummary {
  name: string;
  metricType: "binary" | "continuous";
  primaryMetricName: string;
  controlUsers: number;
  controlConversions: number;
  treatmentUsers: number;
  treatmentConversions: number;
  // For continuous
  controlMean?: number;
  controlVar?: number;
  treatmentMean?: number;
  treatmentVar?: number;
  // Guardrail Metrics
  guardrails: {
    name: string;
    controlRate: number;
    treatmentRate: number;
    pValue: number;
    status: "pass" | "warn" | "fail";
  }[];
  // Segments
  segments: {
    segmentName: string;
    controlUsers: number;
    controlRate: number;
    treatmentUsers: number;
    treatmentRate: number;
    lift: number;
    pValue: number;
  }[];
}

// 1. Cookie Cats Real Dataset Summaries
export const cookieCatsDataset: ExperimentSummary = {
  name: "Cookie Cats Gate Placement A/B Test",
  metricType: "binary",
  primaryMetricName: "Day 7 Retention",
  controlUsers: 44700, // gate_30
  controlConversions: 8502, // 19.02% conversion
  treatmentUsers: 45486, // gate_40
  treatmentConversions: 8279, // 18.20% conversion
  guardrails: [
    {
      name: "Day 1 Retention",
      controlRate: 0.4482,
      treatmentRate: 0.4422,
      pValue: 0.074,
      status: "pass",
    },
    {
      name: "Game Rounds Played (Average)",
      controlRate: 52.46,
      treatmentRate: 51.30,
      pValue: 0.37,
      status: "pass",
    },
  ],
  segments: [
    {
      segmentName: "Low Activity Players (<5 rounds)",
      controlUsers: 12410,
      controlRate: 0.021,
      treatmentUsers: 12620,
      treatmentRate: 0.019,
      lift: -0.002,
      pValue: 0.31,
    },
    {
      segmentName: "Core Gamers (5-100 rounds)",
      controlUsers: 28210,
      controlRate: 0.211,
      treatmentUsers: 28650,
      treatmentRate: 0.203,
      lift: -0.008,
      pValue: 0.024,
    },
    {
      segmentName: "Super Gamers (>100 rounds)",
      controlUsers: 4080,
      controlRate: 0.561,
      treatmentUsers: 4216,
      treatmentRate: 0.531,
      lift: -0.030,
      pValue: 0.007,
    },
  ],
};

// 2. E-commerce Checkout Flow Redesign Summary
export const checkoutFlowDataset: ExperimentSummary = {
  name: "Checkout Progress Bar Redesign",
  metricType: "binary",
  primaryMetricName: "Purchase Conversion Rate",
  controlUsers: 12050,
  controlConversions: 964, // 8.0% conversion
  treatmentUsers: 12110,
  treatmentConversions: 1066, // 8.8% conversion (statistically significant)
  guardrails: [
    {
      name: "Add-to-cart Rate",
      controlRate: 0.185,
      treatmentRate: 0.187,
      pValue: 0.68,
      status: "pass",
    },
    {
      name: "Checkout Abandonment Rate",
      controlRate: 0.568,
      treatmentRate: 0.529,
      pValue: 0.012,
      status: "pass",
    },
  ],
  segments: [
    {
      segmentName: "Mobile Safari",
      controlUsers: 6020,
      controlRate: 0.065,
      treatmentUsers: 6040,
      treatmentRate: 0.078,
      lift: 0.013,
      pValue: 0.005,
    },
    {
      segmentName: "Desktop Chrome",
      controlUsers: 4030,
      controlRate: 0.112,
      treatmentUsers: 4050,
      treatmentRate: 0.114,
      lift: 0.002,
      pValue: 0.78,
    },
    {
      segmentName: "Other / Tablet",
      controlUsers: 2000,
      controlRate: 0.060,
      treatmentUsers: 2020,
      treatmentRate: 0.066,
      lift: 0.006,
      pValue: 0.44,
    },
  ],
};

// 3. Simpson's Paradox (Broken Randomization Split Confounder Demo)
export const simpsonsParadoxDataset: ExperimentSummary = {
  name: "Ad Campaign Overlay Banner Test (Simpson's Paradox)",
  metricType: "binary",
  primaryMetricName: "Click-Through Rate",
  // Aggregated Overall: Control = 18.5%, Treatment = 7.5% -> TREATMENT LOOKS HORRIBLE
  controlUsers: 10000,
  controlConversions: 1850, // 18.5%
  treatmentUsers: 10000,
  treatmentConversions: 750, // 7.5%
  guardrails: [
    {
      name: "Bounce Rate",
      controlRate: 0.28,
      treatmentRate: 0.35,
      pValue: 0.0001,
      status: "fail", // Bounce rate increased significantly
    },
  ],
  segments: [
    {
      segmentName: "Mobile (Low-conversion platform)",
      controlUsers: 1000,
      controlRate: 0.05,
      treatmentUsers: 9000,
      treatmentRate: 0.06, // +1.0% lift inside segment
      lift: 0.01,
      pValue: 0.21,
    },
    {
      segmentName: "Desktop (High-conversion platform)",
      controlUsers: 9000,
      controlRate: 0.20,
      treatmentUsers: 1000,
      treatmentRate: 0.21, // +1.0% lift inside segment
      lift: 0.01,
      pValue: 0.48,
    },
  ],
};

// --- Daily Progress Simulator for Peeking Demonstrations ---

export interface DailyProgressPoint {
  day: number;
  usersA: number;
  usersB: number;
  convA: number;
  convB: number;
  rateA: number;
  rateB: number;
  rawPValue: number;
  seqPValue: number;
}

/**
 * Generates daily metrics accumulating over time for sequential peeking demos.
 * Under 'null' mode, the true conversion rate is the same (e.g. 10% vs 10%)
 * Under 'alternative' mode, treatment conversion is higher (e.g. 10% vs 12.5%)
 */
export function generateDailyProgress(
  mode: "null" | "alternative",
  usersPerDay: number = 250,
  baselineRate: number = 0.10,
  trueLift: number = 0.025,
  numDays: number = 30
): DailyProgressPoint[] {
  const points: DailyProgressPoint[] = [];
  
  let cumUsersA = 0;
  let cumUsersB = 0;
  let cumConvA = 0;
  let cumConvB = 0;

  const rateA = baselineRate;
  const rateB = mode === "null" ? baselineRate : baselineRate + trueLift;

  // Deterministic noise generator for repeatability in demonstration
  let seed = mode === "null" ? 42 : 108;
  const rand = () => {
    const x = Math.sin(seed++) * 10000;
    return x - Math.floor(x);
  };

  const normalRand = () => {
    let u = 0, v = 0;
    while (u === 0) u = rand();
    while (v === 0) v = rand();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  };

  for (let day = 1; day <= numDays; day++) {
    // Standard deviation for daily draws
    const stdDevA = Math.sqrt(rateA * (1 - rateA) * usersPerDay);
    const stdDevB = Math.sqrt(rateB * (1 - rateB) * usersPerDay);

    // Generate daily conversions with some random noise
    const dayConvA = Math.max(0, Math.round(rateA * usersPerDay + normalRand() * stdDevA));
    const dayConvB = Math.max(0, Math.round(rateB * usersPerDay + normalRand() * stdDevB));

    cumUsersA += usersPerDay;
    cumUsersB += usersPerDay;
    cumConvA += dayConvA;
    cumConvB += dayConvB;

    const pA = cumConvA / cumUsersA;
    const pB = cumConvB / cumUsersB;

    // Standard fixed-horizon Z-test results
    const zResult = twoProportionZTest(cumConvA, cumUsersA, cumConvB, cumUsersB);
    const rawP = zResult.pValue;

    // Sequential mSPRT results
    const nEff = (cumUsersA * cumUsersB) / (cumUsersA + cumUsersB);
    const pPooled = (cumConvA + cumConvB) / (cumUsersA + cumUsersB);
    const variance = pPooled * (1 - pPooled);
    const s_t = nEff * (pB - pA);
    const seqP = alwaysValidPValue(s_t, nEff, variance);

    points.push({
      day,
      usersA: cumUsersA,
      usersB: cumUsersB,
      convA: cumConvA,
      convB: cumConvB,
      rateA: pA,
      rateB: pB,
      rawPValue: rawP,
      seqPValue: seqP,
    });
  }

  return points;
}
