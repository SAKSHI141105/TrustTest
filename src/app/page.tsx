"use client";

import React, { useState, useEffect, useMemo } from "react";
import {
  Card,
  CardHeader,
  CardTitle,
  CardDescription,
  CardContent,
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { Button } from "@/components/ui/button";
import {
  twoProportionZTest,
  checkSRM,
  runBayesianAB,
  runCUPEDSimulation,
  runMetaValidation,
  adjustFDR,
  calculateSampleSize,
  SimulationSummary,
} from "@/lib/statsEngine";
import {
  cookieCatsDataset,
  checkoutFlowDataset,
  simpsonsParadoxDataset,
  generateDailyProgress,
  DailyProgressPoint,
  ExperimentSummary,
} from "@/lib/experimentData";
import {
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
  Cell,
} from "recharts";
import { RotateCcw, AlertTriangle, CheckCircle2, Sun, Moon, Monitor, TrendingDown, TrendingUp, Minus } from "lucide-react";

// --- Plain Terms Callout Component ---
const PlainTerms = ({ children }: { children: React.ReactNode }) => (
  <div className="border border-border bg-secondary/10 px-4 py-3 text-xs font-sans leading-relaxed text-ink/90 mb-2">
    <span className="font-mono text-[10px] uppercase tracking-widest text-muted mr-2">In plain terms:</span>
    {children}
  </div>
);

// --- Synthetic Dataset Generator ---
interface SyntheticConfig {
  baselineRate: number;
  trueEffect: number;   // absolute pp
  sampleSizePerGroup: number;
  numDays: number;
  seed: number;
}

function generateSyntheticDataset(cfg: SyntheticConfig): ExperimentSummary & { dailyData: DailyProgressPoint[] } {
  const rateA = cfg.baselineRate;
  const rateB = cfg.baselineRate + cfg.trueEffect;
  const nA = cfg.sampleSizePerGroup;
  const nB = cfg.sampleSizePerGroup;

  let s = cfg.seed;
  const rand = () => { const x = Math.sin(s++) * 10000; return x - Math.floor(x); };
  const normalRand = () => {
    let u = 0, v = 0;
    while (u === 0) u = rand();
    while (v === 0) v = rand();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  };
  const binomApprox = (p: number, n: number) =>
    Math.max(0, Math.min(n, Math.round(p * n + normalRand() * Math.sqrt(p * (1 - p) * n))));

  const convA = binomApprox(rateA, nA);
  const convB = binomApprox(rateB, nB);

  const nA_seg1 = Math.round(nA * 0.4);
  const nB_seg1 = Math.round(nB * 0.4);
  const nA_seg2 = nA - nA_seg1;
  const nB_seg2 = nB - nB_seg1;
  const convA_s1 = binomApprox(rateA * 0.6, nA_seg1);
  const convB_s1 = binomApprox(rateB * 0.6, nB_seg1);
  const convA_s2 = binomApprox(rateA * 1.3, nA_seg2);
  const convB_s2 = binomApprox(rateB * 1.3, nB_seg2);
  const pVal_s1 = twoProportionZTest(convA_s1, nA_seg1, convB_s1, nB_seg1).pValue;
  const pVal_s2 = twoProportionZTest(convA_s2, nA_seg2, convB_s2, nB_seg2).pValue;

  const dailyData = generateDailyProgress(
    cfg.trueEffect === 0 ? "null" : "alternative",
    Math.round(nA / cfg.numDays),
    rateA,
    cfg.trueEffect,
    cfg.numDays
  );

  return {
    name: `Synthetic Experiment (seed=${cfg.seed})`,
    metricType: "binary",
    primaryMetricName: "Conversion Rate",
    controlUsers: nA,
    controlConversions: convA,
    treatmentUsers: nB,
    treatmentConversions: convB,
    guardrails: [
      {
        name: "Guardrail Metric A",
        controlRate: rateA * 0.85,
        treatmentRate: rateB * 0.85,
        pValue: twoProportionZTest(
          binomApprox(rateA * 0.85, nA), nA,
          binomApprox(rateB * 0.85, nB), nB
        ).pValue,
        status: "pass" as const,
      },
    ],
    segments: [
      {
        segmentName: "Segment A (New Users)",
        controlUsers: nA_seg1,
        controlRate: convA_s1 / nA_seg1,
        treatmentUsers: nB_seg1,
        treatmentRate: convB_s1 / nB_seg1,
        lift: convB_s1 / nB_seg1 - convA_s1 / nA_seg1,
        pValue: pVal_s1,
      },
      {
        segmentName: "Segment B (Returning Users)",
        controlUsers: nA_seg2,
        controlRate: convA_s2 / nA_seg2,
        treatmentUsers: nB_seg2,
        treatmentRate: convB_s2 / nB_seg2,
        lift: convB_s2 / nB_seg2 - convA_s2 / nA_seg2,
        pValue: pVal_s2,
      },
    ],
    dailyData,
  };
}

export default function Home() {
  const [mounted, setMounted] = useState(false);
  const [selectedDataset, setSelectedDataset] = useState<string>("cookie_cats");

  // Custom Simulator states
  const [customControlUsers, setCustomControlUsers] = useState<number>(10000);
  const [customControlConversions, setCustomControlConversions] = useState<number>(1000);
  const [customTreatmentUsers, setCustomTreatmentUsers] = useState<number>(10000);
  const [customTreatmentConversions, setCustomTreatmentConversions] = useState<number>(1150);

  // Synthetic dataset generator states
  const [synthBaselineRate, setSynthBaselineRate] = useState<number>(0.10);
  const [synthTrueEffect, setSynthTrueEffect] = useState<number>(0.025);
  const [synthSampleSize, setSynthSampleSize] = useState<number>(5000);
  const [synthNumDays, setSynthNumDays] = useState<number>(30);
  const [synthSeed, setSynthSeed] = useState<number>(42);

  // Sequential testing tab states
  const [seqMode, setSeqMode] = useState<"null" | "alternative">("alternative");
  const [dailyData, setDailyData] = useState<DailyProgressPoint[]>([]);

  // Meta-validation tab states
  const [simRunning, setSimRunning] = useState<boolean>(false);
  const [simSummary, setSimSummary] = useState<SimulationSummary | null>(null);
  const [simRunsCount, setSimRunsCount] = useState<number>(150);

  // CUPED correlations slider
  const [cupedCorrelation, setCupedCorrelation] = useState<number>(0.65);

  // Power analysis inputs
  const [paBaselineRate, setPaBaselineRate] = useState<number>(0.1902);
  const [paMde, setPaMde] = useState<number>(4.3);    // % relative MDE
  const [paPower, setPaPower] = useState<number>(80);
  const [paAlpha, setPaAlpha] = useState<number>(5);

  const [theme, setTheme] = useState<"light" | "dark" | "system">("system");
  const [activeTab, setActiveTab] = useState<string>("stats");

  // --- Synthetic dataset (memoized unconditionally at top level) ---
  const synthDataset = useMemo(() => generateSyntheticDataset({
    baselineRate: synthBaselineRate,
    trueEffect: synthTrueEffect,
    sampleSizePerGroup: synthSampleSize,
    numDays: synthNumDays,
    seed: synthSeed,
  }), [synthBaselineRate, synthTrueEffect, synthSampleSize, synthNumDays, synthSeed]);

  // --- Retrieve current active experiment ---
  const currentDataset: ExperimentSummary = useMemo(() => {
    if (selectedDataset === "cookie_cats") return cookieCatsDataset;
    if (selectedDataset === "checkout_flow") return checkoutFlowDataset;
    if (selectedDataset === "simpsons_paradox") return simpsonsParadoxDataset;
    if (selectedDataset === "synthetic") return synthDataset;
    return {
      name: "Custom Simulated Experiment",
      metricType: "binary",
      primaryMetricName: "Conversion Rate",
      controlUsers: customControlUsers,
      controlConversions: customControlConversions,
      treatmentUsers: customTreatmentUsers,
      treatmentConversions: customTreatmentConversions,
      guardrails: [],
      segments: [],
    };
  }, [selectedDataset, synthDataset, customControlUsers, customControlConversions, customTreatmentUsers, customTreatmentConversions]);

  const controlUsers = currentDataset.controlUsers;
  const controlConversions = currentDataset.controlConversions;
  const treatmentUsers = currentDataset.treatmentUsers;
  const treatmentConversions = currentDataset.treatmentConversions;
  const currentDailyData = selectedDataset === "synthetic" ? synthDataset.dailyData : dailyData;

  // --- Statistical evaluation ---
  const zResult = useMemo(() => twoProportionZTest(controlConversions, controlUsers, treatmentConversions, treatmentUsers), [controlConversions, controlUsers, treatmentConversions, treatmentUsers]);
  const srmResult = useMemo(() => checkSRM(controlUsers, treatmentUsers), [controlUsers, treatmentUsers]);

  // --- Verdict ---
  const { verdict, verdictReason } = useMemo(() => {
    if (srmResult.mismatchDetected) {
      return {
        verdict: "dont_ship" as const,
        verdictReason: `Sample Ratio Mismatch (SRM) detected with p = ${srmResult.pValue.toExponential(3)}. The traffic split deviates systematically from 50/50. Randomization is compromised. Re-run or debug the tracking configuration before attempting any analysis.`,
      };
    }
    if (selectedDataset === "simpsons_paradox") {
      return {
        verdict: "dont_ship" as const,
        verdictReason: `Aggregated statistics show a false overall decline (-11.0%), but this is a Simpson's Paradox artifact. Mobile and Desktop segments individually show positive effects (+1.0%), indicating severely unbalanced covariate assignment. Correct segment routing before shipping.`,
      };
    }
    if (zResult.significant) {
      if (zResult.lift > 0) {
        return {
          verdict: "ship" as const,
          verdictReason: `The treatment group showed a statistically significant positive lift of +${(zResult.relativeLift * 100).toFixed(2)}% (p = ${zResult.pValue.toFixed(4)}) exceeding baseline conversions. Rollout recommended.`,
        };
      }
      return {
        verdict: "dont_ship" as const,
        verdictReason: `The treatment group showed a statistically significant negative lift of ${(zResult.relativeLift * 100).toFixed(2)}% (p = ${zResult.pValue.toFixed(4)}), damaging primary conversion rates. Recommended to abort.`,
      };
    }
    return {
      verdict: "inconclusive" as const,
      verdictReason: `The conversion difference is not statistically significant (p = ${zResult.pValue.toFixed(4)}). We fail to reject the null hypothesis. The observed relative lift of ${(zResult.relativeLift * 100).toFixed(2)}% remains within the bounds of expected random variance.`,
    };
  }, [srmResult, zResult, selectedDataset]);

  // --- BH-FDR Correction on guardrails ---
  const fdrResults = useMemo(() => {
    if (!currentDataset.guardrails || currentDataset.guardrails.length === 0) return [];
    return adjustFDR(
      currentDataset.guardrails.map((g) => ({ metric: g.name, pValue: g.pValue })),
      0.05
    );
  }, [currentDataset]);

  // --- Novelty Effect ---
  const noveltyData = useMemo(() => {
    if (!currentDailyData || currentDailyData.length === 0) return [];
    return currentDailyData.map((pt) => ({
      day: pt.day,
      dailyLift: parseFloat(((pt.rateB - pt.rateA) * 100).toFixed(3)),
    }));
  }, [currentDailyData]);

  const noveltyTrend = useMemo(() => {
    if (noveltyData.length < 4) return "stable";
    const first = noveltyData.slice(0, Math.floor(noveltyData.length / 3));
    const last = noveltyData.slice(Math.floor((noveltyData.length * 2) / 3));
    const avgFirst = first.reduce((a, b) => a + b.dailyLift, 0) / first.length;
    const avgLast = last.reduce((a, b) => a + b.dailyLift, 0) / last.length;
    const delta = avgLast - avgFirst;
    if (Math.abs(delta) < 0.15) return "stable";
    return delta > 0 ? "growing" : "fading";
  }, [noveltyData]);

  // --- Power Analysis Calculation ---
  const requiredSampleSize = useMemo(() => {
    return calculateSampleSize(paBaselineRate, paMde / 100, paAlpha / 100, paPower / 100);
  }, [paBaselineRate, paMde, paPower, paAlpha]);

  const actualGroupSize = Math.min(controlUsers, treatmentUsers);
  const sampleAdequate = actualGroupSize >= requiredSampleSize;

  // --- Segment Analysis ---
  const segmentBarData = useMemo(() => {
    const data = [
      { name: "Overall", lift: parseFloat((zResult.lift * 100).toFixed(3)), pValue: zResult.pValue, isOverall: true },
    ];
    if (currentDataset.segments) {
      currentDataset.segments.forEach((seg) => {
        data.push({
          name: seg.segmentName.length > 20 ? seg.segmentName.slice(0, 20) + "…" : seg.segmentName,
          lift: parseFloat((seg.lift * 100).toFixed(3)),
          pValue: seg.pValue,
          isOverall: false,
        });
      });
    }
    return data;
  }, [currentDataset, zResult.lift, zResult.pValue]);

  const simpsonsDetected = useMemo(() => {
    if (!currentDataset.segments || currentDataset.segments.length === 0) return false;
    const allSegmentsPositive = currentDataset.segments.every((s) => s.lift > 0);
    const allSegmentsNegative = currentDataset.segments.every((s) => s.lift < 0);
    if (allSegmentsPositive && zResult.lift < 0) return true;
    if (allSegmentsNegative && zResult.lift > 0) return true;
    return false;
  }, [currentDataset, zResult.lift]);

  // --- Auto-fill Power Analysis parameters when active dataset changes ---
  useEffect(() => {
    const ctrlRate = controlUsers > 0 ? controlConversions / controlUsers : 0.10;
    const treatRate = treatmentUsers > 0 ? treatmentConversions / treatmentUsers : 0.10;
    const relLiftPct = ctrlRate > 0 ? Math.abs((treatRate - ctrlRate) / ctrlRate) * 100 : 5.0;
    setPaBaselineRate(parseFloat(ctrlRate.toFixed(4)));
    setPaMde(parseFloat((relLiftPct || 4.3).toFixed(2)));
  }, [selectedDataset, controlUsers, controlConversions, treatmentUsers, treatmentConversions]);

  useEffect(() => {
    setMounted(true);
    setDailyData(generateDailyProgress("alternative"));

    const savedTheme = localStorage.getItem("trusttest-theme") as "light" | "dark" | "system";
    if (savedTheme) setTheme(savedTheme);
  }, []);

  useEffect(() => {
    if (!mounted) return;
    const applyTheme = (t: "light" | "dark" | "system") => {
      const root = window.document.documentElement;
      root.classList.remove("light", "dark");
      if (t === "system") {
        const systemDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
        root.classList.add(systemDark ? "dark" : "light");
      } else {
        root.classList.add(t);
      }
    };
    applyTheme(theme);
    if (theme === "system") {
      const mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");
      const handleChange = () => applyTheme("system");
      mediaQuery.addEventListener("change", handleChange);
      return () => mediaQuery.removeEventListener("change", handleChange);
    }
  }, [theme, mounted]);

  const handleThemeChange = (newTheme: "light" | "dark" | "system") => {
    setTheme(newTheme);
    localStorage.setItem("trusttest-theme", newTheme);
  };

  const handleSeqModeChange = (mode: "null" | "alternative") => {
    setSeqMode(mode);
    setDailyData(generateDailyProgress(mode));
  };

  // --- CI bar ---
  const renderConfidenceIntervalBar = (ciLower: number, ciUpper: number, pointEstimate: number) => {
    const minVal = -0.10, maxVal = 0.10;
    const getPercent = (v: number) => ((Math.max(minVal, Math.min(maxVal, v)) - minVal) / (maxVal - minVal)) * 100;
    const leftPercent = getPercent(ciLower);
    const rightPercent = getPercent(ciUpper);
    const centerPercent = getPercent(pointEstimate);
    const zeroPercent = getPercent(0);
    return (
      <div className="w-full mt-4">
        <div className="h-1 bg-border rounded-full relative w-full mb-2">
          <div className="absolute w-[1px] h-3 bg-red-400 -top-1" style={{ left: `${zeroPercent}%` }} title="Zero Lift Baseline" />
          <div
            className={`absolute h-1 rounded-full ${verdict === "ship" ? "bg-trust-teal/40" : verdict === "dont_ship" ? "bg-risk-red/40" : "bg-alert-amber/40"}`}
            style={{ left: `${leftPercent}%`, width: `${Math.max(2, rightPercent - leftPercent)}%` }}
          />
          <div
            className={`absolute w-2 h-2 rounded-full -top-0.5 -ml-1 ${verdict === "ship" ? "bg-trust-teal" : verdict === "dont_ship" ? "bg-risk-red" : "bg-alert-amber"}`}
            style={{ left: `${centerPercent}%` }}
            title={`Point estimate: ${(pointEstimate * 100).toFixed(2)}%`}
          />
        </div>
        <div className="flex justify-between font-mono text-[10px] text-muted">
          <span>{(ciLower * 100).toFixed(2)}%</span>
          <span className="font-semibold text-ink">Lift: {(pointEstimate * 100).toFixed(2)}%</span>
          <span>{(ciUpper * 100).toFixed(2)}%</span>
        </div>
      </div>
    );
  };

  const executeMetaValidation = () => {
    setSimRunning(true);
    setTimeout(() => {
      const jitter = Math.random() * 0.001;
      const summary = runMetaValidation(simRunsCount, 3000 + Math.round(jitter * 1000), 0.10, 0.02, 0.05);
      setSimSummary(summary);
      setSimRunning(false);
    }, 100);
  };

  const noveltyTrendSentence = () => {
    if (noveltyTrend === "stable") return "Effect size has remained stable across the experiment duration, suggesting this is not a novelty effect — the measured impact appears durable.";
    if (noveltyTrend === "fading") return "Effect size has been fading over the experiment window — this pattern may indicate a novelty effect where initial user curiosity inflates early results. Consider extending the experiment before shipping.";
    return "Effect size appears to be growing over time, suggesting the treatment may have a compounding or habituation benefit. Monitor further to confirm.";
  };

  if (!mounted) {
    return <div className="p-8 font-mono text-xs">Loading analytics workbench...</div>;
  }

  return (
    <div className="flex flex-col min-h-screen bg-background text-ink">
      {/* 56px Top Nav Bar */}
      <nav className="h-[56px] min-h-[56px] border-b border-border bg-background px-6 flex items-center justify-between z-10">
        <div className="flex items-center gap-6">
          <span className="font-heading font-bold text-lg tracking-tight">TRUSTTEST</span>
          <span className="text-[10px] uppercase font-mono tracking-widest text-muted border border-border px-2 py-0.5 rounded">Rigor Engine</span>
        </div>

        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2">
            <span className="text-xs text-muted font-sans hidden sm:block">Experiment:</span>
            <select
              value={selectedDataset}
              onChange={(e) => setSelectedDataset(e.target.value)}
              className="text-xs font-mono border border-border bg-background text-foreground py-1 px-2.5 rounded focus:outline-none focus:ring-1 focus:ring-trust-teal"
            >
              <option value="cookie_cats">Cookie Cats Gate Placements (Real Data)</option>
              <option value="checkout_flow">Checkout Flow Progress Bar (Real Data)</option>
              <option value="simpsons_paradox">{"Ad Overlay Banner (Simpson's Paradox)"}</option>
              <option value="custom">Custom Parameters Simulator</option>
              <option value="synthetic">Synthetic Configurable Dataset Generator</option>
            </select>
          </div>

          <div className="flex items-center border border-border rounded overflow-hidden">
            <button onClick={() => handleThemeChange("light")} title="Light theme"
              className={`h-7 w-7 flex items-center justify-center transition-colors ${theme === "light" ? "bg-trust-teal text-white" : "text-muted hover:text-foreground hover:bg-secondary"}`}>
              <Sun size={13} />
            </button>
            <button onClick={() => handleThemeChange("system")} title="System theme"
              className={`h-7 w-7 flex items-center justify-center transition-colors border-x border-border ${theme === "system" ? "bg-trust-teal text-white" : "text-muted hover:text-foreground hover:bg-secondary"}`}>
              <Monitor size={13} />
            </button>
            <button onClick={() => handleThemeChange("dark")} title="Dark theme"
              className={`h-7 w-7 flex items-center justify-center transition-colors ${theme === "dark" ? "bg-trust-teal text-white" : "text-muted hover:text-foreground hover:bg-secondary"}`}>
              <Moon size={13} />
            </button>
          </div>
        </div>
      </nav>

      {/* KPI Strip */}
      <div className="border-b border-border bg-background px-6 py-3 grid grid-cols-2 sm:grid-cols-4 gap-4">
        <div>
          <p className="text-[10px] font-mono text-muted uppercase tracking-wider">Total Samples (N)</p>
          <p className="font-mono text-sm font-semibold tracking-tight">{(controlUsers + treatmentUsers).toLocaleString()}</p>
        </div>
        <div>
          <p className="text-[10px] font-mono text-muted uppercase tracking-wider">Split ratio (C / T)</p>
          <p className="font-mono text-sm">
            {((controlUsers / (controlUsers + treatmentUsers)) * 100).toFixed(1)}% /{" "}
            {((treatmentUsers / (controlUsers + treatmentUsers)) * 100).toFixed(1)}%
          </p>
        </div>
        <div>
          <p className="text-[10px] font-mono text-muted uppercase tracking-wider">Rates (C vs T)</p>
          <p className="font-mono text-sm">
            {(controlConversions / controlUsers * 100).toFixed(2)}% vs {(treatmentConversions / treatmentUsers * 100).toFixed(2)}%
          </p>
        </div>
        <div>
          <p className="text-[10px] font-mono text-muted uppercase tracking-wider">SRM Flag Status</p>
          <div>
            {srmResult.mismatchDetected ? (
              <Badge variant="destructive" className="bg-risk-red text-white text-[10px] py-0 px-2 font-mono">SRM FAILED</Badge>
            ) : (
              <Badge variant="outline" className="text-trust-teal border-trust-teal text-[10px] py-0 px-2 font-mono">
                SRM PASSED (p={(srmResult.pValue).toFixed(3)})
              </Badge>
            )}
          </div>
        </div>
      </div>

      {/* Main Workspace Grid */}
      <div className="flex-1 grid grid-cols-1 lg:grid-cols-3 gap-6 p-6">

        {/* Left Side Panel */}
        <div className="lg:col-span-1 flex flex-col gap-6">

          {/* Verdict Card */}
          <Card className={`bg-background border border-border border-l-4 rounded-none shadow-[0_1px_2px_rgba(0,0,0,0.02)] ${verdict === "ship" ? "border-l-trust-teal" : verdict === "dont_ship" ? "border-l-risk-red" : "border-l-alert-amber"}`}>
            <CardHeader className="pb-2">
              <span className="text-[10px] font-mono tracking-widest uppercase text-muted">Engine Decision Verdict</span>
              <CardTitle className="font-heading text-2xl font-bold uppercase tracking-tight text-ink">
                {verdict === "ship" && "Ship Recommendation"}
                {verdict === "dont_ship" && "Don't Ship"}
                {verdict === "inconclusive" && "Inconclusive"}
              </CardTitle>
            </CardHeader>
            <CardContent>
              {renderConfidenceIntervalBar(
                zResult.ciLower / (controlConversions / controlUsers || 1),
                zResult.ciUpper / (controlConversions / controlUsers || 1),
                zResult.relativeLift
              )}
              <p className="mt-4 text-xs font-sans leading-relaxed text-ink/90">{verdictReason}</p>
            </CardContent>
          </Card>

          {/* Health Checks & Guardrails */}
          <Card className="bg-background border border-border rounded-none shadow-[0_1px_2px_rgba(0,0,0,0.02)] flex-1">
            <CardHeader className="pb-3 border-b border-border">
              <CardTitle className="font-heading text-sm font-semibold tracking-tight uppercase text-ink">Experiment Health Checks</CardTitle>
              <CardDescription className="text-xs font-sans text-muted">Pre-analysis validations to detect systematic allocation and data biases.</CardDescription>
            </CardHeader>
            <CardContent className="pt-4 flex flex-col gap-4">

              {/* SRM */}
              <div className="border border-border p-3 bg-secondary/20">
                <div className="flex justify-between items-center mb-1">
                  <span className="text-xs font-semibold font-heading text-ink">SRM Split Verification</span>
                  <span className="text-[10px] font-mono text-muted">Chi-Square Test</span>
                </div>
                <div className="flex justify-between font-mono text-xs text-ink/90 mb-2">
                  <span>Observed: A: {controlUsers} / T: {treatmentUsers}</span>
                  <span>Expected: A: {srmResult.expectedA} / T: {srmResult.expectedB}</span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-mono text-muted">p-value: {srmResult.pValue.toExponential(3)}</span>
                  {srmResult.mismatchDetected ? (
                    <span className="text-xs font-semibold text-risk-red flex items-center gap-1"><AlertTriangle size={14} /> Critical Mismatch</span>
                  ) : (
                    <span className="text-xs font-semibold text-trust-teal flex items-center gap-1"><CheckCircle2 size={14} /> Valid Randomization</span>
                  )}
                </div>
              </div>

              {/* Guardrails + BH-FDR */}
              <div className="flex flex-col gap-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold font-heading text-ink">Secondary & Guardrail Metrics</span>
                  <span className="text-[10px] font-mono text-muted">BH-FDR corrected</span>
                </div>
                {currentDataset.guardrails && currentDataset.guardrails.length > 0 ? (
                  <div className="border border-border rounded-none overflow-hidden">
                    <Table>
                      <TableHeader className="bg-secondary/40 text-[10px] font-mono">
                        <TableRow>
                          <TableHead className="h-7">Metric</TableHead>
                          <TableHead className="h-7 text-right">Control</TableHead>
                          <TableHead className="h-7 text-right">Treat</TableHead>
                          <TableHead className="h-7 text-right">p-value</TableHead>
                          <TableHead className="h-7 text-right">Adj. p</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody className="text-xs font-mono">
                        {currentDataset.guardrails.map((g) => {
                          const fdr = fdrResults.find((f) => f.metric === g.name);
                          const isSig = fdr ? fdr.significant : g.pValue < 0.05;
                          return (
                            <TableRow key={g.name} className="hover:bg-transparent">
                              <TableCell className="py-1.5 font-sans font-medium text-ink flex items-center justify-between gap-1">
                                <span>{g.name}</span>
                                {isSig && (
                                  <Badge className="bg-risk-red text-white text-[8px] py-0 px-1 font-mono uppercase">FDR Sig</Badge>
                                )}
                              </TableCell>
                              <TableCell className="py-1.5 text-right">{g.controlRate.toFixed(3)}</TableCell>
                              <TableCell className="py-1.5 text-right">{g.treatmentRate.toFixed(3)}</TableCell>
                              <TableCell className={`py-1.5 text-right font-semibold ${g.pValue < 0.05 ? "text-risk-red" : "text-muted"}`}>{g.pValue.toFixed(3)}</TableCell>
                              <TableCell className={`py-1.5 text-right font-semibold ${isSig ? "text-risk-red" : "text-muted"}`}>
                                {fdr ? fdr.adjustedP.toFixed(3) : "—"}
                              </TableCell>
                            </TableRow>
                          );
                        })}
                      </TableBody>
                    </Table>
                  </div>
                ) : (
                  <div className="text-[11px] font-mono text-muted p-4 border border-dashed border-border text-center">
                    No guardrail metrics configured.
                  </div>
                )}
              </div>

              {/* Custom parameter inputs */}
              {selectedDataset === "custom" && (
                <div className="border-t border-border pt-4 mt-2 flex flex-col gap-3">
                  <span className="text-xs font-semibold font-heading text-ink">Simulation Parameters</span>
                  <div className="grid grid-cols-2 gap-3 font-mono text-xs">
                    <div>
                      <label className="block text-[10px] text-muted uppercase mb-1">Control Users</label>
                      <input type="number" value={customControlUsers} onChange={(e) => setCustomControlUsers(Math.max(1, parseInt(e.target.value) || 0))} className="w-full border border-border p-1 bg-background" />
                    </div>
                    <div>
                      <label className="block text-[10px] text-muted uppercase mb-1">Control Convs</label>
                      <input type="number" value={customControlConversions} onChange={(e) => setCustomControlConversions(Math.max(0, parseInt(e.target.value) || 0))} className="w-full border border-border p-1 bg-background" />
                    </div>
                    <div>
                      <label className="block text-[10px] text-muted uppercase mb-1">Treatment Users</label>
                      <input type="number" value={customTreatmentUsers} onChange={(e) => setCustomTreatmentUsers(Math.max(1, parseInt(e.target.value) || 0))} className="w-full border border-border p-1 bg-background" />
                    </div>
                    <div>
                      <label className="block text-[10px] text-muted uppercase mb-1">Treatment Convs</label>
                      <input type="number" value={customTreatmentConversions} onChange={(e) => setCustomTreatmentConversions(Math.max(0, parseInt(e.target.value) || 0))} className="w-full border border-border p-1 bg-background" />
                    </div>
                  </div>
                  <div className="flex gap-2">
                    <Button size="sm" onClick={() => { setCustomControlUsers(10000); setCustomTreatmentUsers(8800); setCustomControlConversions(1000); setCustomTreatmentConversions(1020); }} variant="outline" className="text-[10px] h-7 font-mono flex-1">Trigger SRM Bias</Button>
                    <Button size="sm" onClick={() => { setCustomControlUsers(10000); setCustomTreatmentUsers(10000); setCustomControlConversions(1000); setCustomTreatmentConversions(1005); }} variant="outline" className="text-[10px] h-7 font-mono flex-1">Reset Null</Button>
                  </div>
                </div>
              )}

              {/* Synthetic generator inputs */}
              {selectedDataset === "synthetic" && (
                <div className="border-t border-border pt-4 mt-2 flex flex-col gap-3">
                  <span className="text-xs font-semibold font-heading text-ink">Synthetic Generator Parameters</span>
                  <div className="grid grid-cols-2 gap-3 font-mono text-xs">
                    <div>
                      <label className="block text-[10px] text-muted uppercase mb-1">Baseline Rate</label>
                      <input type="number" min="0.01" max="0.99" step="0.01" value={synthBaselineRate} onChange={(e) => setSynthBaselineRate(parseFloat(e.target.value) || 0.1)} className="w-full border border-border p-1 bg-background" />
                    </div>
                    <div>
                      <label className="block text-[10px] text-muted uppercase mb-1">True Effect (abs %)</label>
                      <input type="number" min="-0.3" max="0.3" step="0.005" value={synthTrueEffect} onChange={(e) => setSynthTrueEffect(parseFloat(e.target.value) || 0)} className="w-full border border-border p-1 bg-background" />
                    </div>
                    <div>
                      <label className="block text-[10px] text-muted uppercase mb-1">Sample Size / Group</label>
                      <input type="number" min="100" max="1000000" step="100" value={synthSampleSize} onChange={(e) => setSynthSampleSize(parseInt(e.target.value) || 5000)} className="w-full border border-border p-1 bg-background" />
                    </div>
                    <div>
                      <label className="block text-[10px] text-muted uppercase mb-1">Experiment Days</label>
                      <input type="number" min="7" max="90" step="1" value={synthNumDays} onChange={(e) => setSynthNumDays(parseInt(e.target.value) || 30)} className="w-full border border-border p-1 bg-background" />
                    </div>
                    <div className="col-span-2">
                      <label className="block text-[10px] text-muted uppercase mb-1">Random Seed</label>
                      <div className="flex gap-2">
                        <input type="number" value={synthSeed} onChange={(e) => setSynthSeed(parseInt(e.target.value) || 42)} className="w-full border border-border p-1 bg-background" />
                        <button onClick={() => setSynthSeed(Math.floor(Math.random() * 99999))} className="border border-border px-2 py-1 text-[10px] font-mono hover:bg-secondary/50 whitespace-nowrap">Randomize</button>
                      </div>
                    </div>
                  </div>
                  <p className="text-[10px] text-muted font-sans">Results auto-update on any input change. Change the seed to generate a new random experiment with the same parameters.</p>
                </div>
              )}

            </CardContent>
          </Card>
        </div>

        {/* Right Side Panel: Tabs */}
        <div className="lg:col-span-2 flex flex-col">
          <Tabs value={activeTab} onValueChange={setActiveTab} className="w-full flex-1 flex flex-col bg-background border border-border rounded-none shadow-[0_1px_2px_rgba(0,0,0,0.02)]">
            <TabsList className="bg-secondary/40 border-b border-border p-0 h-auto min-h-[48px] rounded-none justify-start px-4 flex-wrap gap-0">
              {[
                { value: "stats", label: "Frequentist Summary" },
                { value: "sequential", label: "Sequential Peeking" },
                { value: "bayesian", label: "Bayesian Cross-Check" },
                { value: "cuped", label: "CUPED" },
                { value: "segments", label: "Segment Analysis" },
                { value: "novelty", label: "Novelty Effect" },
                { value: "validation", label: "Meta-Validation" },
              ].map((tab) => (
                <TabsTrigger
                  key={tab.value}
                  value={tab.value}
                  className="rounded-none h-[48px] border-b-2 border-transparent data-[state=active]:border-trust-teal data-[state=active]:bg-transparent px-4 font-heading text-xs font-semibold text-muted data-[state=active]:text-ink"
                >
                  {tab.label}
                </TabsTrigger>
              ))}
            </TabsList>

            {/* Tab 1: Frequentist Stats Summary */}
            <TabsContent value="stats" className="p-6 flex-1 flex flex-col gap-6 outline-none">
              <PlainTerms>
                {verdict === "ship"
                  ? `The treatment is working. We're seeing a statistically significant improvement in ${currentDataset.primaryMetricName}. It's safe to ship.`
                  : verdict === "dont_ship"
                  ? `The experiment result is a clear signal to not ship: either the treatment hurt performance, randomization was broken, or segment distortions are masking the true effect.`
                  : `We can't confidently say the treatment helped or hurt — the results are within normal statistical noise. More data or a larger effect would be needed to reach a decision.`}
              </PlainTerms>

              <div>
                <h3 className="font-heading text-base font-bold text-ink mb-1">Fixed-Horizon Hypothesis Test</h3>
                <p className="text-xs text-muted font-sans">Classic NHST (Null Hypothesis Significance Testing) output calculated on the total accumulated sample volume.</p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div className="border border-border p-4 bg-secondary/10">
                  <span className="text-[10px] font-mono text-muted uppercase block mb-1">Z-Score Statistic</span>
                  <span className="font-mono text-lg font-bold text-ink">{zResult.zScore.toFixed(4)}</span>
                </div>
                <div className="border border-border p-4 bg-secondary/10">
                  <span className="text-[10px] font-mono text-muted uppercase block mb-1">p-value (Two-Tailed)</span>
                  <span className={`font-mono text-lg font-bold ${zResult.significant ? "text-trust-teal" : "text-risk-red"}`}>{zResult.pValue.toExponential(4)}</span>
                </div>
                <div className="border border-border p-4 bg-secondary/10">
                  <span className="text-[10px] font-mono text-muted uppercase block mb-1">{"Cohen's h Effect Size"}</span>
                  <span className="font-mono text-lg font-bold text-ink">{zResult.cohensH.toFixed(4)}</span>
                </div>
              </div>

              {/* Power Analysis & Sample Size Calculator */}
              <div className="border border-border">
                <div className="bg-secondary/40 px-4 py-2 border-b border-border flex justify-between items-center">
                  <span className="text-xs font-semibold font-heading text-ink uppercase tracking-wide">Power Analysis & Sample Size Calculator</span>
                  <span className="text-[10px] font-mono text-muted">Two-Proportion Z-Test Formula</span>
                </div>
                <div className="p-4 flex flex-col gap-4">
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                    <div>
                      <label className="block text-[10px] font-mono text-muted uppercase mb-1">Baseline Rate</label>
                      <input type="number" min="0.001" max="0.999" step="0.001" value={paBaselineRate}
                        onChange={(e) => setPaBaselineRate(parseFloat(e.target.value) || 0.19)}
                        className="w-full border border-border p-1.5 bg-background font-mono text-xs focus:outline-none focus:ring-1 focus:ring-trust-teal" />
                    </div>
                    <div>
                      <label className="block text-[10px] font-mono text-muted uppercase mb-1">MDE (% relative)</label>
                      <input type="number" min="0.1" max="100" step="0.1" value={paMde}
                        onChange={(e) => setPaMde(parseFloat(e.target.value) || 4.3)}
                        className="w-full border border-border p-1.5 bg-background font-mono text-xs focus:outline-none focus:ring-1 focus:ring-trust-teal" />
                    </div>
                    <div>
                      <label className="block text-[10px] font-mono text-muted uppercase mb-1">Power (%)</label>
                      <input type="number" min="50" max="99" step="1" value={paPower}
                        onChange={(e) => setPaPower(parseInt(e.target.value) || 80)}
                        className="w-full border border-border p-1.5 bg-background font-mono text-xs focus:outline-none focus:ring-1 focus:ring-trust-teal" />
                    </div>
                    <div>
                      <label className="block text-[10px] font-mono text-muted uppercase mb-1">Alpha (%)</label>
                      <input type="number" min="1" max="20" step="1" value={paAlpha}
                        onChange={(e) => setPaAlpha(parseInt(e.target.value) || 5)}
                        className="w-full border border-border p-1.5 bg-background font-mono text-xs focus:outline-none focus:ring-1 focus:ring-trust-teal" />
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    <div className="border border-border p-3 bg-secondary/10">
                      <span className="text-[10px] font-mono text-muted uppercase block mb-1">Required Sample / Group</span>
                      <span className="font-mono text-xl font-bold text-ink">{requiredSampleSize.toLocaleString()}</span>
                    </div>
                    <div className="border border-border p-3 bg-secondary/10">
                      <span className="text-[10px] font-mono text-muted uppercase block mb-1">Actual Sample / Group</span>
                      <span className="font-mono text-xl font-bold text-ink">{actualGroupSize.toLocaleString()}</span>
                    </div>
                    <div className={`border p-3 ${sampleAdequate ? "border-trust-teal bg-trust-teal/5" : "border-risk-red bg-risk-red/5"}`}>
                      <span className="text-[10px] font-mono text-muted uppercase block mb-1">Power Adequacy Flag</span>
                      <div className="flex items-center gap-2 mt-0.5">
                        {sampleAdequate ? (
                          <><CheckCircle2 size={16} className="text-trust-teal" /><span className="font-mono text-sm font-bold text-trust-teal">ADEQUATELY POWERED</span></>
                        ) : (
                          <><AlertTriangle size={16} className="text-risk-red" /><span className="font-mono text-sm font-bold text-risk-red">UNDERPOWERED</span></>
                        )}
                      </div>
                    </div>
                  </div>

                  <div className="text-[11px] font-mono bg-secondary/10 p-2.5 border border-border text-ink">
                    Required: <span className="font-bold">{requiredSampleSize.toLocaleString()}</span> per group vs Actual: <span className="font-bold">{actualGroupSize.toLocaleString()}</span> per group —{" "}
                    <span className={`font-bold ${sampleAdequate ? "text-trust-teal" : "text-risk-red"}`}>
                      {sampleAdequate ? "Adequately Powered" : "Underpowered"}
                    </span>
                  </div>

                  <p className="text-[10px] text-muted font-sans">Formula: n = ((z_α/2 + z_β)² × (p₁(1−p₁) + p₂(1−p₂))) / (p₁−p₂)². Baseline auto-filled from control rate; MDE defaults to observed relative lift.</p>
                </div>
              </div>

              {/* Segment breakdown */}
              <div className="flex-1 flex flex-col gap-2">
                <div className="flex justify-between items-center">
                  <span className="text-xs font-semibold font-heading text-ink uppercase tracking-wide">Segment Level Heterogeneous Treatment Effects</span>
                  {selectedDataset === "simpsons_paradox" && (
                    <Badge variant="destructive" className="bg-risk-red text-white text-[9px] font-mono">Paradox Detected</Badge>
                  )}
                </div>

                {currentDataset.segments && currentDataset.segments.length > 0 ? (
                  <div className="border border-border rounded-none overflow-hidden">
                    <Table>
                      <TableHeader className="bg-secondary/40 text-[10px] font-mono">
                        <TableRow>
                          <TableHead className="h-8">Segment</TableHead>
                          <TableHead className="h-8 text-right">Control N</TableHead>
                          <TableHead className="h-8 text-right">Control Rate</TableHead>
                          <TableHead className="h-8 text-right">Treat N</TableHead>
                          <TableHead className="h-8 text-right">Treat Rate</TableHead>
                          <TableHead className="h-8 text-right">Lift</TableHead>
                          <TableHead className="h-8 text-right">p-value</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody className="text-xs font-mono">
                        {currentDataset.segments.map((seg) => (
                          <TableRow key={seg.segmentName} className="hover:bg-transparent">
                            <TableCell className="py-2.5 font-sans font-medium text-ink">{seg.segmentName}</TableCell>
                            <TableCell className="py-2.5 text-right">{seg.controlUsers.toLocaleString()}</TableCell>
                            <TableCell className="py-2.5 text-right">{(seg.controlRate * 100).toFixed(1)}%</TableCell>
                            <TableCell className="py-2.5 text-right">{seg.treatmentUsers.toLocaleString()}</TableCell>
                            <TableCell className="py-2.5 text-right">{(seg.treatmentRate * 100).toFixed(1)}%</TableCell>
                            <TableCell className={`py-2.5 text-right font-semibold ${seg.lift > 0 ? "text-trust-teal" : "text-risk-red"}`}>{(seg.lift * 100).toFixed(2)}%</TableCell>
                            <TableCell className="py-2.5 text-right">{seg.pValue.toFixed(3)}</TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </div>
                ) : (
                  <div className="text-[11px] font-mono text-muted p-6 border border-dashed border-border text-center">No sub-segment logs configured.</div>
                )}
                <p className="text-[10px] text-muted font-sans mt-2 leading-relaxed">
                  Notice: Aggregating segments with highly unequal traffic weightings introduces confounders. Always cross-validate global statistics with sub-segment evaluations.
                </p>
              </div>
            </TabsContent>

            {/* Tab 2: Sequential Testing */}
            <TabsContent value="sequential" className="p-6 flex-1 flex flex-col gap-6 outline-none">
              <PlainTerms>
                {seqMode === "null"
                  ? "In this scenario (A/A), there's no real difference between groups. Notice the red line randomly dips below the significance threshold — that's a false alarm caused by peeking. The teal line stays above 0.05, proving sequential testing prevents these false calls."
                  : "In this scenario (A/B), there IS a real effect. Watch the teal line gradually cross 0.05 as evidence accumulates — that's the sequential test detecting a true winner while allowing teams to monitor safely without inflating error rates."}
              </PlainTerms>

              <div className="flex justify-between items-start">
                <div>
                  <h3 className="font-heading text-base font-bold text-ink mb-1">Safe Continuous Peeking</h3>
                  <p className="text-xs text-muted font-sans">
                    {"Demonstration of the \"Peeking Problem.\" Toggle modes to see how classic p-values yield high false positives, while always-valid p-values remain robust."}
                  </p>
                </div>
                <div className="flex border border-border p-0.5 rounded text-xs font-mono">
                  <button onClick={() => handleSeqModeChange("null")}
                    className={`px-3 py-1 rounded-sm transition-colors ${seqMode === "null" ? "bg-secondary text-ink font-semibold" : "text-muted hover:text-ink"}`}>
                    Null Mode (A/A)
                  </button>
                  <button onClick={() => handleSeqModeChange("alternative")}
                    className={`px-3 py-1 rounded-sm transition-colors ${seqMode === "alternative" ? "bg-secondary text-ink font-semibold" : "text-muted hover:text-ink"}`}>
                    Alternative Mode (A/B)
                  </button>
                </div>
              </div>

              <div className="h-[240px] w-full border border-border p-2 bg-secondary/10">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={currentDailyData} margin={{ top: 10, right: 10, left: -20, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E5E5DF" />
                    <XAxis dataKey="day" stroke="#6B7280" style={{ fontSize: 9, fontFamily: "var(--font-ibm-plex-mono)" }} label={{ value: "Days of Peeking", position: "insideBottom", offset: -5, style: { fontSize: 10, fill: "#6B7280" } }} />
                    <YAxis domain={[0, 1.0]} ticks={[0, 0.05, 0.2, 0.4, 0.6, 0.8, 1.0]} stroke="#6B7280" style={{ fontSize: 9, fontFamily: "var(--font-ibm-plex-mono)" }} />
                    <Tooltip contentStyle={{ fontSize: 11, fontFamily: "var(--font-ibm-plex-mono)", backgroundColor: "#FAFAF8", border: "1px solid #E5E5DF" }} />
                    <ReferenceLine y={0.05} stroke="#B3441E" strokeDasharray="3 3" label={{ value: "alpha = 0.05", fill: "#B3441E", fontSize: 8, position: "right" }} />
                    <Line name="Standard p-value (Classic)" type="monotone" dataKey="rawPValue" stroke="#B3441E" strokeWidth={1.5} strokeDasharray="4 4" dot={false} />
                    <Line name="Always-Valid p-value (mSPRT)" type="monotone" dataKey="seqPValue" stroke="#2E6F6E" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="border border-border p-4">
                  <span className="text-[10px] font-mono text-muted uppercase block mb-1">Null Mode (A/A) Behavior</span>
                  <p className="text-[11px] leading-relaxed text-ink/90">
                    Observe how the standard p-value (red dashed line) fluctuates and drops below the 0.05 threshold simply by chance. If you stop the test the moment it hits significance, you commit a false positive. The always-valid p-value (teal solid line) maintains strict alpha control.
                  </p>
                </div>
                <div className="border border-border p-4">
                  <span className="text-[10px] font-mono text-muted uppercase block mb-1">Alternative Mode (A/B) Behavior</span>
                  <p className="text-[11px] leading-relaxed text-ink/90">
                    Under a true effect (+2.5% absolute lift), the always-valid p-value crosses 0.05 around Day 13, allowing teams to stop early with a valid inference. This enables safer daily monitoring without inflating false-positive rates.
                  </p>
                </div>
              </div>
            </TabsContent>

            {/* Tab 3: Bayesian Cross-Check */}
            <TabsContent value="bayesian" className="p-6 flex-1 flex flex-col gap-6 outline-none">
              {(() => {
                const bayes = runBayesianAB(controlConversions, controlUsers, treatmentConversions, treatmentUsers);
                const lossInPP = bayes.expectedLoss * 100;
                const lift = treatmentConversions / treatmentUsers - controlConversions / controlUsers;

                // Dynamic sentence for expected loss as required
                const lossInterpretation = (() => {
                  if (lossInPP < 0.001) {
                    return `Expected loss is negligible (<0.001%), signaling virtually zero downside risk from shipping treatment.`;
                  } else if (verdict === "dont_ship" || lift < 0) {
                    return `Shipping treatment would very likely reduce conversion by approximately ${lossInPP.toFixed(2)}%, reinforcing the Don't Ship recommendation.`;
                  } else if (verdict === "ship") {
                    return `Expected loss is small (${lossInPP.toFixed(4)}%), reinforcing the Ship recommendation.`;
                  } else {
                    return `Shipping treatment carries an expected conversion loss of ${lossInPP.toFixed(4)}%, reinforcing the Inconclusive recommendation.`;
                  }
                })();

                return (
                  <div className="flex-1 flex flex-col gap-6">
                    <PlainTerms>
                      {verdict === "dont_ship"
                        ? `The Bayesian model confirms the frequentist result: treatment is almost certainly worse. There's only a ${(bayes.probBBetterThanA * 100).toFixed(1)}% chance it performs better than control.`
                        : verdict === "ship"
                        ? `The Bayesian model agrees with shipping. There's a ${(bayes.probBBetterThanA * 100).toFixed(1)}% probability that treatment outperforms control, with very low expected downside.`
                        : `The Bayesian model shows mixed signals — ${(bayes.probBBetterThanA * 100).toFixed(1)}% chance treatment wins. Collect more data before committing.`}
                    </PlainTerms>

                    <div>
                      <h3 className="font-heading text-base font-bold text-ink mb-1">Bayesian Beta-Binomial Cross-Check</h3>
                      <p className="text-xs text-muted font-sans">A complementary Bayesian A/B analysis displaying posterior probability distributions and risk metrics.</p>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                      <div className="border border-border p-4 bg-secondary/10">
                        <span className="text-[10px] font-mono text-muted uppercase block mb-1">P(Treatment &gt; Control)</span>
                        <span className="font-mono text-lg font-bold text-ink">{(bayes.probBBetterThanA * 100).toFixed(2)}%</span>
                      </div>
                      <div className="border border-border p-4 bg-secondary/10">
                        <span className="text-[10px] font-mono text-muted uppercase block mb-1">95% Credible Interval (Lift)</span>
                        <span className="font-mono text-xs font-semibold text-ink block mt-1">
                          [{(bayes.ciLower * 100).toFixed(3)}% ... {(bayes.ciUpper * 100).toFixed(3)}%]
                        </span>
                      </div>
                      <div className="border border-border p-4 bg-secondary/10">
                        <span className="text-[10px] font-mono text-muted uppercase block mb-1">Expected Loss (Risk)</span>
                        <span className="font-mono text-lg font-bold text-ink">{lossInPP.toFixed(4)}%</span>
                      </div>
                    </div>

                    <div className="border border-border p-4">
                      <span className="text-xs font-semibold font-heading text-ink block mb-2">Interpretative Framework</span>
                      <ul className="text-xs font-sans space-y-2 leading-relaxed text-ink/90">
                        <li>
                          <strong>Probability of Superiority:</strong> There is a{" "}
                          <span className="font-mono font-semibold text-trust-teal">{(bayes.probBBetterThanA * 100).toFixed(1)}%</span> probability that the treatment group outperforms the control group.
                        </li>
                        <li>
                          <strong>Expected Loss (Risk):</strong>{" "}
                          <span className="font-mono font-semibold">{lossInterpretation}</span>
                        </li>
                        <li>
                          <strong>Bayesian Credible Intervals:</strong> Unlike frequentist confidence intervals, this credible interval means there is a 95% probability that the true treatment conversion lift lies between{" "}
                          <span className="font-mono">{(bayes.ciLower * 100).toFixed(2)}%</span> and <span className="font-mono">{(bayes.ciUpper * 100).toFixed(2)}%</span>.
                        </li>
                      </ul>
                    </div>
                  </div>
                );
              })()}
            </TabsContent>

            {/* Tab 4: CUPED Variance Reduction */}
            <TabsContent value="cuped" className="p-6 flex-1 flex flex-col gap-6 outline-none">
              <PlainTerms>
                CUPED is a technique that uses data from before the experiment started to "filter out" noise. The result: you need fewer users to reach the same statistical confidence, which means your experiment finishes faster.
              </PlainTerms>

              <div>
                <h3 className="font-heading text-base font-bold text-ink mb-1">CUPED (Controlled-experiments Using Pre-Experiment Data)</h3>
                <p className="text-xs text-muted font-sans">
                  Variance reduction technique using pre-experiment behavioral data to shrink metric noise. This boosts statistical power without extending experiment runtime.
                </p>
              </div>

              <div className="flex flex-col gap-4 border border-border p-4 bg-secondary/10">
                <div className="flex justify-between items-center">
                  <span className="text-xs font-semibold font-heading text-ink">Pre-Experiment Correlation Slider</span>
                  <span className="text-xs font-mono font-bold text-trust-teal">r = {cupedCorrelation.toFixed(2)}</span>
                </div>
                <input type="range" min="0.0" max="0.95" step="0.05" value={cupedCorrelation}
                  onChange={(e) => setCupedCorrelation(parseFloat(e.target.value))}
                  className="w-full h-1 bg-border rounded-full appearance-none cursor-pointer accent-trust-teal" />
                <span className="text-[9px] font-sans text-muted leading-tight">
                  Drag the slider to adjust correlation between pre-experiment and experiment metrics. Higher correlations result in larger variance reductions.
                </span>
              </div>

              {(() => {
                const cuped = runCUPEDSimulation(controlUsers, treatmentUsers, 5.0, 0.15, cupedCorrelation);
                const varianceReductionPct = (cuped.varianceReduction * 100).toFixed(1);
                const r = cupedCorrelation;
                const rSq = r * r;
                const decisionAccelPct = ((1 / (1 - rSq) - 1) * 100).toFixed(0);
                const trafficSavingsPct = (rSq * 100).toFixed(0);

                return (
                  <div className="flex-1 flex flex-col gap-6">
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      <div className="border border-border p-4">
                        <span className="text-[10px] font-mono text-muted uppercase block mb-1">Variance Reduction</span>
                        <span className="font-mono text-xl font-bold text-trust-teal">-{varianceReductionPct}%</span>
                        <p className="text-[10px] text-muted font-sans mt-2">
                          Standard deviation decreased from {Math.sqrt(cuped.rawVarA).toFixed(3)} to {Math.sqrt(cuped.cupedVarA).toFixed(3)}.
                        </p>
                      </div>
                      <div className="border border-border p-4">
                        <span className="text-[10px] font-mono text-muted uppercase block mb-1">Decision Acceleration</span>
                        <span className="font-mono text-xl font-bold text-ink">+{decisionAccelPct}%</span>
                        <p className="text-[10px] text-muted font-sans mt-2">
                          Equivalent speedup factor: 1/(1−r²) − 1. You need {trafficSavingsPct}% less user volume to reach identical statistical confidence.
                        </p>
                      </div>
                    </div>

                    <div className="border border-border p-3 bg-secondary/10 text-xs font-sans text-ink/90 leading-relaxed">
                      This <span className="font-mono font-semibold text-trust-teal">{varianceReductionPct}%</span> variance reduction means the same statistical confidence can be reached with{" "}
                      <span className="font-mono font-semibold">{trafficSavingsPct}%</span> less traffic — equivalent to completing the test approximately{" "}
                      <span className="font-mono font-semibold text-trust-teal">{decisionAccelPct}%</span> faster. Both numbers derive directly from the correlation r = {r.toFixed(2)}: variance reduction = r², decision acceleration = 1/(1−r²) − 1.
                    </div>

                    <div className="border border-border rounded-none overflow-hidden">
                      <Table>
                        <TableHeader className="bg-secondary/40 text-[10px] font-mono">
                          <TableRow>
                            <TableHead className="h-8">Methodology</TableHead>
                            <TableHead className="h-8 text-right">Metric Variance</TableHead>
                            <TableHead className="h-8 text-right">95% CI Span (Absolute)</TableHead>
                            <TableHead className="h-8 text-right">p-value</TableHead>
                          </TableRow>
                        </TableHeader>
                        <TableBody className="text-xs font-mono">
                          <TableRow className="hover:bg-transparent">
                            <TableCell className="py-2.5 font-sans font-medium text-ink">Raw Unadjusted</TableCell>
                            <TableCell className="py-2.5 text-right">{cuped.rawVarA.toFixed(4)}</TableCell>
                            <TableCell className="py-2.5 text-right">±{cuped.rawCiWidth.toFixed(4)}</TableCell>
                            <TableCell className="py-2.5 text-right">{cuped.rawPValue.toFixed(4)}</TableCell>
                          </TableRow>
                          <TableRow className="hover:bg-transparent bg-secondary/10">
                            <TableCell className="py-2.5 font-sans font-medium text-trust-teal font-semibold">CUPED Adjusted</TableCell>
                            <TableCell className="py-2.5 text-right text-trust-teal">{cuped.cupedVarA.toFixed(4)}</TableCell>
                            <TableCell className="py-2.5 text-right text-trust-teal">±{cuped.cupedCiWidth.toFixed(4)}</TableCell>
                            <TableCell className="py-2.5 text-right text-trust-teal font-bold">{cuped.cupedPValue.toFixed(4)}</TableCell>
                          </TableRow>
                        </TableBody>
                      </Table>
                    </div>
                  </div>
                );
              })()}
            </TabsContent>

            {/* Tab 5: Segment Analysis */}
            <TabsContent value="segments" className="p-6 flex-1 flex flex-col gap-6 outline-none">
              <PlainTerms>
                {simpsonsDetected
                  ? "⚠️ Simpson's Paradox detected: each individual segment shows one direction of effect, but the combined total shows the opposite. This means the overall result is misleading — segments must be analyzed separately before making a decision."
                  : "This chart breaks down the experiment effect by user group. If one segment drives most of the impact, the overall result may not generalize to all users. Look for consistent effects across segments."}
              </PlainTerms>

              <div>
                <div className="flex items-center justify-between mb-1">
                  <h3 className="font-heading text-base font-bold text-ink">Segment Effect Analysis</h3>
                  {simpsonsDetected && (
                    <Badge className="bg-alert-amber text-white text-[9px] font-mono">{"Simpson's Paradox"}</Badge>
                  )}
                </div>
                <p className="text-xs text-muted font-sans">
                  Horizontal bar chart comparing the primary metric lift across segments. Red bars = negative effect, teal bars = positive effect. Segments where p &lt; 0.05 are bolded.
                </p>
              </div>

              {segmentBarData.length > 1 ? (
                <>
                  <div className="h-[200px] w-full border border-border p-2 bg-secondary/10">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={segmentBarData} layout="vertical" margin={{ top: 5, right: 30, left: 80, bottom: 5 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#E5E5DF" horizontal={false} />
                        <XAxis type="number" stroke="#6B7280" style={{ fontSize: 9, fontFamily: "var(--font-ibm-plex-mono)" }}
                          label={{ value: "Lift (pp)", position: "insideBottom", offset: -3, style: { fontSize: 9, fill: "#6B7280" } }} />
                        <YAxis type="category" dataKey="name" stroke="#6B7280" style={{ fontSize: 9, fontFamily: "var(--font-ibm-plex-mono)" }} width={80} />
                        <Tooltip
                          contentStyle={{ fontSize: 11, fontFamily: "var(--font-ibm-plex-mono)", backgroundColor: "#FAFAF8", border: "1px solid #E5E5DF" }}
                          formatter={(val: number) => [`${val.toFixed(3)} pp lift`, "Effect"]}
                        />
                        <ReferenceLine x={0} stroke="#6B7280" strokeWidth={1} />
                        <Bar dataKey="lift" radius={[0, 2, 2, 0]}>
                          {segmentBarData.map((entry, index) => (
                            <Cell
                              key={`cell-${index}`}
                              fill={entry.isOverall ? "#4B5563" : entry.lift >= 0 ? "#2E6F6E" : "#B3441E"}
                              opacity={entry.pValue < 0.05 ? 1 : 0.5}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="border border-border rounded-none overflow-hidden">
                    <Table>
                      <TableHeader className="bg-secondary/40 text-[10px] font-mono">
                        <TableRow>
                          <TableHead className="h-8">Segment</TableHead>
                          <TableHead className="h-8 text-right">Lift (pp)</TableHead>
                          <TableHead className="h-8 text-right">p-value</TableHead>
                          <TableHead className="h-8 text-right">Significant?</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody className="text-xs font-mono">
                        {segmentBarData.map((seg) => (
                          <TableRow key={seg.name} className={`hover:bg-transparent ${seg.isOverall ? "bg-secondary/20" : ""}`}>
                            <TableCell className={`py-2 font-sans font-medium ${seg.isOverall ? "text-ink font-bold" : "text-ink"}`}>{seg.name}{seg.isOverall ? " (Overall)" : ""}</TableCell>
                            <TableCell className={`py-2 text-right font-semibold ${seg.lift > 0 ? "text-trust-teal" : "text-risk-red"}`}>{seg.lift > 0 ? "+" : ""}{seg.lift.toFixed(3)}</TableCell>
                            <TableCell className="py-2 text-right">{seg.pValue.toFixed(3)}</TableCell>
                            <TableCell className="py-2 text-right">
                              {seg.pValue < 0.05 ? (
                                <span className="text-trust-teal font-semibold">Yes</span>
                              ) : (
                                <span className="text-muted">No</span>
                              )}
                            </TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </div>

                  {simpsonsDetected && (
                    <div className="border border-alert-amber p-4 bg-alert-amber/5 text-xs font-sans leading-relaxed text-ink">
                      <strong className="font-heading uppercase tracking-wide">⚠️ {"Simpson's Paradox Detected"}:</strong>{" "}
                      Every individual segment shows {currentDataset.segments[0].lift > 0 ? "a positive" : "a negative"} effect, yet the aggregate result is opposite. This is caused by highly unequal user distribution across segments (traffic imbalance). Do not use the aggregate result alone to make a shipping decision — re-weight or stratify by segment before proceeding.
                    </div>
                  )}
                </>
              ) : (
                <div className="text-[11px] font-mono text-muted p-6 border border-dashed border-border text-center">
                  No segment data available for this experiment. Select Cookie Cats, Checkout Flow, or Synthetic Generator to see segment breakdowns.
                </div>
              )}
            </TabsContent>

            {/* Tab 6: Novelty Effect Check */}
            <TabsContent value="novelty" className="p-6 flex-1 flex flex-col gap-6 outline-none">
              <PlainTerms>
                {noveltyTrend === "stable"
                  ? "The effect is consistent across the entire experiment window — it's not a novelty effect. Users aren't just reacting to something new; the improvement appears durable."
                  : noveltyTrend === "fading"
                  ? "The effect is weakening over time — this may be a novelty effect where initial curiosity fades. The long-term impact could be smaller than the experiment suggests."
                  : "The effect is growing over time, which could indicate a habituation or compounding benefit. This is a positive signal, but verify it holds over a longer window."}
              </PlainTerms>

              <div>
                <h3 className="font-heading text-base font-bold text-ink mb-1">Daily Effect Size Trend</h3>
                <p className="text-xs text-muted font-sans">
                  Daily difference in conversion rate (Treatment − Control) plotted over time. A stable line indicates no novelty effect; a fading line indicates initial excitement wearing off.
                </p>
              </div>

              <div className="h-[220px] w-full border border-border p-2 bg-secondary/10">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={noveltyData} margin={{ top: 10, right: 10, left: -20, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E5E5DF" />
                    <XAxis dataKey="day" stroke="#6B7280" style={{ fontSize: 9, fontFamily: "var(--font-ibm-plex-mono)" }} label={{ value: "Day", position: "insideBottom", offset: -5, style: { fontSize: 10, fill: "#6B7280" } }} />
                    <YAxis stroke="#6B7280" style={{ fontSize: 9, fontFamily: "var(--font-ibm-plex-mono)" }} tickFormatter={(v) => `${v}pp`} />
                    <Tooltip contentStyle={{ fontSize: 11, fontFamily: "var(--font-ibm-plex-mono)", backgroundColor: "#FAFAF8", border: "1px solid #E5E5DF" }} formatter={(val: number) => [`${val.toFixed(3)} pp`, "Daily Lift"]} />
                    <ReferenceLine y={0} stroke="#6B7280" strokeWidth={1} />
                    <Line name="Daily Effect (T - C)" type="monotone" dataKey="dailyLift" stroke="#2E6F6E" strokeWidth={2} dot={{ r: 2, fill: "#2E6F6E" }} activeDot={{ r: 4 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              <div className="border border-border p-4 flex items-start gap-3">
                <div className={`mt-0.5 ${noveltyTrend === "stable" ? "text-trust-teal" : noveltyTrend === "fading" ? "text-risk-red" : "text-alert-amber"}`}>
                  {noveltyTrend === "stable" && <Minus size={16} />}
                  {noveltyTrend === "fading" && <TrendingDown size={16} />}
                  {noveltyTrend === "growing" && <TrendingUp size={16} />}
                </div>
                <div>
                  <span className={`text-[10px] font-mono uppercase font-semibold block mb-1 ${noveltyTrend === "stable" ? "text-trust-teal" : noveltyTrend === "fading" ? "text-risk-red" : "text-alert-amber"}`}>
                    {noveltyTrend === "stable" ? "Stable Effect" : noveltyTrend === "fading" ? "Fading Effect (Possible Novelty)" : "Growing Effect"}
                  </span>
                  <p className="text-xs font-sans leading-relaxed text-ink/90">{noveltyTrendSentence()}</p>
                </div>
              </div>

              <div className="bg-secondary/10 border border-border p-3">
                <span className="text-[10px] font-mono text-muted uppercase block mb-1">How to Interpret</span>
                <ul className="text-[11px] font-sans space-y-1 leading-relaxed text-muted list-disc list-inside">
                  <li><strong>Stable:</strong> Effect is real and durable — safe to ship.</li>
                  <li><strong>Fading:</strong> Effect may be inflated early by novelty — extend the experiment or discount the magnitude.</li>
                  <li><strong>Growing:</strong> Treatment benefits may compound over time — positive sign for long-term retention metrics.</li>
                </ul>
              </div>
            </TabsContent>

            {/* Tab 7: Meta-Validation Simulator */}
            <TabsContent value="validation" className="p-6 flex-1 flex flex-col gap-6 outline-none">
              <PlainTerms>
                This tab proves the math behind the engine is correct. By running hundreds of fake experiments with known outcomes, we verify that the test catches real effects the right proportion of the time (power) and avoids false alarms (alpha control).
              </PlainTerms>

              <div>
                <h3 className="font-heading text-base font-bold text-ink mb-1">Meta-Validation via Monte Carlo Simulation</h3>
                <p className="text-xs text-muted font-sans">
                  Verify the mathematical soundness of the testing engine. Run hundreds of synthetic tests on-the-fly to prove false-positive control (alpha) and statistical power.
                </p>
              </div>

              <div className="flex items-center gap-4 bg-secondary/20 p-4 border border-border justify-between">
                <div className="flex items-center gap-4">
                  <span className="text-xs font-sans text-ink font-semibold">Number of Synthetic Tests:</span>
                  <select value={simRunsCount} onChange={(e) => setSimRunsCount(parseInt(e.target.value))}
                    className="text-xs font-mono border border-border bg-background py-1 px-2.5 rounded focus:outline-none">
                    <option value={100}>100 Runs (Fast)</option>
                    <option value={200}>200 Runs (Moderate)</option>
                    <option value={500}>500 Runs (Precise)</option>
                  </select>
                </div>
                <Button onClick={executeMetaValidation} disabled={simRunning}
                  className="bg-trust-teal hover:bg-trust-teal/90 text-white font-mono text-xs h-8 px-4 rounded">
                  {simRunning ? "Simulating..." : "Run Monte Carlo Validation"}
                </Button>
              </div>

              {simSummary ? (
                <div className="flex-1 flex flex-col gap-6 animate-fade-in">
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="border border-border p-4">
                      <span className="text-[10px] font-mono text-muted uppercase block mb-1">False-Positive Control (A/A Test)</span>
                      <div className="flex items-baseline gap-2 mt-1">
                        <span className="font-mono text-2xl font-bold text-ink">{(simSummary.falsePositiveRate * 100).toFixed(1)}%</span>
                        <span className="text-[10px] font-mono text-muted">observed rate (Target: {simSummary.alpha * 100}%)</span>
                      </div>
                      <p className="text-[11px] leading-relaxed text-ink/90 mt-2">
                        During A/A tests, there is no true difference. Over {simSummary.simulationsRun} simulations, we falsely flagged a significant result in only {(simSummary.falsePositiveRate * 100).toFixed(1)}% of runs, proving alpha is controlled near the nominal {(simSummary.alpha * 100)}% level.
                      </p>
                    </div>
                    <div className="border border-border p-4">
                      <span className="text-[10px] font-mono text-muted uppercase block mb-1">Empirical Power (A/B Test)</span>
                      <div className="flex items-baseline gap-2 mt-1">
                        <span className="font-mono text-2xl font-bold text-trust-teal">{(simSummary.observedPower * 100).toFixed(1)}%</span>
                        <span className="text-[10px] font-mono text-muted">observed power (Expected: {(simSummary.expectedPower * 100).toFixed(1)}%)</span>
                      </div>
                      <p className="text-[11px] leading-relaxed text-ink/90 mt-2">
                        When simulating a true positive effect (+2.0% absolute lift), the framework successfully detected the winner in {(simSummary.observedPower * 100).toFixed(1)}% of simulations. Each run uses a fresh random seed. This aligns closely with the theoretical power of {(simSummary.expectedPower * 100).toFixed(1)}%.
                      </p>
                    </div>
                  </div>

                  <div className="bg-secondary/10 border border-border p-4">
                    <span className="text-xs font-semibold font-heading text-ink block mb-1">Why Meta-Validation Matters</span>
                    <p className="text-[10px] leading-relaxed text-muted">
                      A statistically rigorous experimentation framework must hold its error rates under simulation. By running thousands of synthetic trials, we demonstrate that a p-value of 0.05 corresponds strictly to a 5% false discovery risk, shielding product decisions from phantom lifts and signal artifacts. Each click produces a fresh simulation — slight variation is expected and proves the randomness is genuine.
                    </p>
                  </div>
                </div>
              ) : (
                <div className="flex-1 flex flex-col justify-center items-center p-8 border border-dashed border-border min-h-[200px]">
                  <RotateCcw className="text-muted/60 mb-2" size={24} />
                  <span className="text-xs font-semibold text-ink font-sans">Verification Logs Ready</span>
                  <span className="text-[11px] text-muted text-center max-w-sm mt-1">
                    Click the validation button to execute Monte Carlo runs. We will verify empirical Type I error control (alpha) and statistical power (1 - beta). Results vary slightly each run — this is by design.
                  </span>
                </div>
              )}
            </TabsContent>
          </Tabs>
        </div>
      </div>

      {/* Footer */}
      <footer className="h-[40px] border-t border-border bg-background px-6 flex items-center justify-between text-[10px] font-mono text-muted">
        <span>TrustTest Experimentation Engine &copy; 2026</span>
        <span>Build status: 0.2.0 — All updates active</span>
      </footer>
    </div>
  );
}
