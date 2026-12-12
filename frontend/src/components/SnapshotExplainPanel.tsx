import { useState } from "react"
import {
  Brain,
  Clock,
  Eye,
  Image as ImageIcon,
  Minus,
  SlidersHorizontal,
  TrendingDown,
  TrendingUp,
} from "lucide-react"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Slider } from "@/components/ui/slider"
import { Switch } from "@/components/ui/switch"
import {
  classPlainText,
  formatTimestamp,
  isHoldSignal,
  shortClassText,
} from "@/lib/formatters"
import type { PredictResponse } from "@/types/prediction"

interface SnapshotExplainPanelProps {
  data: PredictResponse | null
  useFilter: boolean
  onUseFilterChange: (checked: boolean) => void
  confThreshold: number
  onConfThresholdChange: (value: number) => void
}

export function SnapshotExplainPanel({
  data,
  useFilter,
  onUseFilterChange,
  confThreshold,
  onConfThresholdChange,
}: SnapshotExplainPanelProps) {
  const [showRawInput, setShowRawInput] = useState(false)

  const pred = data?.prediction
  const exp = data?.explanation
  const chartSrc = showRawInput
    ? data?.chart_image
    : data?.chart_image_light || data?.chart_image
  const camSrc = showRawInput
    ? data?.gradcam_image
    : data?.gradcam_image_light || data?.gradcam_image

  return (
    <Card className="flex h-full flex-col justify-between border-slate-200/90 bg-white shadow-2xs">
      <CardHeader className="pb-3">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <CardTitle className="flex items-center gap-2 text-base">
              <Brain className="h-4 w-4 text-emerald-600" />
              How the AI Made This Decision
            </CardTitle>
            <CardDescription>
              3 steps from chart snapshot to final answer.
            </CardDescription>
          </div>
          <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5 text-[11px] font-medium">
            <button
              type="button"
              onClick={() => setShowRawInput(false)}
              className={`rounded px-2 py-1 transition-colors cursor-pointer ${
                !showRawInput
                  ? "bg-white text-slate-900 shadow-2xs font-semibold"
                  : "text-slate-500 hover:text-slate-800"
              }`}
            >
              Light Match
            </button>
            <button
              type="button"
              onClick={() => setShowRawInput(true)}
              className={`rounded px-2 py-1 transition-colors cursor-pointer ${
                showRawInput
                  ? "bg-white text-slate-900 shadow-2xs font-semibold"
                  : "text-slate-500 hover:text-slate-800"
              }`}
            >
              Raw Model
            </button>
          </div>
        </div>
      </CardHeader>

      <CardContent className="flex flex-1 flex-col justify-between space-y-4">
        {/* Snapshot scope pill tying left chart to right image */}
        {pred && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200/80 bg-slate-50/70 px-3 py-1.5 text-[11px] text-slate-600">
            <span>
              <strong>Snapshot:</strong> 60 candles shown
            </span>
            <span className="font-mono text-slate-500">
              {formatTimestamp(pred.window_start_timestamp)} →{" "}
              {formatTimestamp(pred.window_end_timestamp)}
            </span>
          </div>
        )}

        {/* Steps 1 & 2: Balanced side-by-side image tiles */}
        <div className="space-y-2">
          <div className="grid grid-cols-2 gap-3">
            <div className="flex flex-col items-center rounded-xl border border-slate-200/80 bg-slate-50/50 p-2.5 text-center">
              <div className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-slate-800">
                <ImageIcon className="h-3.5 w-3.5 text-slate-500" />
                <span>1. Picture Taken</span>
              </div>
              <div className="flex aspect-square w-full max-w-[156px] items-center justify-center overflow-hidden rounded-lg border border-slate-200 bg-white p-1 shadow-2xs">
                {chartSrc ? (
                  <img
                    src={chartSrc}
                    alt="224 by 224 candlestick input"
                    className="h-full w-full rounded object-contain"
                  />
                ) : (
                  <span className="text-[11px] text-slate-400">Loading...</span>
                )}
              </div>
              <p className="mt-1.5 text-[10px] leading-tight text-slate-500">
                Candles, Blue/Yellow lines, Volume &amp; Momentum
              </p>
            </div>

            <div className="flex flex-col items-center rounded-xl border border-slate-200/80 bg-slate-50/50 p-2.5 text-center">
              <div className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-slate-800">
                <Eye className="h-3.5 w-3.5 text-emerald-600" />
                <span>2. Where AI Looked</span>
              </div>
              <div className="flex aspect-square w-full max-w-[156px] items-center justify-center overflow-hidden rounded-lg border border-slate-200 bg-white p-1 shadow-2xs">
                {camSrc ? (
                  <img
                    src={camSrc}
                    alt="Grad-CAM attention heatmap"
                    className="h-full w-full rounded object-contain"
                  />
                ) : (
                  <span className="text-[11px] text-slate-400">Loading...</span>
                )}
              </div>
              <p className="mt-1.5 text-[10px] leading-tight text-slate-500">
                Red/yellow shows areas that drove the vote
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5 rounded-lg border border-slate-100 bg-slate-50 px-3 py-1.5 text-[10px] text-slate-500">
            <span className="shrink-0 font-medium">Ignored</span>
            <div className="h-1.5 flex-1 rounded-full bg-gradient-to-r from-slate-200 via-emerald-400 via-yellow-400 to-rose-600" />
            <span className="shrink-0 font-medium">Strong Focus</span>
          </div>
        </div>

        {/* Step 3: Final Answer + Probabilities */}
        <div className="space-y-3 border-t border-slate-100 pt-3">
          <div className="text-xs font-semibold text-slate-800">
            3. AI&apos;s Final Answer
          </div>

          {pred ? (
            <>
              <div
                className={`rounded-xl border p-3.5 ${
                  pred.gated_signal === "UP" || pred.gated_signal === "BULLISH"
                    ? "border-emerald-200 bg-emerald-50/70"
                    : pred.gated_signal === "DOWN" || pred.gated_signal === "BEARISH"
                      ? "border-rose-200 bg-rose-50/70"
                      : isHoldSignal(pred.gated_signal)
                        ? "border-amber-200 bg-amber-50/70"
                        : "border-slate-200 bg-slate-50"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    {(pred.gated_signal === "UP" || pred.gated_signal === "BULLISH") && (
                      <TrendingUp className="h-5 w-5 text-emerald-600 shrink-0" />
                    )}
                    {(pred.gated_signal === "DOWN" || pred.gated_signal === "BEARISH") && (
                      <TrendingDown className="h-5 w-5 text-rose-600 shrink-0" />
                    )}
                    {isHoldSignal(pred.gated_signal) && (
                      <Clock className="h-5 w-5 text-amber-600 shrink-0" />
                    )}
                    {pred.gated_signal === "NEUTRAL" && (
                      <Minus className="h-5 w-5 text-slate-600 shrink-0" />
                    )}
                    <div>
                      <div className="text-sm font-bold text-slate-900">
                        {classPlainText(pred.gated_signal)}
                      </div>
                      <div className="text-[11px] text-slate-600">
                        {isHoldSignal(pred.gated_signal)
                          ? `Confidence (${Math.round(pred.confidence * 100)}%) < ${Math.round(confThreshold * 100)}% Safety Filter`
                          : `Raw choice: ${shortClassText(pred.predicted_class)}`}
                      </div>
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="text-[10px] font-medium uppercase text-slate-500">
                      Confidence
                    </div>
                    <div className="text-lg font-bold tabular-nums text-slate-900">
                      {Math.round(pred.confidence * 100)}%
                    </div>
                  </div>
                </div>
              </div>

              {/* Probability bars */}
              <div className="grid grid-cols-3 gap-2 rounded-lg border border-slate-100 bg-slate-50/70 p-2.5">
                {[
                  { label: "Go Up", val: pred.probabilities.UP, color: "bg-emerald-500" },
                  { label: "Stay Flat", val: pred.probabilities.NEUTRAL, color: "bg-slate-400" },
                  { label: "Go Down", val: pred.probabilities.DOWN, color: "bg-rose-500" },
                ].map((item) => {
                  const pct = Math.round(item.val * 100)
                  return (
                    <div key={item.label} className="space-y-1">
                      <div className="flex justify-between text-[11px] font-medium text-slate-700">
                        <span>{item.label}</span>
                        <span className="tabular-nums font-semibold">{pct}%</span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                        <div
                          className={`h-full rounded-full transition-all ${item.color}`}
                          style={{ width: `${Math.max(4, pct)}%` }}
                        />
                      </div>
                    </div>
                  )
                })}
              </div>

              {/* Clean 2-column concise context cards */}
              {exp && (
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  <div className="rounded-lg border border-slate-200/80 bg-slate-50/40 p-2.5">
                    <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                      Trend Lines (Blue vs Yellow)
                    </p>
                    <p className="mt-1 text-[11px] leading-snug text-slate-700">
                      {exp.trend_note}
                    </p>
                  </div>
                  <div className="rounded-lg border border-slate-200/80 bg-slate-50/40 p-2.5">
                    <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                      Momentum &amp; Pattern
                    </p>
                    <p className="mt-1 text-[11px] leading-snug text-slate-700">
                      {exp.rsi_note} {exp.patterns_note ? `· ${exp.patterns_note}` : ""}
                    </p>
                  </div>
                </div>
              )}
            </>
          ) : (
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-center text-xs text-slate-500">
              Waiting for AI prediction...
            </div>
          )}
        </div>

        {/* Compact Safety Filter Footer */}
        <div className="space-y-2 border-t border-slate-100 pt-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-800">
              <SlidersHorizontal className="h-3.5 w-3.5 text-slate-500" />
              <span>
                Safety Filter ({useFilter ? `${Math.round(confThreshold * 100)}%` : "Off"})
              </span>
            </div>
            <Switch checked={useFilter} onCheckedChange={onUseFilterChange} />
          </div>
          {useFilter && (
            <Slider
              min={0.34}
              max={0.65}
              step={0.01}
              value={[confThreshold]}
              onValueChange={(vals) => onConfThresholdChange(vals[0] ?? 0.41)}
            />
          )}
          <p className="text-[11px] text-slate-500">
            Says <strong>&quot;Wait&quot;</strong> on uncertain setups below this confidence level.
          </p>
        </div>
      </CardContent>
    </Card>
  )
}
