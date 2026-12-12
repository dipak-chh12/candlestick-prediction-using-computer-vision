import { CheckCircle2, Clock, XCircle } from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { Card, CardContent } from "@/components/ui/card"
import { formatPct, formatPrice, isHoldSignal, shortClassText } from "@/lib/formatters"
import type { AppMode, PredictionDetail } from "@/types/prediction"

interface OutcomeSummaryCardProps {
  mode: AppMode
  prediction?: PredictionDetail
  confThreshold: number
}

export function OutcomeSummaryCard({
  mode,
  prediction,
  confThreshold,
}: OutcomeSummaryCardProps) {
  if (
    mode !== "replay" ||
    !prediction ||
    prediction.actual_close == null ||
    prediction.actual_class == null
  ) {
    return null
  }

  const isHold = isHoldSignal(prediction.gated_signal)
  const isMatch = prediction.predicted_class === prediction.actual_class
  const movePct = prediction.actual_return != null ? prediction.actual_return * 100 : null

  return (
    <Card className="border-slate-200/90 bg-white shadow-2xs">
      <CardContent className="flex flex-col gap-3 p-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="space-y-1">
          <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
            What Actually Happened Next?
          </p>
          <div className="flex flex-wrap items-center gap-2 text-sm text-slate-700">
            <span>
              Moved from{" "}
              <strong className="font-semibold text-slate-900">
                {formatPrice(prediction.last_close)}
              </strong>{" "}
              →{" "}
              <strong className="font-semibold text-slate-900">
                {formatPrice(prediction.actual_close)}
              </strong>
            </span>
            {movePct != null && (
              <Badge variant={movePct > 0 ? "bullish" : movePct < 0 ? "bearish" : "neutral"}>
                {formatPct(movePct, true)}
              </Badge>
            )}
          </div>
          <p className="text-xs text-slate-500">
            {isHold
              ? `Below your ${Math.round(confThreshold * 100)}% Safety Filter, so the AI held back instead of forcing a guess. (Lean: ${shortClassText(prediction.predicted_class)} · Actual: ${shortClassText(prediction.actual_class)})`
              : `AI predicted "${shortClassText(prediction.predicted_class)}" and the next candle ended "${shortClassText(prediction.actual_class)}".`}
          </p>
        </div>

        <div className="shrink-0">
          {isHold ? (
            <div className="inline-flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2 text-sm font-semibold text-amber-800">
              <Clock className="h-4 w-4" />
              AI Said Wait
            </div>
          ) : isMatch ? (
            <div className="inline-flex items-center gap-2 rounded-lg border border-emerald-200 bg-emerald-50 px-3.5 py-2 text-sm font-semibold text-emerald-700">
              <CheckCircle2 className="h-4 w-4" />
              Exact Match
            </div>
          ) : (
            <div className="inline-flex items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2 text-sm font-semibold text-rose-700">
              <XCircle className="h-4 w-4" />
              Missed
            </div>
          )}
        </div>
      </CardContent>
    </Card>
  )
}
