import { ChevronLeft, ChevronRight, Pause, Play, Zap } from "lucide-react"
import { CandlestickChart } from "@/components/CandlestickChart"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { INTERVAL_LABELS, formatTimestamp, getCompanyName } from "@/lib/formatters"
import type { AppMode, PredictResponse, ReplayRangeResponse } from "@/types/prediction"

interface ChartPanelProps {
  mode: AppMode
  symbol: string
  interval: string
  data: PredictResponse | null
  loading: boolean
  range: ReplayRangeResponse | null
  barIndex: number | null
  autoPlay: boolean
  findingSignal: boolean
  onPrev: () => void
  onNext: () => void
  onToggleAutoPlay: () => void
  onFindClearSignal: () => void
}

export function ChartPanel({
  mode,
  symbol,
  interval,
  data,
  loading,
  range,
  barIndex,
  autoPlay,
  findingSignal,
  onPrev,
  onNext,
  onToggleAutoPlay,
  onFindClearSignal,
}: ChartPanelProps) {
  const pred = data?.prediction
  const companyName = getCompanyName(symbol)
  const intervalText = INTERVAL_LABELS[interval] ?? interval

  return (
    <Card className="flex flex-1 flex-col justify-between border-slate-200/90 bg-white shadow-2xs">
      <CardHeader className="pb-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle className="text-base">
              {companyName} ({symbol})
            </CardTitle>
            <CardDescription>
              60 {intervalText} candles ending at Candle #60 → predicting next candle
            </CardDescription>
          </div>
          {pred && (
            <div className="text-right text-xs text-slate-500">
              <div>Snapshot ends: {formatTimestamp(pred.window_end_timestamp)}</div>
              <div className="font-semibold text-slate-700">
                Predicting: {formatTimestamp(pred.target_timestamp)}
              </div>
            </div>
          )}
        </div>
      </CardHeader>

      <CardContent className="space-y-3">
        {data?.candles && data.candles.length > 0 ? (
          <CandlestickChart
            candles={data.candles}
            companyName={companyName}
            interval={intervalText}
            predictedClass={pred?.predicted_class}
            gatedSignal={pred?.gated_signal}
            confidence={pred?.confidence}
            targetTimestamp={pred?.target_timestamp}
            lastClose={pred?.last_close}
            atr14={pred?.atr14_prev}
          />
        ) : (
          <div className="flex h-[440px] items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50 text-sm text-slate-500">
            {loading ? "Loading candlestick chart..." : "No chart data to display"}
          </div>
        )}

        {mode === "replay" && range && barIndex != null && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 bg-slate-50/80 p-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <Button
                variant="outline"
                size="sm"
                className="bg-white"
                disabled={barIndex <= range.min_idx || loading}
                onClick={onPrev}
              >
                <ChevronLeft className="mr-1 h-4 w-4" />
                Previous
              </Button>
              <Button
                variant="outline"
                size="sm"
                className="bg-white"
                disabled={barIndex >= range.max_idx || loading}
                onClick={onNext}
              >
                Next
                <ChevronRight className="ml-1 h-4 w-4" />
              </Button>
              <Button
                variant={autoPlay ? "outline" : "secondary"}
                size="sm"
                className={
                  autoPlay
                    ? "border-rose-300 bg-rose-50 text-rose-700 hover:bg-rose-100"
                    : ""
                }
                onClick={onToggleAutoPlay}
              >
                {autoPlay ? (
                  <>
                    <Pause className="mr-1.5 h-3.5 w-3.5" /> Pause
                  </>
                ) : (
                  <>
                    <Play className="mr-1.5 h-3.5 w-3.5" /> Auto-Play
                  </>
                )}
              </Button>
            </div>

            <Button
              variant="default"
              size="sm"
              disabled={findingSignal || loading}
              onClick={onFindClearSignal}
              className="gap-1.5"
            >
              <Zap className="h-3.5 w-3.5" />
              <span>{findingSignal ? "Searching..." : "Jump to Clear Prediction"}</span>
            </Button>
          </div>
        )}

        <p className="text-[11px] text-slate-500">
          Hover any candle for Open, Close, Blue EMA 9 &amp; Yellow MA 20 values. Scroll to zoom, drag to pan, and click Reset Zoom anytime.
        </p>
      </CardContent>
    </Card>
  )
}
