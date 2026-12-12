import { RefreshCw } from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import {
  COMPANY_NAMES,
  INTERVAL_LABELS,
  formatPct,
  formatPrice,
  getCompanyName,
  getModelLabel,
} from "@/lib/formatters"
import type { MetaResponse, PredictionDetail } from "@/types/prediction"

interface ControlStripProps {
  meta: MetaResponse | null
  symbol: string
  onSymbolChange: (s: string) => void
  interval: string
  onIntervalChange: (iv: string) => void
  model: string
  onModelChange: (m: string) => void
  prediction?: PredictionDetail
  loading: boolean
  onRefresh: () => void
}

export function ControlStrip({
  meta,
  symbol,
  onSymbolChange,
  interval,
  onIntervalChange,
  model,
  onModelChange,
  prediction,
  loading,
  onRefresh,
}: ControlStripProps) {
  const stocks = meta?.stocks ?? Object.keys(COMPANY_NAMES).slice(0, 10)
  const intervals = meta?.intervals ?? ["5m", "15m", "1h", "1d"]
  const models = meta?.models ?? ["resnet18", "vit_tiny", "cnn"]

  return (
    <Card className="border-slate-200/90 bg-white shadow-2xs">
      <CardContent className="grid grid-cols-1 gap-4 p-4 sm:grid-cols-2 lg:grid-cols-12 lg:items-end">
        <div className="space-y-1.5 lg:col-span-3">
          <label className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500">
            1. Company
          </label>
          <Select value={symbol} onValueChange={onSymbolChange}>
            <SelectTrigger className="w-full">
              <SelectValue placeholder="Choose company" />
            </SelectTrigger>
            <SelectContent>
              {stocks.map((sym) => (
                <SelectItem key={sym} value={sym}>
                  {getCompanyName(sym)} ({sym})
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        <div className="space-y-1.5 lg:col-span-3">
          <label className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500">
            2. Candle Size
          </label>
          <div className="grid grid-cols-4 rounded-lg border border-slate-200 bg-slate-50 p-0.5">
            {intervals.map((iv) => {
              const active = interval === iv
              const isRec = meta?.recommended_interval === iv
              return (
                <button
                  key={iv}
                  type="button"
                  onClick={() => onIntervalChange(iv)}
                  className={`rounded-md px-2 py-1.5 text-xs font-medium transition-colors cursor-pointer truncate ${
                    active
                      ? "bg-white text-slate-900 shadow-2xs font-semibold"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {INTERVAL_LABELS[iv] ?? iv}
                  {isRec ? " ★" : ""}
                </button>
              )
            })}
          </div>
        </div>

        <div className="space-y-1.5 lg:col-span-3">
          <label className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500">
            3. AI Brain
          </label>
          <Select value={model} onValueChange={onModelChange}>
            <SelectTrigger className="w-full">
              <SelectValue placeholder="Choose AI model" />
            </SelectTrigger>
            <SelectContent>
              {models.map((m) => (
                <SelectItem key={m} value={m}>
                  {getModelLabel(m)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        <div className="flex items-center justify-between gap-3 rounded-lg border border-slate-100 bg-slate-50/70 px-3 py-2 lg:col-span-3">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              Candle #60 Close
            </p>
            {prediction ? (
              <div className="flex items-center gap-2">
                <span className="text-base font-bold tabular-nums text-slate-900">
                  {formatPrice(prediction.last_close)}
                </span>
                <Badge
                  variant={
                    prediction.bar_change_pct > 0
                      ? "bullish"
                      : prediction.bar_change_pct < 0
                        ? "bearish"
                        : "neutral"
                  }
                >
                  {formatPct(prediction.bar_change_pct, true)}
                </Badge>
              </div>
            ) : (
              <span className="text-sm font-medium text-slate-400">Loading...</span>
            )}
          </div>

          <Button
            variant="outline"
            size="sm"
            onClick={onRefresh}
            disabled={loading}
            className="gap-1.5 bg-white shrink-0"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            <span>Refresh</span>
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}
