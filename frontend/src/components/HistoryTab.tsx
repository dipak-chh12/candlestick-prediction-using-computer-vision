import { useMemo, useState } from "react"
import { RefreshCw } from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import {
  badgeVariantForSignal,
  formatPct,
  formatPrice,
  formatTimestamp,
  getCompanyName,
  getModelLabel,
  shortClassText,
} from "@/lib/formatters"
import type { HistoryFilter, HistoryResponse } from "@/types/prediction"

interface HistoryTabProps {
  history: HistoryResponse | null
  onRefresh: () => void
}

export function HistoryTab({ history, onRefresh }: HistoryTabProps) {
  const [filter, setFilter] = useState<HistoryFilter>("all")

  const filteredRows = useMemo(() => {
    const rows = history?.rows ?? []
    if (filter === "all") return rows
    if (filter === "pending") return rows.filter((r) => r.actual_class == null)
    if (filter === "correct") return rows.filter((r) => Boolean(r.is_correct))
    return rows.filter((r) => r.actual_class != null && !r.is_correct)
  }, [history, filter])

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <Card className="border-slate-200/90 shadow-2xs">
          <CardContent className="p-4">
            <div className="text-xs font-medium text-slate-500">Total Checks Run</div>
            <div className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
              {history?.total ?? 0}
            </div>
            <div className="mt-0.5 text-xs text-slate-500">
              Every replay or live test logged here
            </div>
          </CardContent>
        </Card>
        <Card className="border-slate-200/90 shadow-2xs">
          <CardContent className="p-4">
            <div className="text-xs font-medium text-slate-500">Completed &amp; Checked</div>
            <div className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
              {history?.scored ?? 0}
            </div>
            <div className="mt-0.5 text-xs text-slate-500">
              Predictions whose next candle finished
            </div>
          </CardContent>
        </Card>
        <Card className="border-slate-200/90 shadow-2xs">
          <CardContent className="p-4">
            <div className="text-xs font-medium text-slate-500">Logged Match Rate</div>
            <div className="mt-1 text-2xl font-bold tabular-nums text-emerald-600">
              {history?.hit_rate != null ? `${(history.hit_rate * 100).toFixed(1)}%` : "—"}
            </div>
            <div className="mt-0.5 text-xs text-slate-500">
              3-class match rate across finished predictions
            </div>
          </CardContent>
        </Card>
      </div>

      <Card className="border-slate-200/90 shadow-2xs">
        <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <CardTitle>Prediction History Log</CardTitle>
            <CardDescription>
              Compare what the AI predicted against what the stock actually did next.
            </CardDescription>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {(
              [
                { key: "all", label: "All" },
                { key: "correct", label: "Matches Only" },
                { key: "missed", label: "Missed Only" },
                { key: "pending", label: "Pending" },
              ] as const
            ).map((f) => (
              <Button
                key={f.key}
                size="sm"
                variant={filter === f.key ? "default" : "outline"}
                onClick={() => setFilter(f.key)}
              >
                {f.label}
              </Button>
            ))}
            <Button size="sm" variant="ghost" onClick={onRefresh}>
              <RefreshCw className="mr-1 h-3.5 w-3.5" /> Refresh
            </Button>
          </div>
        </CardHeader>
        <CardContent>
          {filteredRows.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-200 py-10 text-center text-sm text-slate-500">
              No logged predictions match this filter yet. Step through a few candles on the Demo tab!
            </div>
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Candle Time</TableHead>
                  <TableHead>Company</TableHead>
                  <TableHead>Mode</TableHead>
                  <TableHead>AI Brain</TableHead>
                  <TableHead>Price Then</TableHead>
                  <TableHead>AI Prediction</TableHead>
                  <TableHead>Confidence</TableHead>
                  <TableHead>Actual Move</TableHead>
                  <TableHead>Result</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {filteredRows.map((row, idx) => {
                  const hasActual = row.actual_class != null
                  const matched = Boolean(row.is_correct)
                  return (
                    <TableRow key={row.id ?? `${row.created_at}-${idx}`}>
                      <TableCell className="whitespace-nowrap">
                        {formatTimestamp(row.window_end_ts)}
                      </TableCell>
                      <TableCell className="font-medium">
                        {getCompanyName(row.symbol)} ({row.interval})
                      </TableCell>
                      <TableCell className="capitalize">{row.mode}</TableCell>
                      <TableCell>{getModelLabel(row.model_name)}</TableCell>
                      <TableCell className="tabular-nums">{formatPrice(row.last_close)}</TableCell>
                      <TableCell>
                        <Badge variant={badgeVariantForSignal(row.predicted_class)}>
                          {shortClassText(row.predicted_class)}
                        </Badge>
                      </TableCell>
                      <TableCell className="tabular-nums">
                        {Math.round(row.confidence * 100)}%
                      </TableCell>
                      <TableCell>
                        {hasActual ? (
                          <div className="flex items-center gap-1.5">
                            <Badge variant={badgeVariantForSignal(row.actual_class)}>
                              {shortClassText(row.actual_class)}
                            </Badge>
                            {row.actual_return != null && (
                              <span className="text-[11px] tabular-nums text-slate-500">
                                ({formatPct(row.actual_return)})
                              </span>
                            )}
                          </div>
                        ) : (
                          <span className="text-slate-400">Pending</span>
                        )}
                      </TableCell>
                      <TableCell>
                        {!hasActual ? (
                          <span className="text-slate-400">Waiting...</span>
                        ) : matched ? (
                          <span className="font-semibold text-emerald-600">Match ✓</span>
                        ) : (
                          <span className="font-medium text-rose-600">Missed ✗</span>
                        )}
                      </TableCell>
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>
    </div>
  )
}
