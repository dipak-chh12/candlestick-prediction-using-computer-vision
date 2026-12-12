import { Badge } from "@/components/ui/badge"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { getModelLabel } from "@/lib/formatters"
import type { BenchmarksResponse } from "@/types/prediction"

interface AccuracyTabProps {
  benchmarks: BenchmarksResponse | null
}

export function AccuracyTab({ benchmarks }: AccuracyTabProps) {
  return (
    <div className="space-y-5">
      <Card className="border-emerald-200 bg-emerald-50/50 shadow-2xs">
        <CardContent className="space-y-1.5 p-4 sm:p-5">
          <h2 className="text-sm font-bold text-slate-900">
            How to Read These Numbers (Plain Guide)
          </h2>
          <p className="text-xs leading-relaxed text-slate-700">
            Every prediction chooses between <strong>3 outcomes</strong> (Go Up, Stay Flat, Go Down), so pure guessing scores <strong>33.3%</strong>. All scores below were measured strictly on{" "}
            <strong>{benchmarks?.dataset?.test_samples?.toLocaleString() ?? "3,474"} unseen future candles</strong>{" "}
            from 10 NIFTY 50 stocks—zero future leakage. Focusing on the clearest 25% of predictions with our Safety Filter lifts accuracy up to ~38.8%.
          </p>
        </CardContent>
      </Card>

      <Card className="border-slate-200/90 shadow-2xs">
        <CardHeader>
          <CardTitle>AI Models Compared Against Baselines</CardTitle>
          <CardDescription>
            Comparing Computer Vision models (chart images only) against number-based baselines.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {benchmarks?.summary && benchmarks.summary.length > 0 ? (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Model</TableHead>
                  <TableHead>How It Reads Data</TableHead>
                  <TableHead>Overall Accuracy</TableHead>
                  <TableHead>Balanced Score (Macro F1)</TableHead>
                  <TableHead>Up vs Down Accuracy</TableHead>
                  <TableHead>Top-25% Clearest Signals</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {benchmarks.summary.map((row) => (
                  <TableRow key={row.key}>
                    <TableCell className="font-semibold text-slate-900">
                      {getModelLabel(row.model)}
                    </TableCell>
                    <TableCell>
                      <Badge
                        variant={row.kind.toLowerCase().includes("vision") ? "bullish" : "neutral"}
                      >
                        {row.kind.toLowerCase().includes("vision")
                          ? "Looks at Chart Image"
                          : "Numbers / Baseline"}
                      </Badge>
                    </TableCell>
                    <TableCell className="font-medium tabular-nums">
                      {(row.accuracy * 100).toFixed(2)}%
                    </TableCell>
                    <TableCell className="tabular-nums">{row.macro_f1.toFixed(4)}</TableCell>
                    <TableCell className="tabular-nums">
                      {row.directional_accuracy != null
                        ? `${(row.directional_accuracy * 100).toFixed(2)}%`
                        : "—"}
                    </TableCell>
                    <TableCell className="font-semibold tabular-nums text-emerald-700">
                      {row.top25_accuracy != null
                        ? `${(row.top25_accuracy * 100).toFixed(2)}%`
                        : "—"}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          ) : (
            <div className="py-8 text-center text-sm text-slate-500">
              Loading benchmark report...
            </div>
          )}
        </CardContent>
      </Card>

      {benchmarks?.confusion_matrices && (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {Object.entries(benchmarks.confusion_matrices)
            .filter(
              ([name]) =>
                name !== "Majority (NEUTRAL)" &&
                name !== "CandlestickViT (Scratch)" &&
                name !== "XGBoost TA"
            )
            .map(([name, matrix]) => {
              const labels = ["Go Down", "Stay Flat", "Go Up"]
              return (
                <Card key={name} className="border-slate-200/90 shadow-2xs">
                  <CardHeader className="pb-2">
                    <CardTitle className="text-sm">{getModelLabel(name)}</CardTitle>
                    <CardDescription className="text-[11px]">
                      Rows = Actual Move • Columns = What AI Said
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="overflow-x-auto">
                      <table className="w-full text-center text-[11px]">
                        <thead>
                          <tr className="border-b border-slate-200 text-slate-500">
                            <th className="py-1.5 text-left font-medium">Actual \ AI</th>
                            {labels.map((l) => (
                              <th key={l} className="py-1.5 font-semibold">
                                {l}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {matrix.map((rowVals, rIdx) => (
                            <tr
                              key={labels[rIdx] ?? rIdx}
                              className="border-b border-slate-100 last:border-0"
                            >
                              <td className="py-2 text-left font-semibold text-slate-700">
                                {labels[rIdx] ?? rIdx}
                              </td>
                              {rowVals.map((val, cIdx) => (
                                <td
                                  key={cIdx}
                                  className={`py-2 tabular-nums ${
                                    rIdx === cIdx
                                      ? "rounded bg-emerald-50 font-bold text-emerald-700"
                                      : "text-slate-600"
                                  }`}
                                >
                                  {val}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </CardContent>
                </Card>
              )
            })}
        </div>
      )}
    </div>
  )
}
