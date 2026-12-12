import { useCallback, useEffect, useRef, useState } from "react"
import { AccuracyTab } from "@/components/AccuracyTab"
import { ChartPanel } from "@/components/ChartPanel"
import { ControlStrip } from "@/components/ControlStrip"
import { HistoryTab } from "@/components/HistoryTab"
import { Navbar } from "@/components/Navbar"
import { OutcomeSummaryCard } from "@/components/OutcomeSummaryCard"
import { SnapshotExplainPanel } from "@/components/SnapshotExplainPanel"
import { Badge } from "@/components/ui/badge"
import { Tabs, TabsContent } from "@/components/ui/tabs"
import type {
  AppMode,
  BenchmarksResponse,
  HistoryResponse,
  MetaResponse,
  PredictResponse,
  ReplayRangeResponse,
} from "@/types/prediction"

export function App() {
  const [activeTab, setActiveTab] = useState("demo")
  const [meta, setMeta] = useState<MetaResponse | null>(null)
  const [mode, setMode] = useState<AppMode>("replay")
  const [symbol, setSymbol] = useState("RELIANCE")
  const [interval, setIntervalValue] = useState("1h")
  const [model, setModel] = useState("resnet18")

  const [useFilter, setUseFilter] = useState(true)
  const [confThreshold, setConfThreshold] = useState(0.41)

  const [range, setRange] = useState<ReplayRangeResponse | null>(null)
  const [barIndex, setBarIndex] = useState<number | null>(null)
  const [autoPlay, setAutoPlay] = useState(false)

  const [predictData, setPredictData] = useState<PredictResponse | null>(null)
  const [loadingPredict, setLoadingPredict] = useState(false)
  const [findingSignal, setFindingSignal] = useState(false)
  const [statusNotice, setStatusNotice] = useState<string | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  const [history, setHistory] = useState<HistoryResponse | null>(null)
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null)

  const reqCounterRef = useRef(0)
  const effectiveThreshold = useFilter ? confThreshold : 0.33

  // Load project metadata once
  useEffect(() => {
    let cancelled = false
    fetch("/api/meta")
      .then((res) => {
        if (!res.ok) throw new Error("Failed to load project settings")
        return res.json()
      })
      .then((data: MetaResponse) => {
        if (cancelled) return
        setMeta(data)
        if (data.stocks.length > 0 && !data.stocks.includes("RELIANCE")) {
          setSymbol(data.stocks[0])
        }
        if (data.recommended_interval) setIntervalValue(data.recommended_interval)
        if (data.default_model) setModel(data.default_model)
        if (typeof data.default_conf_threshold === "number") {
          setConfThreshold(data.default_conf_threshold)
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setErrorMsg(err instanceof Error ? err.message : "Could not connect to server")
        }
      })
    return () => {
      cancelled = true
    }
  }, [])

  // Load replay index bounds when switching symbol, interval, or mode
  useEffect(() => {
    if (mode !== "replay") {
      setAutoPlay(false)
      return
    }
    let cancelled = false
    setAutoPlay(false)
    setStatusNotice(null)
    fetch(
      `/api/replay/range?symbol=${encodeURIComponent(symbol)}&interval=${encodeURIComponent(interval)}`
    )
      .then(async (res) => {
        if (!res.ok) {
          const detail = await res.text()
          throw new Error(detail || "Historical replay is unavailable for this timeframe")
        }
        return res.json()
      })
      .then((data: ReplayRangeResponse) => {
        if (cancelled) return
        setRange(data)
        setBarIndex(data.default_idx)
        setErrorMsg(null)
      })
      .catch((err) => {
        if (cancelled) return
        setRange(null)
        setBarIndex(null)
        setErrorMsg(err instanceof Error ? err.message : "Could not load replay timeline")
      })
    return () => {
      cancelled = true
    }
  }, [mode, symbol, interval])

  // Run prediction whenever inputs update
  const runPrediction = useCallback(
    async (logToHistory = true) => {
      if (mode === "replay" && barIndex == null) return
      const myReqId = ++reqCounterRef.current
      setLoadingPredict(true)
      setErrorMsg(null)
      try {
        const res = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            mode,
            symbol,
            interval,
            model,
            bar_index: mode === "replay" ? barIndex : null,
            conf_threshold: effectiveThreshold,
            include_gradcam: true,
            log_prediction: logToHistory,
          }),
        })
        if (!res.ok) {
          const text = await res.text()
          throw new Error(text || `Prediction failed (${res.status})`)
        }
        const json: PredictResponse = await res.json()
        if (myReqId !== reqCounterRef.current) return
        setPredictData(json)
      } catch (err) {
        if (myReqId !== reqCounterRef.current) return
        setErrorMsg(err instanceof Error ? err.message : "Prediction error")
      } finally {
        if (myReqId === reqCounterRef.current) {
          setLoadingPredict(false)
        }
      }
    },
    [mode, symbol, interval, model, barIndex, effectiveThreshold]
  )

  useEffect(() => {
    void runPrediction(true)
  }, [runPrediction])

  // Replay Auto-Play timer
  useEffect(() => {
    if (!autoPlay || mode !== "replay" || !range) return
    const timer = window.setInterval(() => {
      setBarIndex((prev) => {
        if (prev == null || prev >= range.max_idx) {
          setAutoPlay(false)
          return prev
        }
        return prev + 1
      })
    }, 3500)
    return () => window.clearInterval(timer)
  }, [autoPlay, mode, range])

  const loadHistory = useCallback(async () => {
    try {
      const res = await fetch("/api/history?limit=150")
      if (!res.ok) return
      const data: HistoryResponse = await res.json()
      setHistory(data)
    } catch {
      // ignore transient error
    }
  }, [])

  const loadBenchmarks = useCallback(async () => {
    try {
      const res = await fetch("/api/benchmarks")
      if (!res.ok) return
      const data: BenchmarksResponse = await res.json()
      setBenchmarks(data)
    } catch {
      // ignore transient error
    }
  }, [])

  useEffect(() => {
    if (activeTab === "history") void loadHistory()
    if (activeTab === "accuracy") void loadBenchmarks()
  }, [activeTab, loadHistory, loadBenchmarks])

  const handleFindClearSignal = async () => {
    if (mode !== "replay" || barIndex == null) return
    setFindingSignal(true)
    setStatusNotice(null)
    try {
      const searchThresh = Math.max(confThreshold, 0.38)
      const res = await fetch(
        `/api/replay/next_signal?symbol=${encodeURIComponent(symbol)}&interval=${encodeURIComponent(interval)}&model=${encodeURIComponent(model)}&start_idx=${barIndex}&conf_threshold=${searchThresh}`
      )
      if (!res.ok) throw new Error("Search failed")
      const data: { found: boolean; bar_index?: number; confidence?: number } = await res.json()
      if (data.found && typeof data.bar_index === "number") {
        setAutoPlay(false)
        setBarIndex(data.bar_index)
        setStatusNotice(
          `Jumped to clear signal (${Math.round((data.confidence ?? 0) * 100)}% confident).`
        )
      } else {
        setStatusNotice(
          `No stronger setup above ${Math.round(searchThresh * 100)}% ahead. Try lowering Safety Filter.`
        )
      }
    } catch {
      setStatusNotice("Could not search ahead right now.")
    } finally {
      setFindingSignal(false)
    }
  }

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <Navbar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        mode={mode}
        onModeChange={setMode}
        marketStatus={meta?.market_status}
      />

      <main className="mx-auto max-w-7xl px-4 py-5 sm:px-6">
        <Tabs value={activeTab} onValueChange={setActiveTab}>
          <TabsContent value="demo" className="mt-0 space-y-4">
            <ControlStrip
              meta={meta}
              symbol={symbol}
              onSymbolChange={setSymbol}
              interval={interval}
              onIntervalChange={setIntervalValue}
              model={model}
              onModelChange={setModel}
              prediction={predictData?.prediction}
              loading={loadingPredict}
              onRefresh={() => void runPrediction(true)}
            />

            <div className="flex flex-col gap-2 rounded-xl border border-slate-200/90 bg-white px-4 py-2.5 text-xs text-slate-600 shadow-2xs sm:flex-row sm:items-center sm:justify-between">
              <div className="flex items-start gap-2.5 sm:items-center">
                <Badge variant={mode === "live" ? "bullish" : "neutral"}>
                  {mode === "live" ? "Live Market Mode" : "Past Replay Mode"}
                </Badge>
                <span>
                  {mode === "replay"
                    ? "Step through unseen past hours and immediately check whether the AI predicted the next candle accurately."
                    : "Fetching fresh NSE candles from Yahoo Finance right now and predicting the next upcoming candle."}
                </span>
              </div>
              {statusNotice && (
                <span className="shrink-0 font-medium text-emerald-700">{statusNotice}</span>
              )}
            </div>

            {errorMsg && (
              <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
                {errorMsg}
              </div>
            )}

            {/* Equal-Height Balanced 2-Column Workspace */}
            <div className="grid grid-cols-1 items-stretch gap-5 lg:grid-cols-12">
              <div className="flex flex-col gap-4 lg:col-span-7">
                <ChartPanel
                  mode={mode}
                  symbol={symbol}
                  interval={interval}
                  data={predictData}
                  loading={loadingPredict}
                  range={range}
                  barIndex={barIndex}
                  autoPlay={autoPlay}
                  findingSignal={findingSignal}
                  onPrev={() => {
                    if (!range) return
                    setAutoPlay(false)
                    setStatusNotice(null)
                    setBarIndex((b) => (b != null ? Math.max(range.min_idx, b - 1) : b))
                  }}
                  onNext={() => {
                    if (!range) return
                    setAutoPlay(false)
                    setStatusNotice(null)
                    setBarIndex((b) => (b != null ? Math.min(range.max_idx, b + 1) : b))
                  }}
                  onToggleAutoPlay={() => setAutoPlay((p) => !p)}
                  onFindClearSignal={() => void handleFindClearSignal()}
                />

                <OutcomeSummaryCard
                  mode={mode}
                  prediction={predictData?.prediction}
                  confThreshold={confThreshold}
                />
              </div>

              <div className="flex flex-col lg:col-span-5">
                <SnapshotExplainPanel
                  data={predictData}
                  useFilter={useFilter}
                  onUseFilterChange={setUseFilter}
                  confThreshold={confThreshold}
                  onConfThresholdChange={setConfThreshold}
                />
              </div>
            </div>
          </TabsContent>

          <TabsContent value="history" className="mt-0">
            <HistoryTab history={history} onRefresh={() => void loadHistory()} />
          </TabsContent>

          <TabsContent value="accuracy" className="mt-0">
            <AccuracyTab benchmarks={benchmarks} />
          </TabsContent>
        </Tabs>
      </main>
    </div>
  )
}

export default App
