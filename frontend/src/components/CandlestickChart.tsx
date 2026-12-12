import { useCallback, useEffect, useRef, useState } from "react"
import {
  CandlestickSeries,
  ColorType,
  HistogramSeries,
  LineSeries,
  createChart,
  type IChartApi,
  type ISeriesApi,
  type UTCTimestamp,
} from "lightweight-charts"
import { RotateCcw } from "lucide-react"

export interface CandleBar {
  time: number
  label: string
  open: number
  high: number
  low: number
  close: number
  volume: number
  ema9: number | null
  ma20: number | null
  rsi14: number | null
}

interface ChartProps {
  candles: CandleBar[]
  companyName: string
  interval: string
  predictedClass?: "UP" | "DOWN" | "NEUTRAL"
  gatedSignal?: string
  confidence?: number
  targetTimestamp?: string
  lastClose?: number
  atr14?: number
}

interface HorizonGeometry {
  width: number
  height: number
  x0: number
  y0: number
  x1: number
  y1: number
  rightEdge: number
  estPrice: number
}

const IST_OFFSET = 19800

export function CandlestickChart({
  candles,
  companyName,
  interval,
  predictedClass = "NEUTRAL",
  gatedSignal = "NEUTRAL",
  confidence = 0,
  targetTimestamp = "",
  lastClose = 0,
  atr14 = 0,
}: ChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const chartRef = useRef<IChartApi | null>(null)
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null)
  const emaSeriesRef = useRef<ISeriesApi<"Line"> | null>(null)
  const maSeriesRef = useRef<ISeriesApi<"Line"> | null>(null)
  const volSeriesRef = useRef<ISeriesApi<"Histogram"> | null>(null)
  const candleLookupRef = useRef<Map<number, CandleBar>>(new Map())

  const candlesRef = useRef<CandleBar[]>(candles)
  const predPropsRef = useRef({ predictedClass, lastClose, atr14 })
  const lastStreamKeyRef = useRef<string>("")
  const userZoomedRef = useRef<boolean>(false)
  const programmaticFitRef = useRef<boolean>(false)

  candlesRef.current = candles
  predPropsRef.current = { predictedClass, lastClose, atr14 }

  const [hovered, setHovered] = useState<CandleBar | null>(null)
  const [horizon, setHorizon] = useState<HorizonGeometry | null>(null)
  const [isZoomed, setIsZoomed] = useState(false)

  const recomputeHorizon = useCallback(() => {
    const el = containerRef.current
    const chart = chartRef.current
    const series = candleSeriesRef.current
    const curCandles = candlesRef.current
    if (!el || !chart || !series || curCandles.length < 5) {
      setHorizon(null)
      return
    }

    const width = el.clientWidth
    const height = el.clientHeight
    const ts = chart.timeScale()
    const lastBar = curCandles[curCandles.length - 1]
    const x0 = ts.timeToCoordinate((lastBar.time + IST_OFFSET) as UTCTimestamp)
    const y0 = series.priceToCoordinate(lastBar.close)
    const priceScaleWidth = chart.priceScale("right").width()
    const rightEdge = Math.max(0, width - priceScaleWidth)

    if (x0 !== null && y0 !== null && rightEdge - x0 > 35 && x0 < rightEdge) {
      const { predictedClass: pCls, atr14: atr, lastClose: lc } = predPropsRef.current
      const baseClose = lc > 0 ? lc : lastBar.close
      const safeAtr = atr > 0 ? atr : baseClose * 0.006
      const move = pCls === "UP" ? safeAtr * 1.15 : pCls === "DOWN" ? -safeAtr * 1.15 : 0
      const estPrice = baseClose + move
      const rawY1 = series.priceToCoordinate(estPrice)
      const y1 = rawY1 !== null ? Math.max(52, Math.min(height - 60, rawY1)) : y0
      const x1 = Math.max(x0 + 24, rightEdge - 24)
      setHorizon({ width, height, x0, y0, x1, y1, rightEdge, estPrice })
    } else {
      setHorizon(null)
    }
  }, [])

  const handleResetZoom = useCallback(() => {
    if (!chartRef.current) return
    programmaticFitRef.current = true
    userZoomedRef.current = false
    setIsZoomed(false)
    chartRef.current.timeScale().fitContent()
    requestAnimationFrame(() => {
      programmaticFitRef.current = false
      recomputeHorizon()
    })
  }, [recomputeHorizon])

  useEffect(() => {
    const el = containerRef.current
    if (!el) return

    const chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#ffffff" },
        textColor: "#64748b",
        fontSize: 11,
        fontFamily: "'Inter', system-ui, sans-serif",
      },
      grid: {
        vertLines: { color: "#f8fafc" },
        horzLines: { color: "#f1f5f9" },
      },
      crosshair: {
        mode: 1,
        vertLine: { color: "#94a3b8", labelBackgroundColor: "#334155" },
        horzLine: { color: "#94a3b8", labelBackgroundColor: "#334155" },
      },
      rightPriceScale: {
        borderColor: "#e2e8f0",
        scaleMargins: { top: 0.14, bottom: 0.2 },
      },
      timeScale: {
        borderColor: "#e2e8f0",
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 13,
      },
      width: el.clientWidth || 680,
      height: 440,
    })

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#10b981",
      downColor: "#ef4444",
      borderVisible: false,
      wickUpColor: "#10b981",
      wickDownColor: "#ef4444",
    })

    const emaSeries = chart.addSeries(LineSeries, {
      color: "#0ea5e9",
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    })

    const maSeries = chart.addSeries(LineSeries, {
      color: "#f59e0b",
      lineWidth: 1,
      priceLineVisible: false,
      lastValueVisible: false,
    })

    const volSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: "volume" },
      priceScaleId: "",
    })
    chart.priceScale("").applyOptions({
      scaleMargins: { top: 0.84, bottom: 0 },
    })

    chart.subscribeCrosshairMove((param) => {
      if (!param.time) {
        setHovered(null)
        return
      }
      const bar = candleLookupRef.current.get(Number(param.time))
      setHovered(bar || null)
    })

    chart.timeScale().subscribeVisibleLogicalRangeChange(() => {
      if (!programmaticFitRef.current) {
        userZoomedRef.current = true
        setIsZoomed(true)
      }
      requestAnimationFrame(recomputeHorizon)
    })

    chartRef.current = chart
    candleSeriesRef.current = candleSeries
    emaSeriesRef.current = emaSeries
    maSeriesRef.current = maSeries
    volSeriesRef.current = volSeries

    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0) {
          programmaticFitRef.current = true
          chart.applyOptions({ width: Math.floor(entry.contentRect.width) })
          requestAnimationFrame(() => {
            programmaticFitRef.current = false
            recomputeHorizon()
          })
        }
      }
    })
    observer.observe(el)

    return () => {
      observer.disconnect()
      chart.remove()
      chartRef.current = null
    }
  }, [recomputeHorizon])

  useEffect(() => {
    if (!candles.length || !candleSeriesRef.current || !chartRef.current) return

    const ts = chartRef.current.timeScale()
    const streamKey = `${companyName}:${interval}`
    const streamChanged = lastStreamKeyRef.current !== streamKey
    const savedRange = !streamChanged && userZoomedRef.current ? ts.getVisibleLogicalRange() : null

    const map = new Map<number, CandleBar>()
    for (const c of candles) {
      map.set(c.time + IST_OFFSET, c)
    }
    candleLookupRef.current = map
    setHovered(null)

    programmaticFitRef.current = true
    candleSeriesRef.current.setData(
      candles.map((c) => ({
        time: (c.time + IST_OFFSET) as UTCTimestamp,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      }))
    )

    emaSeriesRef.current?.setData(
      candles
        .filter((c) => c.ema9 !== null)
        .map((c) => ({
          time: (c.time + IST_OFFSET) as UTCTimestamp,
          value: c.ema9 as number,
        }))
    )

    maSeriesRef.current?.setData(
      candles
        .filter((c) => c.ma20 !== null)
        .map((c) => ({
          time: (c.time + IST_OFFSET) as UTCTimestamp,
          value: c.ma20 as number,
        }))
    )

    volSeriesRef.current?.setData(
      candles.map((c) => ({
        time: (c.time + IST_OFFSET) as UTCTimestamp,
        value: c.volume,
        color: c.close >= c.open ? "rgba(16, 185, 129, 0.18)" : "rgba(239, 68, 68, 0.18)",
      }))
    )

    if (streamChanged || !savedRange) {
      lastStreamKeyRef.current = streamKey
      userZoomedRef.current = false
      setIsZoomed(false)
      ts.fitContent()
    } else {
      ts.setVisibleLogicalRange(savedRange)
    }

    requestAnimationFrame(() => {
      programmaticFitRef.current = false
      recomputeHorizon()
    })
  }, [candles, companyName, interval, recomputeHorizon])

  useEffect(() => {
    requestAnimationFrame(() => recomputeHorizon())
  }, [predictedClass, confidence, lastClose, atr14, recomputeHorizon])

  const activeBar = hovered || (candles.length ? candles[candles.length - 1] : null)
  const activeBarIndex = activeBar ? candles.indexOf(activeBar) : -1
  const isLastSnapshotCandle = activeBarIndex >= 0 && activeBarIndex === candles.length - 1
  const isUp = activeBar ? activeBar.close >= activeBar.open : true

  const isHold = gatedSignal.includes("HOLD")
  const hColor = isHold
    ? "#64748b"
    : predictedClass === "UP"
      ? "#10b981"
      : predictedClass === "DOWN"
        ? "#ef4444"
        : "#f59e0b"
  const hFill = isHold
    ? "rgba(100, 116, 139, 0.06)"
    : predictedClass === "UP"
      ? "rgba(16, 185, 129, 0.07)"
      : predictedClass === "DOWN"
        ? "rgba(239, 68, 68, 0.07)"
        : "rgba(245, 158, 11, 0.07)"

  const forecastWord = isHold
    ? "Wait (Uncertain)"
    : predictedClass === "UP"
      ? "Likely UP"
      : predictedClass === "DOWN"
        ? "Likely DOWN"
        : "Flat / Neutral"

  const anchorClose = lastClose > 0 ? lastClose : candles.length ? candles[candles.length - 1].close : 0
  const isDaily = interval.toLowerCase().includes("day") || interval === "1d"
  const nextHorizonLabel = (() => {
    if (!targetTimestamp) return "Next Candle"
    if (isDaily) {
      const dt = new Date(targetTimestamp)
      if (!Number.isNaN(dt.getTime())) {
        return dt.toLocaleDateString("en-IN", { day: "2-digit", month: "short" })
      }
      return targetTimestamp.slice(0, 10)
    }
    return `${targetTimestamp.slice(11, 16)} IST`
  })()

  return (
    <div className="relative w-full rounded-xl overflow-hidden border border-slate-200 bg-white">
      {/* Minimal Inline Chart Legend explaining every line and bar */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 border-b border-slate-100 bg-slate-50/80 px-3 py-2 text-[11px] text-slate-600">
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-flex gap-0.5">
            <span className="h-2.5 w-1.5 rounded-[1px] bg-emerald-500" />
            <span className="h-2.5 w-1.5 rounded-[1px] bg-rose-500" />
          </span>
          <span>Price Candles</span>
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-3.5 rounded-full bg-sky-500" />
          <span>Blue = Fast Trend (EMA 9)</span>
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-3.5 rounded-full bg-amber-500" />
          <span>Yellow = Slow Trend (MA 20)</span>
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-flex items-end gap-0.5 h-2.5">
            <span className="h-1.5 w-1 rounded-[1px] bg-emerald-400/70" />
            <span className="h-2.5 w-1 rounded-[1px] bg-rose-400/70" />
          </span>
          <span>Volume</span>
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3.5 border-t-2 border-dashed border-slate-500" />
          <span>Dashed = AI Forecast (from #{candles.length} Close)</span>
        </span>
      </div>

      <div className="relative w-full">
        {/* Clean Hover Readout */}
        {activeBar && (
          <div className="pointer-events-none absolute left-3 top-2.5 z-20 flex flex-wrap items-center gap-x-2.5 gap-y-0.5 rounded-lg border border-slate-200 bg-white/95 px-3 py-1.5 text-xs shadow-2xs">
            <span className="font-semibold text-slate-800">{companyName}</span>
            <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-slate-600">
              {isLastSnapshotCandle ? `#${activeBarIndex + 1} Snapshot End` : `#${activeBarIndex + 1}/${candles.length}`}
            </span>
            <span className="font-mono text-[11px] text-slate-400">{activeBar.label}</span>
            <span className="font-mono text-[11px]">
              <span className="text-slate-400">Open </span>
              <span className="text-slate-700">₹{activeBar.open.toFixed(1)}</span>
              <span className="mx-1.5 text-slate-300">·</span>
              <span className="text-slate-400">Close </span>
              <span className={`font-semibold ${isUp ? "text-emerald-600" : "text-rose-600"}`}>
                ₹{activeBar.close.toFixed(1)}
              </span>
              {activeBar.ema9 !== null && (
                <>
                  <span className="mx-1.5 text-slate-300">·</span>
                  <span className="text-sky-600">Blue {activeBar.ema9.toFixed(1)}</span>
                </>
              )}
              {activeBar.ma20 !== null && (
                <>
                  <span className="mx-1.5 text-slate-300">·</span>
                  <span className="text-amber-600">Yellow {activeBar.ma20.toFixed(1)}</span>
                </>
              )}
            </span>
          </div>
        )}

        {isZoomed && (
          <button
            onClick={handleResetZoom}
            className="absolute bottom-9 left-3 z-20 inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white/95 px-2.5 py-1 text-[11px] font-medium text-slate-600 shadow-2xs hover:bg-slate-50 cursor-pointer"
          >
            <RotateCcw className="h-3 w-3" /> Reset Zoom
          </button>
        )}

        {/* Snapshot Boundary + Right-Hand Forecast Horizon */}
        {horizon && (
          <svg
            width={horizon.width}
            height={horizon.height}
            className="pointer-events-none absolute inset-0 z-10"
          >
            <rect
              x={horizon.x0}
              y={0}
              width={Math.max(0, horizon.rightEdge - horizon.x0)}
              height={horizon.height - 26}
              fill={hFill}
            />
            <line
              x1={horizon.x0}
              y1={42}
              x2={horizon.x0}
              y2={horizon.height - 26}
              stroke="#64748b"
              strokeWidth={1.25}
              strokeDasharray="3 3"
              strokeOpacity={0.5}
            />
            {horizon.x0 > 145 && (
              <text
                x={horizon.x0 - 8}
                y={horizon.height - 34}
                textAnchor="end"
                fill="#64748b"
                fontSize={10}
                fontWeight={600}
              >
                ← 60-Candle Snapshot Taken
              </text>
            )}
            <text
              x={(horizon.x0 + horizon.rightEdge) / 2}
              y={26}
              textAnchor="middle"
              fill="#475569"
              fontSize={10}
              fontWeight={700}
              letterSpacing="0.03em"
            >
              AI FORECAST
            </text>
            <text
              x={(horizon.x0 + horizon.rightEdge) / 2}
              y={40}
              textAnchor="middle"
              fill="#64748b"
              fontSize={10}
            >
              {nextHorizonLabel}
            </text>

            <path
              d={`M ${horizon.x0} ${horizon.y0} Q ${(horizon.x0 + horizon.x1) / 2} ${horizon.y0}, ${horizon.x1} ${horizon.y1}`}
              fill="none"
              stroke={hColor}
              strokeWidth={2.2}
              strokeDasharray="5 4"
            />
            {/* Anchor point right on Candle #60's Closing Price */}
            <circle cx={horizon.x0} cy={horizon.y0} r={4.5} fill="#0f172a" stroke="#ffffff" strokeWidth={1.5} />
            {horizon.x0 > 110 && (
              <g
                transform={`translate(${horizon.x0 - 104}, ${Math.min(
                  horizon.height - 56,
                  Math.max(48, horizon.y0 - 22)
                )})`}
              >
                <rect width={98} height={18} rx={4} fill="#0f172a" fillOpacity={0.85} />
                <text x={49} y={12} textAnchor="middle" fill="#ffffff" fontSize={9.5} fontWeight={600}>
                  Close ₹{anchorClose.toFixed(1)}
                </text>
              </g>
            )}

            <circle cx={horizon.x1} cy={horizon.y1} r={7} fill={hColor} fillOpacity={0.18} />
            <circle cx={horizon.x1} cy={horizon.y1} r={4} fill={hColor} />

            <g
              transform={`translate(${Math.max(horizon.x0 + 6, horizon.x1 - 115)}, ${Math.max(
                52,
                horizon.y1 - 30
              )})`}
            >
              <rect width={124} height={22} rx={6} fill="#ffffff" stroke="#cbd5e1" strokeWidth={1} />
              <text x={62} y={14.5} textAnchor="middle" fill="#0f172a" fontSize={10} fontWeight={600}>
                {`${forecastWord} (${(confidence * 100).toFixed(0)}%)`}
              </text>
            </g>
          </svg>
        )}

        <div ref={containerRef} className="w-full min-h-[440px]" />
      </div>
    </div>
  )
}
