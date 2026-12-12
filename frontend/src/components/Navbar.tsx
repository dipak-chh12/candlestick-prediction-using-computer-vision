import { Activity, BarChart3, History, Sparkles } from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import type { AppMode, MarketStatus } from "@/types/prediction"

interface NavbarProps {
  activeTab: string
  onTabChange: (tab: string) => void
  mode: AppMode
  onModeChange: (mode: AppMode) => void
  marketStatus?: MarketStatus
}

export function Navbar({
  activeTab,
  onTabChange,
  mode,
  onModeChange,
  marketStatus,
}: NavbarProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/95 backdrop-blur">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-600 text-white shadow-xs">
            <Activity className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-base font-bold tracking-tight text-slate-900">
              Candlestick Prediction Project
            </h1>
            <p className="text-[11px] text-slate-500">
              Visual Chart Reader for Indian Stocks (NSE)
            </p>
          </div>
        </div>

        <Tabs value={activeTab} onValueChange={onTabChange} className="w-auto">
          <TabsList className="bg-slate-100/90">
            <TabsTrigger value="demo" className="gap-1.5 px-3">
              <Sparkles className="h-3.5 w-3.5" />
              <span>Live &amp; Replay</span>
            </TabsTrigger>
            <TabsTrigger value="history" className="gap-1.5 px-3">
              <History className="h-3.5 w-3.5" />
              <span>Past Predictions</span>
            </TabsTrigger>
            <TabsTrigger value="accuracy" className="gap-1.5 px-3">
              <BarChart3 className="h-3.5 w-3.5" />
              <span>Model Accuracy</span>
            </TabsTrigger>
          </TabsList>
        </Tabs>

        <div className="flex items-center gap-2.5">
          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-xs font-medium">
            <button
              type="button"
              onClick={() => onModeChange("replay")}
              className={`rounded-md px-3 py-1.5 transition-colors cursor-pointer ${
                mode === "replay"
                  ? "bg-white text-slate-900 shadow-2xs font-semibold"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Past Replay
            </button>
            <button
              type="button"
              onClick={() => onModeChange("live")}
              className={`rounded-md px-3 py-1.5 transition-colors cursor-pointer ${
                mode === "live"
                  ? "bg-emerald-600 text-white shadow-2xs font-semibold"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Live Market
            </button>
          </div>

          {marketStatus && (
            <Badge
              variant={marketStatus.is_open ? "bullish" : "neutral"}
              className="hidden md:inline-flex"
            >
              <span
                className={`mr-1.5 h-1.5 w-1.5 rounded-full ${
                  marketStatus.is_open ? "bg-emerald-500 animate-pulse" : "bg-slate-400"
                }`}
              />
              {marketStatus.label}
            </Badge>
          )}
        </div>
      </div>
    </header>
  )
}
