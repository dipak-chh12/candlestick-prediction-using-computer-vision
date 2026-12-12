import type { CandleBar } from "@/components/CandlestickChart"

export type SignalClass = "UP" | "DOWN" | "NEUTRAL"
export type AppMode = "replay" | "live"
export type HistoryFilter = "all" | "correct" | "missed" | "pending"

export interface MarketStatus {
  is_open: boolean
  label: string
  ist_now: string
}

export interface MetaResponse {
  stocks: string[]
  intervals: string[]
  recommended_interval: string
  models: string[]
  default_model: string | null
  default_conf_threshold: number
  market_status: MarketStatus
}

export interface ReplayRangeResponse {
  key: string
  min_idx: number
  max_idx: number
  default_idx: number
  earliest_test_ts: string
  latest_test_ts: string
}

export interface PredictionDetail {
  symbol: string
  ticker: string
  interval: string
  model_name: string
  mode: AppMode
  window_start_timestamp: string
  window_end_timestamp: string
  target_timestamp: string
  last_close: number
  bar_change_pct: number
  atr14_prev: number
  rsi14_prev: number
  ema9_prev: number
  ma20_prev: number
  predicted_class: SignalClass
  gated_signal: string
  confidence: number
  probabilities: {
    UP: number
    NEUTRAL: number
    DOWN: number
  }
  detected_patterns: string[]
  actual_close: number | null
  actual_return: number | null
  actual_class: SignalClass | null
  is_correct: boolean | null
}

export interface PredictionExplanation {
  summary: string
  trend_note: string
  rsi_note: string
  gate_note: string
  patterns_note: string
}

export interface PredictResponse {
  inference_ms: number
  market_status: MarketStatus
  prediction: PredictionDetail
  explanation: PredictionExplanation
  candles: CandleBar[]
  chart_image: string
  gradcam_image: string | null
  chart_image_light?: string | null
  gradcam_image_light?: string | null
}

export interface HistoryRow {
  id?: number
  created_at: string
  mode: string
  symbol: string
  interval: string
  model_name: string
  window_end_ts: string
  target_ts?: string
  last_close: number
  predicted_class: SignalClass
  confidence: number
  actual_close: number | null
  actual_return: number | null
  actual_class: SignalClass | null
  is_correct: number | boolean | null
}

export interface HistoryResponse {
  total: number
  scored: number
  hit_rate: number | null
  rows: HistoryRow[]
}

export interface BenchmarkRow {
  key: string
  model: string
  kind: string
  accuracy: number
  balanced_accuracy: number
  macro_f1: number
  directional_accuracy: number | null
  top25_accuracy: number | null
}

export interface BenchmarksResponse {
  interval: string
  dataset?: {
    test_samples?: number
    train_samples?: number
    val_samples?: number
    stocks?: number
  }
  summary: BenchmarkRow[]
  confusion_matrices?: Record<string, number[][]>
}
