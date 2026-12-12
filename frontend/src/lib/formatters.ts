export const COMPANY_NAMES: Record<string, string> = {
  RELIANCE: "Reliance Industries",
  TCS: "Tata Consultancy Services",
  INFY: "Infosys",
  HDFCBANK: "HDFC Bank",
  ICICIBANK: "ICICI Bank",
  SBIN: "State Bank of India",
  BHARTIARTL: "Bharti Airtel",
  ITC: "ITC Limited",
  LT: "Larsen & Toubro",
  AXISBANK: "Axis Bank",
  NIFTY50: "NIFTY 50 Index",
}

export const MODEL_LABELS: Record<string, string> = {
  resnet18: "ResNet18 (Best Overall)",
  cnn: "Custom CNN (Balanced)",
  vit_tiny: "ViT-Tiny (Vision Transformer)",
  vit: "ViT-Base (Experimental)",
  "ResNet18 (Pretrained)": "ResNet18 (Best Overall)",
  "CandlestickCNN (4×4 Spatial)": "Custom CNN (Balanced)",
  "ViT-Tiny (Pretrained)": "ViT-Tiny (Vision Transformer)",
  "CandlestickViT (Scratch)": "ViT-Base (Experimental)",
  "XGBoost TA": "XGBoost (Numbers Only)",
  "Majority (NEUTRAL)": "Baseline (Always Stay Flat)",
}

export const INTERVAL_LABELS: Record<string, string> = {
  "5m": "5 Min",
  "15m": "15 Min",
  "1h": "1 Hour",
  "1d": "1 Day",
}

export function getCompanyName(symbol: string): string {
  return COMPANY_NAMES[symbol] ?? symbol
}

export function getModelLabel(model: string): string {
  return MODEL_LABELS[model] ?? model
}

export function formatPrice(val: number | null | undefined): string {
  if (val == null || Number.isNaN(val)) return "—"
  return `₹${val.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
}

export function formatPct(val: number | null | undefined, alreadyPercent = false): string {
  if (val == null || Number.isNaN(val)) return "—"
  const pct = alreadyPercent ? val : val * 100
  const sign = pct > 0 ? "+" : ""
  return `${sign}${pct.toFixed(2)}%`
}

export function formatTimestamp(ts: string | null | undefined): string {
  if (!ts) return "—"
  const clean = ts.replace("T", " ").replace("+05:30", "").slice(0, 16)
  const dt = new Date(ts)
  if (!Number.isNaN(dt.getTime())) {
    return dt.toLocaleString("en-IN", {
      day: "2-digit",
      month: "short",
      hour: "2-digit",
      minute: "2-digit",
      hour12: true,
    })
  }
  return clean
}

export function isHoldSignal(sig: string | null | undefined): boolean {
  return Boolean(sig && sig.startsWith("HOLD"))
}

export function classPlainText(cls: string | null | undefined): string {
  if (cls === "UP" || cls === "BULLISH") return "Likely to Go UP"
  if (cls === "DOWN" || cls === "BEARISH") return "Likely to Go DOWN"
  if (cls === "NEUTRAL") return "Likely to Stay Flat"
  if (isHoldSignal(cls)) return "Wait (Uncertain)"
  return "—"
}

export function shortClassText(cls: string | null | undefined): string {
  if (cls === "UP" || cls === "BULLISH") return "Go Up"
  if (cls === "DOWN" || cls === "BEARISH") return "Go Down"
  if (cls === "NEUTRAL") return "Stay Flat"
  if (isHoldSignal(cls)) return "Wait"
  return "—"
}

export function badgeVariantForSignal(
  sig: string | null | undefined
): "bullish" | "bearish" | "neutral" | "hold" {
  if (sig === "UP" || sig === "BULLISH") return "bullish"
  if (sig === "DOWN" || sig === "BEARISH") return "bearish"
  if (isHoldSignal(sig)) return "hold"
  return "neutral"
}
