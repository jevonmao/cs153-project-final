#!/usr/bin/env bash
# Copy all generated plots referenced by the landing page into website/public/plots/.
# Idempotent — re-run any time the source plots regenerate.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/website/public/plots"
mkdir -p "$OUT"

# --- GTO range charts (left column of the gallery) --------------------------
cp "$ROOT/logs/eval/range_charts/range_ALL.png"             "$OUT/range_ALL.png"
cp "$ROOT/logs/eval/range_charts/range_SB_FIRST_ACTION.png" "$OUT/range_SB_FIRST_ACTION.png"
cp "$ROOT/logs/eval/range_charts/range_BB_VS_SB_RAISE.png"  "$OUT/range_BB_VS_SB_RAISE.png"
cp "$ROOT/logs/eval/range_charts/range_SB_VS_BB_3BET.png"   "$OUT/range_SB_VS_BB_3BET.png"
cp "$ROOT/logs/eval/range_charts/range_BB_VS_SB_4BET.png"   "$OUT/range_BB_VS_SB_4BET.png"
cp "$ROOT/logs/eval/range_charts/range_BB_VS_SB_LIMP.png"   "$OUT/range_BB_VS_SB_LIMP.png"

# --- model-implicit range charts (right column) -----------------------------
# Note: model side has no range_ALL (only per-spot variants).
cp "$ROOT/logs/eval/range_charts_model/range_SB_FIRST_ACTION.png" "$OUT/model_range_SB_FIRST_ACTION.png"
cp "$ROOT/logs/eval/range_charts_model/range_BB_VS_SB_RAISE.png"  "$OUT/model_range_BB_VS_SB_RAISE.png"
cp "$ROOT/logs/eval/range_charts_model/range_SB_VS_BB_3BET.png"   "$OUT/model_range_SB_VS_BB_3BET.png"
cp "$ROOT/logs/eval/range_charts_model/range_BB_VS_SB_4BET.png"   "$OUT/model_range_BB_VS_SB_4BET.png"
cp "$ROOT/logs/eval/range_charts_model/range_BB_VS_SB_LIMP.png"   "$OUT/model_range_BB_VS_SB_LIMP.png"

# --- comparison overlays ----------------------------------------------------
cp "$ROOT/logs/eval/range_charts_model/compare_ALL.png"             "$OUT/compare_ALL.png"
cp "$ROOT/logs/eval/range_charts_model/compare_SB_FIRST_ACTION.png" "$OUT/compare_SB_FIRST_ACTION.png"
cp "$ROOT/logs/eval/range_charts_model/compare_BB_VS_SB_RAISE.png"  "$OUT/compare_BB_VS_SB_RAISE.png"
cp "$ROOT/logs/eval/range_charts_model/compare_SB_VS_BB_3BET.png"   "$OUT/compare_SB_VS_BB_3BET.png"
cp "$ROOT/logs/eval/range_charts_model/compare_BB_VS_SB_4BET.png"   "$OUT/compare_BB_VS_SB_4BET.png"
cp "$ROOT/logs/eval/range_charts_model/compare_BB_VS_SB_LIMP.png"   "$OUT/compare_BB_VS_SB_LIMP.png"

# --- preflop tool delta charts ---------------------------------------------
cp "$ROOT/logs/eval/range_charts_model/tool_improvement.png" "$OUT/tool_improvement.png"
cp "$ROOT/logs/eval/range_charts_model/tool_freq_match.png"  "$OUT/tool_freq_match.png"

echo "Synced $(ls "$OUT" | wc -l | tr -d ' ') files into $OUT"
