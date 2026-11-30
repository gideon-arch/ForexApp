# core/impulse.py
# v5.16.0 — BIG-CANDLE (impulse) detector. ALERT-ONLY: signals have no buttons and no route to
# the execution queue; results are tracked under their own tag (BIG_CANDLE) so the stats can
# show whether chasing these moves actually pays.
#
# WHY IT EXISTS: the main strategy waits for the 15m / 5m / 1m layers to agree, and the S/R entry
# rule only allows entries sitting on a level, so a sudden one-way candle (a CPI-style spike) is
# skipped by design. This reports exactly those candles — right after they close.
#
# IMPORTANT: it can only ever act AFTER the big candle has closed (nothing can see a candle's
# close before it happens). It is a CHASING setup, and huge candles often exhaust — that is
# exactly what the tracker is there to measure.
#
# THE RULES (mine — adjustable by settings):
#   A completed candle counts as a BIG CANDLE when ALL of these hold:
#     1. range (high - low) >= 2.5 x ATR(14) measured on the candles BEFORE it   (IMPULSE_MIN_RANGE_ATR)
#     2. body >= 65% of the range            (a decisive candle, not a long-wicked indecision bar)
#     3. it closes in the top 25% of its range (up candle) or the bottom 25% (down candle)
#     4. volume >= 1.5 x the average of the previous 20 candles — skipped when the feed has no volume   (IMPULSE_MIN_VOL_MULT)
#   Direction = the candle's direction (continuation).
#   Entry = its close | Stop = the MIDDLE of the candle (if price gives back half the thrust,
#   the thrust failed) | Target = 2R.
#   Only the FIRST big candle of a cascade fires: if a same-direction big candle happened in the
#   previous 6 candles, this one is reported as "continuation" and skipped.
#   Skipped too when the stop is under 0.3 x or over 4 x ATR away.
#
# Only completed candles are used (the forming one is dropped), so nothing repaints.

import numpy as np
import pandas as pd
from typing import Dict, Optional

from .gainz_arbm import atr_rma, _naive_utc


def evaluate(df: Optional[pd.DataFrame], now, *, timeframe_min: float, min_range_atr: float = 2.5, min_body: float = 0.65,
             min_close_pos: float = 0.75, min_vol_mult: float = 1.5, cooldown_bars: int = 6, max_age_min: float = 10.0,
             min_risk_atr: float = 0.3, max_risk_atr: float = 4.0, tp_r: float = 2.0) -> Dict:
    """status = no_data | no_event | continuation | stale | too_tight | too_wide | signal"""
    if df is None or len(df) < 60:
        return {"status": "no_data", "why": "not enough candles"}
    d = df.iloc[:-1].reset_index(drop=True)                       # completed candles only
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = d["volume"].to_numpy(float) if "volume" in d else np.zeros(len(d))
    n = len(c)
    atr = atr_rma(h, l, c, 14)

    def big(i: int) -> int:
        if i < 1 or not np.isfinite(atr[i - 1]) or atr[i - 1] <= 0:
            return 0
        rng = h[i] - l[i]
        if rng <= 0 or rng < min_range_atr * atr[i - 1]:
            return 0
        if abs(c[i] - o[i]) < min_body * rng:
            return 0
        up = c[i] > o[i] and (c[i] - l[i]) / rng >= min_close_pos
        dn = c[i] < o[i] and (h[i] - c[i]) / rng >= min_close_pos
        if not (up or dn):
            return 0
        if min_vol_mult > 0 and i >= 20 and v[i] > 0:
            avg = v[i - 20:i].mean()
            if avg > 0 and v[i] < min_vol_mult * avg:
                return 0
        return 1 if up else -1

    last = n - 1
    direction = big(last)
    if direction == 0:
        return {"status": "no_event"}
    ts = pd.Timestamp(d["timestamp"].iloc[-1])
    bar_close = ts + pd.Timedelta(minutes=timeframe_min)
    age = (_naive_utc(now) - bar_close).total_seconds() / 60.0
    a = float(atr[last - 1])
    rng = float(h[last] - l[last])
    entry = float(c[last])
    mid = float((h[last] + l[last]) / 2)
    risk = abs(entry - mid)
    avg_v = float(v[last - 20:last].mean()) if last >= 20 else 0.0
    out = {"direction": "BUY" if direction == 1 else "SELL", "entry": entry, "sl": mid, "bar_ts": ts.isoformat(), "bar_close": bar_close.isoformat(),
           "age_min": round(age, 1), "atr": a, "range_atr": round(rng / a, 2), "risk": risk, "risk_atr": round(risk / a, 2)}
    if any(big(j) == direction for j in range(max(1, last - cooldown_bars), last)):
        return {**out, "status": "continuation"}
    if age > max_age_min:
        return {**out, "status": "stale"}
    if risk < min_risk_atr * a:
        return {**out, "status": "too_tight"}
    if risk > max_risk_atr * a:
        return {**out, "status": "too_wide"}
    tp = entry + direction * tp_r * risk
    body = abs(c[last] - o[last]) / rng
    pos = ((c[last] - l[last]) if direction == 1 else (h[last] - c[last])) / rng
    vol_line = f"Volume {v[last] / avg_v:.1f}x the recent average" if (v[last] > 0 and avg_v > 0) else "Volume not available on this feed"
    out.update(status="signal", tp=float(tp), tp_pick=f"{tp_r:g}R", sl_note="middle of the big candle",
               lines=[f"Big {'up' if direction == 1 else 'down'} candle: {out['range_atr']}x ATR in size, {body:.0%} body, closed {pos * 100:.0f}% of the way toward its {'high' if direction == 1 else 'low'}",
                      vol_line,
                      "This is a continuation (chasing) setup — it is being tracked to see if it pays"],
               context={"range_atr": out["range_atr"], "body_pct": round(body * 100, 1), "close_pos_pct": round(pos * 100, 1),
                        "vol_mult": round(v[last] / avg_v, 2) if (v[last] > 0 and avg_v > 0) else None})
    return out