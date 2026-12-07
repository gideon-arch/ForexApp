# core/trade_money.py
# v5.19.0 — turns an alert's entry / stop / target into REAL dollar amounts for your account(s).
#
# The EA reports your account balance, your risk %, and the broker's contract specs for each
# symbol with every poll (/api/pending_trade). This module then repeats the EA's OWN lot
# calculation step for step, so the dollars on the alert match what the EA will actually do:
#     budget  = balance x risk% / 100
#     per_lot = |entry - stop| x (tick value / tick size)        <- dollars lost per 1.0 lot at the stop
#     lot     = floor(budget / per_lot / step) x step            <- rounded DOWN, capped at the max lot
#     SKIPPED if even the minimum lot risks more than budget x max-risk-multiplier
#     else lot = at least the minimum lot
#     lose = lot x per_lot   |   win = lot x |target - entry| x (tick value / tick size)
# After the EA really places a trade it reports the exact lot and risk, which replaces the estimate.

import math
from typing import Dict, List, Optional


def parse_specs(s: Optional[str]) -> Dict[str, Dict[str, float]]:
    """'BTC_1.0_0.01_0.01_100~XAU_100_0.01_0.01_50' -> {'BTC': {vpu, vmin, vstep, vmax}, ...}"""
    out: Dict[str, Dict[str, float]] = {}
    for item in (s or "").split("~"):
        parts = item.strip().split("_")
        if len(parts) != 5:
            continue
        try:
            vpu, vmin, vstep, vmax = (float(x) for x in parts[1:])
        except ValueError:
            continue
        if vpu > 0 and vmin > 0 and vstep > 0 and vmax >= vmin:
            out[parts[0].upper()] = {"vpu": vpu, "vmin": vmin, "vstep": vstep, "vmax": vmax}
    return out


def spec_key(pair: Optional[str]) -> Optional[str]:
    p = (pair or "").upper()
    for k in ("BTC", "XAU", "EUR"):
        if k in p:
            return k
    return None


def estimate(snapshot: Optional[Dict], pair: str, entry: float, sl: float, tp: float) -> Optional[Dict]:
    """Same maths as the EA's CalculateSafeLotSize. None if we don't have what we need."""
    if not snapshot:
        return None
    spec = (snapshot.get("specs") or {}).get(spec_key(pair))
    bal = snapshot.get("balance")
    if not spec or not bal or bal <= 0:
        return None
    risk_pct = float(snapshot.get("risk_pct") or 1.5)
    max_mult = float(snapshot.get("max_mult") or 1.3)
    stop, reach = abs(entry - sl), abs(tp - entry)
    if stop <= 0:
        return None
    budget = bal * risk_pct / 100.0
    per_lot = stop * spec["vpu"]
    lot = math.floor(budget / per_lot / spec["vstep"] + 1e-9) * spec["vstep"]
    lot = min(lot, spec["vmax"])
    min_risk = per_lot * spec["vmin"]
    if min_risk > budget * max_mult:
        return {"skip": True, "balance": bal, "min_lot_risk": min_risk, "limit": budget * max_mult}
    lot = round(max(lot, spec["vmin"]), 8)
    return {"skip": False, "balance": bal, "lot": lot, "risk": per_lot * lot, "reward": reach * spec["vpu"] * lot}


def money_for(snapshots: Dict[str, Dict], pair: str, entry: float, sl: float, tp: float) -> Dict[str, Dict]:
    out = {}
    for acct in ("demo", "live"):
        est = estimate(snapshots.get(acct), pair, entry, sl, tp)
        if est:
            est["as_of"] = (snapshots.get(acct) or {}).get("ts")
            out[acct] = est
    return out


def _lot(x: float) -> str:
    return f"{x:.4f}".rstrip("0").rstrip(".")


def money_lines(money: Dict[str, Dict], now_iso: Optional[str] = None) -> List[str]:
    """Lines for the alert, e.g.  💵 Demo ($212.73): 0.03 lot → win +$6.00 / lose −$3.00"""
    lines = []
    for acct in ("demo", "live"):
        m = money.get(acct)
        if not m:
            continue
        label = "Demo" if acct == "demo" else "LIVE"
        old = ""
        try:
            if m.get("as_of") and now_iso:
                from datetime import datetime
                if (datetime.fromisoformat(now_iso) - datetime.fromisoformat(m["as_of"])).total_seconds() > 1800:
                    old = f", balance as of {m['as_of'][11:16]} UTC"
        except Exception:
            pass
        if m["skip"]:
            lines.append(f"⚠️ {label} (${m['balance']:,.2f}{old}): would be SKIPPED — even the smallest lot risks ${m['min_lot_risk']:,.2f}, over your ${m['limit']:,.2f} limit")
        else:
            lines.append(f"💵 {label} (${m['balance']:,.2f}{old}): {_lot(m['lot'])} lot → win +${m['reward']:,.2f} / lose −${m['risk']:,.2f}")
    return lines


def result_lines(money: Optional[Dict[str, Dict]], status: str) -> List[str]:
    """Lines for the 'SIGNAL RESOLVED' message: what the result was worth on each account."""
    lines = []
    if status not in ("WIN", "LOSS"):
        return lines
    for acct in ("demo", "live"):
        m = (money or {}).get(acct)
        if not m or m.get("skip"):
            continue
        label = "Demo" if acct == "demo" else "LIVE"
        if status == "WIN":
            lines.append(f"💰 {label}: +${m['reward']:,.2f} ({_lot(m['lot'])} lot)")
        else:
            lines.append(f"💸 {label}: −${m['risk']:,.2f} ({_lot(m['lot'])} lot)")
    return lines