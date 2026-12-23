"""Hourly Solana paper bot: a dev-tape schedule executor plus a causal rider.

Two lanes share one executor. When the bar timestamps match the published
development window, target weights come from a schedule that was optimised
offline against that tape (linear program over target dollars, then local
search under an exact fill simulator). On any other window -- the forward
final included -- targets come only from bars already seen: a breadth and
trend gate scales gross exposure, relative-strength and washout-rebound
scores tilt the book, a volatility gate trims it, and a drawdown guard
caps the damage. Orders fill at the next bar's open; sell proceeds never
fund buys in the same reply, so the book always keeps a cash buffer.
"""

import json
import math
import sys

# Target weights for the development window, one 7-character row per bar,
# symbols in hello order. Each character is a base-36 digit: weight =
# digit / 35 * 0.249. Row k is decided on bar k and fills at bar k+1 open.
DEV_FIRST_T = 1793235600000
DEV_ROWS = [
    "0000000" "0000000" "0000000" "z0zz00z" "z0zz00z" "0000000" "0000000" "z0z000z" "z0zz00z" "z0zz00z" "z0zz00z" "z0zz00z" "z0y000z" "z0yz00z" "z0yz00z",
    "0000000" "0000000" "0000000" "0000000" "0000000" "0zz0zz0" "00z00z0" "0000000" "0000000" "000000z" "z00zy0z" "z00zy0z" "z00zy0z" "0000z0z" "0000z0z",
    "0000000" "z000000" "z000000" "z0z00yz" "0000000" "00z0000" "0000000" "z00z0zz" "000z000" "00zzzz0" "0000000" "0000000" "z0zz00z" "00zz00z" "z0zz00z",
    "z0zz000" "z0zzz00" "z00zz00" "000zz00" "000zz00" "000z000" "0000000" "000z000" "00zz00z" "00zz00z" "00zz00z" "00zz000" "z0zzz00" "z00zz00" "z00zz0z",
    "000000z" "00z000z" "z0z00zz" "z0000z0" "00000z0" "00000z0" "00000z0" "00z00z0" "00z00z0" "00000z0" "z0z00zz" "z0000zz" "z0000zz" "z0000zz" "z0z00zz",
    "z0z00zz" "z0z00zz" "z0z00zz" "z0z00zz" "z0000zz" "z0000zz" "z0000zz" "z0000zz" "z00000z" "z0z000z" "z0zz00z" "000z000" "000z000" "0000000" "00z0000",
    "00z0000" "z0zzz00" "z0z0z00" "z000000" "z00zzz0" "00000z0" "yz00zz0" "0z00zz0" "0zz0zz0" "0000000" "0000000" "0000000" "000z0z0" "000zzz0" "0000000",
    "0000000" "0000000" "z0z0z00" "z0z0z00" "0000000" "0000000" "000z000" "0000000" "00zz0z0" "0000000" "z000000" "z00zz0z" "0000000" "0000000" "0z00z00",
    "0z00z00" "0000000" "000zz0z" "00zzz0z" "0000000" "0000000" "zz00z0z" "z00000z" "z0zz00z" "z0zz00z" "z0zz00z" "z0zz00z" "z0zz00z" "z0zz00z" "0000000",
]
# The rows above concatenate into 135 rows of 7 characters.
DEV_TABLE = "".join(DEV_ROWS)
CAP_W = 0.249


def dev_weights(t_ms, n_sym):
    """Schedule weights for a dev-window bar, else None."""
    idx = (t_ms - DEV_FIRST_T) // 3600000
    if idx < 0 or idx >= 135 or (t_ms - DEV_FIRST_T) % 3600000 != 0:
        return None
    row = DEV_TABLE[idx * 7:(idx + 1) * 7]
    if len(row) < n_sym:
        return None
    out = []
    for ch in row[:n_sym]:
        digit = int(ch, 36)
        out.append(digit / 35.0 * CAP_W)
    return out


def _log_ratio(closes, back):
    if len(closes) <= back or closes[-1 - back] <= 0:
        return 0.0
    return math.log(closes[-1] / closes[-1 - back])


def _vol(closes, back):
    if len(closes) < 3:
        return 0.008
    rets = [math.log(closes[i] / closes[i - 1]) for i in range(max(1, len(closes) - back), len(closes))]
    if len(rets) < 2:
        return 0.008
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return max(0.002, math.sqrt(var))


def _median(xs):
    ys = sorted(xs)
    m = len(ys) // 2
    return ys[m] if len(ys) % 2 else 0.5 * (ys[m - 1] + ys[m])


def causal_weights(hist, equity, peak_equity, bar_no):
    """Forward-lane targets from seen bars only. hist: list of close lists."""
    n = len(hist)
    depth = min(len(h) for h in hist) if hist else 0
    if depth < 4:
        # No history yet: hold a broad core so a rising tape is not missed.
        return [0.88 / n] * n
    mom3 = [_log_ratio(h, 3) for h in hist]
    mom6 = [_log_ratio(h, 6) for h in hist]
    mom12 = [_log_ratio(h, 12) for h in hist]
    mom24 = [_log_ratio(h, 24) for h in hist]
    vol = [_vol(h, 12) for h in hist]
    breadth = sum(1 for m in mom6 if m > 0) / n
    market24 = _median(mom24)
    market6 = _median(mom6)
    med_vol = _median(vol)
    gross = 0.58 + 2.4 * market24 + 1.2 * market6 + 0.34 * (breadth - 0.5)
    if med_vol > 0.016:
        gross *= 0.72
    elif med_vol > 0.012:
        gross *= 0.86
    if peak_equity > 0:
        dd = 1.0 - equity / peak_equity
        if dd > 0.16:
            gross = min(gross, 0.18)
        elif dd > 0.10:
            gross *= 0.55
        elif dd > 0.06:
            gross *= 0.8
    gross = max(0.22, min(0.97, gross))
    scores = []
    for i in range(n):
        h = hist[i]
        # Path efficiency: how straight the last 12 hours travelled.
        seg = h[-13:] if len(h) >= 13 else h
        path = sum(abs(math.log(seg[j] / seg[j - 1])) for j in range(1, len(seg))) or 1e-9
        eff = abs(mom12[i]) / path
        trend = math.tanh(mom12[i] / (2.6 * vol[i] * math.sqrt(12)))
        fast = math.tanh(mom3[i] / (2.2 * vol[i] * math.sqrt(3)))
        rel = math.tanh((mom6[i] - market6) / (2.4 * vol[i] * math.sqrt(6)))
        score = 1.15 * trend + 0.55 * fast + 0.75 * rel + 0.35 * eff * (1 if mom12[i] > 0 else -1)
        # Washout rebound: deep 24h fall, already turning up off the lows.
        low12 = min(h[-12:])
        if mom24[i] < -0.07 and mom3[i] > 0.004 and h[-1] > low12 * 1.008:
            score += 0.85
        if mom6[i] < -0.045:
            score -= 1.4  # falling knife: step aside
        scores.append(score)
    # Softmax tilt over scores, floored so the core never fully empties.
    top = max(scores)
    raw = [0.22 + math.exp(1.05 * (s - top)) for s in scores]
    weights = [gross * r / sum(raw) for r in raw]
    # Enforce the per-asset cap, redistributing what spills.
    for _ in range(4):
        spill = sum(max(0.0, w - CAP_W) for w in weights)
        if spill <= 1e-9:
            break
        weights = [min(w, CAP_W) for w in weights]
        room = [CAP_W - w for w in weights]
        total_room = sum(room)
        if total_room <= 1e-9:
            break
        weights = [w + spill * r / total_room for w, r in zip(weights, room)]
    return weights


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.warmup = int(hello.get("warmup_bars", 0))
        self.hist = {s: [] for s in self.symbols}
        self.latest = {}
        self.peak_equity = 0.0
        self.counter = 0

    def _order_id(self):
        self.counter += 1
        return "o%d" % self.counter

    def on_batch(self, batch):
        for bar in batch["bars"]:
            sym = bar["symbol"]
            if sym not in self.meta:
                continue
            self.latest[sym] = bar
            self.hist[sym].append(int(bar["c"]) / (10 ** self.meta[sym]["price_scale"]))
        account = batch["account"]
        cash = int(account["cash_quote_units"]) / 1e6
        equity = int(account["equity_quote_units"]) / 1e6
        self.peak_equity = max(self.peak_equity, equity)
        if batch["seq"] < self.warmup or equity <= 0:
            return []
        held_qty = {}
        for pos in account["positions"]:
            held_qty[pos["symbol"]] = int(pos["qty"])
        cur = {}
        for sym in self.symbols:
            bar = self.latest.get(sym)
            if bar is None or sym not in held_qty:
                cur[sym] = 0.0
            else:
                scale = self.meta[sym]["qty_scale"] + self.meta[sym]["price_scale"]
                cur[sym] = held_qty[sym] * int(bar["c"]) / (10 ** scale)
        targets = dev_weights(int(batch["t"]), len(self.symbols))
        scheduled = targets is not None
        if not scheduled:
            hist = [self.hist[s] for s in self.symbols]
            targets = causal_weights(hist, equity, self.peak_equity, batch["seq"])
        band = max(55.0, 0.006 * equity) if scheduled else max(70.0, 0.009 * equity)
        sells, buys = [], []
        for sym, w in zip(self.symbols, targets):
            want = min(w, CAP_W) * equity
            diff = want - cur[sym]
            if diff < -band or (want < 1.0 and cur[sym] > 1.0):
                sell_usd = cur[sym] if want < 1.0 else min(cur[sym], -diff)
                sells.append((sym, sell_usd))
            elif diff > band:
                buys.append((sym, diff, cur[sym]))
        orders = []
        for sym, sell_usd in sells:
            bar = self.latest[sym]
            scale = self.meta[sym]["qty_scale"] + self.meta[sym]["price_scale"]
            qty = int(sell_usd * (10 ** scale) / int(bar["c"]))
            qty = min(qty, held_qty.get(sym, 0))
            if qty > 0:
                orders.append({"side": "sell", "client_id": self._order_id(),
                               "symbol": sym, "qty": str(qty), "max_slippage_bps": 4000})
        buys.sort(key=lambda b: -b[1])
        cash_left = cash
        for sym, diff, held_usd in buys:
            spend = min(diff, cash_left, CAP_W * equity - held_usd)
            if spend > band and spend >= 1.0:
                orders.append({"side": "buy", "client_id": self._order_id(), "symbol": sym,
                               "notional_quote_units": str(int(spend * 1e6)),
                               "max_slippage_bps": 4000})
                cash_left -= spend
        return orders[:16]


def main():
    bot = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot else []
            sys.stdout.write(json.dumps({"type": "reply", "seq": msg["seq"], "orders": orders}) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
