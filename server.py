#!/usr/bin/env python3
"""
WinGo 24/7 Live Collector, 17-Model Predictor & Honest Accuracy Tracker.
Pure Python stdlib — zero external dependencies.
Runs on http://127.0.0.1:8787 and persists all draws & locked pre-draw predictions to SQLite.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "wingo.db"
HTML_PATH = BASE_DIR / "live.html"

HOST = "127.0.0.1"
PORT = int(os.environ.get("WINGO_PORT", "8787"))

GAMES = [
    {"id": "WinGo_30S", "label": "30S", "title": "WinGo 30S", "period_ms": 30_000,
     "url": "https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json"},
    {"id": "WinGo_1M",  "label": "1M",  "title": "WinGo 1M",  "period_ms": 60_000,
     "url": "https://draw.ar-lottery01.com/WinGo/WinGo_1M/GetHistoryIssuePage.json"},
    {"id": "WinGo_3M",  "label": "3M",  "title": "WinGo 3M",  "period_ms": 180_000,
     "url": "https://draw.ar-lottery01.com/WinGo/WinGo_3M/GetHistoryIssuePage.json"},
    {"id": "WinGo_5M",  "label": "5M",  "title": "WinGo 5M",  "period_ms": 300_000,
     "url": "https://draw.ar-lottery01.com/WinGo/WinGo_5M/GetHistoryIssuePage.json"},
]
GAME_MAP = {g["id"]: g for g in GAMES}

BASE_MODELS = [
    "markov1", "markov2", "markov3", "ngram", "digit2size",
    "dragon", "mirror", "streak_flip", "sum_rule", "parity_oeo",
    "chop_trend", "balance", "momentum", "logreg", "knn_seq", "knn_multi", "exp_smooth",
    "exp_decay13", "maj3", "maj5",
]

ALL_MODELS = [
    {"id": "top5_vote",   "name": "Top-5 Vote",   "desc": "Weighted majority of only the top 5 live-performing models (prunes weak ones)"},
    {"id": "auto_best",   "name": "Auto Best",    "desc": "Follows the highest-scoring live model (excluding Random) on this period"},
    {"id": "meta_hedge",  "name": "Meta Hedge",   "desc": "Self-weighting ensemble across all 20 base models"},
    {"id": "meta_bayes",  "name": "Meta Bayes",   "desc": "Bayesian model averaging scored by rolling log-loss"},
    {"id": "knn_multi",   "name": "kNN Multi",    "desc": "Multi-scale kNN averaging windows 4, 6 & 8 draws"},
    {"id": "knn_seq",     "name": "kNN Pattern",  "desc": "Finds k=7 closest past 6-draw windows by similarity"},
    {"id": "exp_smooth",  "name": "EMA Cross",    "desc": "Fast vs slow exponential smoothing trend crossover"},
    {"id": "exp_decay13", "name": "Decay 1.3x",   "desc": "Last-15 draws weighted 1.3^(k-i) (from AI Panel file)"},
    {"id": "maj3",        "name": "Last-3 Maj",   "desc": "Majority of last 3 draws (from 3LEVEL file)"},
    {"id": "maj5",        "name": "Last-5 Maj",   "desc": "Majority of last 5 draws (from System file)"},
    {"id": "logreg",      "name": "ML LogReg",    "desc": "Online L2 Logistic Regression (SGD on 12 features)"},
    {"id": "ngram",       "name": "N-Gram",       "desc": "Matches 5->4->3->2 step sequence across full DB"},
    {"id": "markov3",     "name": "Markov-3",     "desc": "3rd-order Big/Small transition"},
    {"id": "markov2",     "name": "Markov-2",     "desc": "2nd-order Big/Small transition"},
    {"id": "markov1",     "name": "Markov-1",     "desc": "1st-order Big/Small transition"},
    {"id": "digit2size",  "name": "Digit->Size",  "desc": "Previous digit 0-9 -> next Big/Small"},
    {"id": "dragon",      "name": "Dragon",       "desc": "Rides active streaks (trend following)"},
    {"id": "mirror",      "name": "Mirror",       "desc": "Ping-pong alternation & symmetry detector"},
    {"id": "streak_flip", "name": "Streak Flip",  "desc": "Bets opposite after long streaks"},
    {"id": "sum_rule",    "name": "Sum Rule",     "desc": "Last-3 digit sum threshold transition"},
    {"id": "parity_oeo",  "name": "OEO Parity",   "desc": "Odd/Even 2-step parity transition"},
    {"id": "chop_trend",  "name": "Chop/Trend",   "desc": "Adapts to alternation vs repeat regimes"},
    {"id": "balance",     "name": "Balance",      "desc": "Balances Big vs Small across 12/36/120/all"},
    {"id": "momentum",    "name": "Momentum",     "desc": "Recent weighted Big/Small lean"},
    {"id": "random",      "name": "Random",       "desc": "Fair coin-flip baseline for honest comparison"},
]

MODEL_ORDER = [m["id"] for m in ALL_MODELS]
STATE_LOCK = threading.Lock()
RUNTIME_STATUS: Dict[str, Dict] = {
    g["id"]: {"last_sync": 0.0, "last_error": None, "current_period": None, "latest_issue": None}
    for g in GAMES
}
STARTED_AT = time.time()


def get_size(d: int) -> str:
    return "Big" if d >= 5 else "Small"


def get_color(d: int) -> str:
    return "Green" if (d % 2 == 1) else "Red"


def has_violet(d: int) -> bool:
    return d in (0, 5)


def clamp_p(p: float) -> float:
    return max(0.18, min(0.82, p))


def logit(p: float) -> float:
    p = clamp_p(p)
    return math.log(p / (1.0 - p))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 30.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -30.0))
    return z / (1.0 + z)


def add_period(issue: str, delta: int) -> str:
    if not issue.isdigit():
        return issue
    val = int(issue) + delta
    return str(max(0, val)).zfill(len(issue))


def stable_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=4).digest(), "big")


def utc_today_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d")


def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False, timeout=15)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS draws (
            game TEXT NOT NULL,
            issue TEXT NOT NULL,
            number INTEGER NOT NULL,
            color TEXT,
            ts REAL NOT NULL,
            PRIMARY KEY (game, issue)
        );
        CREATE INDEX IF NOT EXISTS idx_draws_game_issue ON draws(game, issue);

        CREATE TABLE IF NOT EXISTS predictions (
            game TEXT NOT NULL,
            issue TEXT NOT NULL,
            model TEXT NOT NULL,
            pred_size TEXT NOT NULL,
            p_big REAL NOT NULL,
            pred_color TEXT NOT NULL,
            pred_digit INTEGER NOT NULL,
            actual_number INTEGER,
            size_hit INTEGER,
            color_hit INTEGER,
            digit_hit INTEGER,
            created_ts REAL NOT NULL,
            PRIMARY KEY (game, issue, model)
        );
        CREATE INDEX IF NOT EXISTS idx_preds_game_issue ON predictions(game, issue);
        CREATE INDEX IF NOT EXISTS idx_preds_game_model ON predictions(game, model);
        """
    )
    conn.commit()
    return conn


def fetch_digits(conn: sqlite3.Connection, game_id: str) -> List[Tuple[str, int, str]]:
    rows = conn.execute(
        "SELECT issue, number, COALESCE(color, '') FROM draws WHERE game=? ORDER BY length(issue), issue",
        (game_id,),
    ).fetchall()
    return [(r[0], int(r[1]), r[2]) for r in rows]


def compute_base_probs(digits: List[int], sizes: List[int], ln: int, lr_w: List[float]) -> Tuple[Dict[str, float], List[float]]:
    last_d = digits[ln - 1]
    last_s = sizes[ln - 1]
    prev2 = sizes[ln - 2] if ln >= 2 else -1
    prev3 = sizes[ln - 3] if ln >= 3 else -1

    m1_b = m1_s = 0
    m2_b = m2_s = 0
    m3_b = m3_s = 0
    d2_b = d2_s = 0

    big_all = big_12 = big_36 = big_120 = 0
    w_big = w_tot = 0.0
    switches = switch_den = 0

    mom_start = max(0, ln - 24)
    chop_start = max(1, ln - 18)

    for i in range(ln):
        s = sizes[i]
        big_all += s
        if i >= ln - 12:
            big_12 += s
        if i >= ln - 36:
            big_36 += s
        if i >= ln - 120:
            big_120 += s
        if i >= mom_start:
            w = 1.0 + (i - mom_start) / 12.0
            w_big += s * w
            w_tot += w
        if i >= chop_start:
            if s != sizes[i - 1]:
                switches += 1
            switch_den += 1
        if i < ln - 1:
            nxt = sizes[i + 1]
            if s == last_s:
                if nxt:
                    m1_b += 1
                else:
                    m1_s += 1
            if digits[i] == last_d:
                if nxt:
                    d2_b += 1
                else:
                    d2_s += 1
            if i >= 1 and prev2 != -1 and sizes[i - 1] == prev2 and s == last_s:
                if nxt:
                    m2_b += 1
                else:
                    m2_s += 1
            if i >= 2 and prev3 != -1 and sizes[i - 2] == prev3 and sizes[i - 1] == prev2 and s == last_s:
                if nxt:
                    m3_b += 1
                else:
                    m3_s += 1

    # N-Gram 5 -> 4 -> 3 -> 2
    ng_b = ng_s = 0.0
    ng_found = False
    for L in (5, 4, 3, 2):
        if ln <= L:
            continue
        target = sizes[ln - L:ln]
        wb = ws = 0.0
        hits = 0
        limit = ln - L
        for i in range(limit):
            if sizes[i:i + L] == target:
                hits += 1
                rw = 0.5 + 0.5 * (i / max(1, limit))
                if sizes[i + L] == 1:
                    wb += rw
                else:
                    ws += rw
        if hits >= 1:
            ng_b, ng_s = wb, ws
            ng_found = True
            break

    # Streak
    streak = 0
    for i in range(ln - 1, -1, -1):
        if sizes[i] == last_s:
            streak += 1
        else:
            break

    # Mirror / Ping-Pong & palindrome block
    alt_len = 1
    for i in range(ln - 1, 0, -1):
        if sizes[i] != sizes[i - 1]:
            alt_len += 1
        else:
            break
    mirror_target = 1 - last_s
    mirror_strong = alt_len >= 3
    if ln >= 4:
        a, b, c, d = sizes[ln - 4], sizes[ln - 3], sizes[ln - 2], last_s
        if b == c and a != d:
            mirror_target = a
            mirror_strong = True
    p_mirror = (0.66 if mirror_target == 1 else 0.34) if mirror_strong else (0.54 if mirror_target == 1 else 0.46)

    # Dragon trend rider
    p_dragon = clamp_p(0.52 + min(streak - 1, 4) * 0.065) if last_s == 1 else clamp_p(0.48 - min(streak - 1, 4) * 0.065)

    # Streak Flip (mean reversion)
    p_flip = clamp_p(0.47 - max(0, streak - 1) * 0.08) if last_s == 1 else clamp_p(0.53 + max(0, streak - 1) * 0.08)

    # Sum rule (last-3 sum >= 14)
    sum_b = sum_s = 0
    last_sum_bin = 1 if (ln >= 3 and (digits[ln - 1] + digits[ln - 2] + digits[ln - 3]) >= 14) else (1 if last_d >= 5 else 0)
    for i in range(2, ln - 1):
        sb = 1 if (digits[i] + digits[i - 1] + digits[i - 2]) >= 14 else 0
        if sb == last_sum_bin:
            if sizes[i + 1] == 1:
                sum_b += 1
            else:
                sum_s += 1
    p_sum = clamp_p((sum_b + 1.5) / (sum_b + sum_s + 3.0))

    # OEO / EEO parity transition
    p1 = last_d % 2
    p2 = (digits[ln - 2] % 2) if ln >= 2 else -1
    par_b = par_s = 0
    for i in range(1, ln - 1):
        if (digits[i] % 2) == p1 and (p2 == -1 or (digits[i - 1] % 2) == p2):
            if sizes[i + 1] == 1:
                par_b += 1
            else:
                par_s += 1
    p_parity = clamp_p((par_b + 1.5) / (par_b + par_s + 3.0))

    # Chop/Trend regime
    sw_rate = (switches / switch_den) if switch_den >= 4 else 0.5
    chop_edge = (sw_rate - 0.5) * 0.6
    p_chop = clamp_p(0.5 - chop_edge) if last_s == 1 else clamp_p(0.5 + chop_edge)

    # Multi-window balance
    r12 = big_12 / min(ln, 12)
    r36 = big_36 / min(ln, 36)
    r120 = big_120 / min(ln, 120)
    r_all = big_all / ln
    p_bal = clamp_p(0.5 + (0.5 - (0.35 * r12 + 0.30 * r36 + 0.20 * r120 + 0.15 * r_all)) * 0.75)

    p_mom = clamp_p((w_big + 1.5) / (w_tot + 3.0)) if w_tot > 0 else 0.5

    # Features for online Logistic Regression (12 features)
    def sat(off: int) -> float:
        return (1.0 if sizes[ln - off] == 1 else -1.0) if ln - off >= 0 else 0.0

    sum3 = ((digits[ln - 1] + digits[ln - 2] + digits[ln - 3]) / 27.0 - 0.5) * 2.0 if ln >= 3 else 0.0
    feats = [
        1.0,
        sat(1), sat(2), sat(3), sat(4), sat(5),
        (last_d - 4.5) / 4.5,
        1.0 if p1 == 1 else -1.0,
        min(streak, 6) / 6.0 * (1.0 if last_s == 1 else -1.0),
        sum3,
        (sw_rate - 0.5) * 2.0,
        (r12 - 0.5) * 2.0,
    ]
    z = sum(lr_w[j] * feats[j] for j in range(len(feats)))
    p_lr = clamp_p(sigmoid(z))

    # kNN Sequence Matcher (k=7 closest past 6-draw windows by normalized digit + size distance)
    p_knn = 0.5
    win_k = 6
    if ln > win_k + 3:
        cur_vec = [(digits[ln - win_k + j] / 9.0, float(sizes[ln - win_k + j])) for j in range(win_k)]
        dists = []
        limit_knn = ln - win_k
        scan_start = max(0, limit_knn - 260)  # cap window for fast mobile polling
        for i in range(scan_start, limit_knn):
            dist_sq = 0.0
            for j in range(win_k):
                dd = (digits[i + j] / 9.0) - cur_vec[j][0]
                ds = float(sizes[i + j]) - cur_vec[j][1]
                dist_sq += dd * dd * 0.7 + ds * ds * 1.3
            dists.append((dist_sq, sizes[i + win_k]))
        dists.sort(key=lambda x: x[0])
        top_k = dists[:7]
        wb_k = ws_k = 0.0
        for d_sq, nxt_s in top_k:
            w = 1.0 / (0.25 + d_sq)
            if nxt_s == 1:
                wb_k += w
            else:
                ws_k += w
        p_knn = clamp_p((wb_k + 1.0) / (wb_k + ws_k + 2.0))

    # Multi-scale kNN ensemble (windows 4, 6, 8 with k=5, 9, 13)
    knn_multi_parts = []
    for wk, kk in ((4, 5), (6, 9), (8, 13)):
        if ln <= wk + 4:
            continue
        cv = [(digits[ln - wk + j] / 9.0, float(sizes[ln - wk + j])) for j in range(wk)]
        lim = ln - wk
        sc_start = max(0, lim - 240)
        ds_list = []
        for i in range(sc_start, lim):
            dist_sq = 0.0
            for j in range(wk):
                dd = (digits[i + j] / 9.0) - cv[j][0]
                ds = float(sizes[i + j]) - cv[j][1]
                dist_sq += dd * dd * 0.65 + ds * ds * 1.35
            ds_list.append((dist_sq, sizes[i + wk]))
        ds_list.sort(key=lambda x: x[0])
        wb_m = ws_m = 0.0
        for d_sq, ns in ds_list[:kk]:
            w = 1.0 / (0.2 + d_sq)
            if ns == 1:
                wb_m += w
            else:
                ws_m += w
        knn_multi_parts.append((wb_m + 1.0) / (wb_m + ws_m + 2.0))
    p_knn_multi = clamp_p(sum(knn_multi_parts) / len(knn_multi_parts)) if knn_multi_parts else 0.5

    # EMA Crossover (fast alpha=0.30 vs slow alpha=0.09)
    ema_fast = 0.5
    ema_slow = 0.5
    ema_start = max(0, ln - 60)
    for i in range(ema_start, ln):
        x = float(sizes[i])
        ema_fast = 0.30 * x + 0.70 * ema_fast
        ema_slow = 0.09 * x + 0.91 * ema_slow
    p_ema = clamp_p(0.5 + (ema_fast - ema_slow) * 0.85)

    # Extracted from uploaded files (honest probabilities, no fake 100% confidence)
    # 1) Decay 1.3x over last 15 draws (from AI Panel file)
    lb = min(15, ln)
    d13_b = d13_s = 0.0
    for idx in range(lb):
        w = 1.3 ** (lb - idx)
        if sizes[ln - 1 - idx] == 1:
            d13_b += w
        else:
            d13_s += w
    p_d13 = clamp_p(d13_b / (d13_b + d13_s)) if (d13_b + d13_s) > 0 else 0.5

    # 2) Last-3 Majority (from 3LEVEL file)
    l3_win = sizes[max(0, ln - 3):ln]
    p_maj3 = clamp_p((sum(l3_win) + 1.0) / (len(l3_win) + 2.0)) if l3_win else 0.5

    # 3) Last-5 Majority (from System file)
    l5_win = sizes[max(0, ln - 5):ln]
    p_maj5 = clamp_p((sum(l5_win) + 1.0) / (len(l5_win) + 2.0)) if l5_win else 0.5

    probs = {
        "markov1":     clamp_p((m1_b + 1.5) / (m1_b + m1_s + 3.0)),
        "markov2":     clamp_p((m2_b + 1.5) / (m2_b + m2_s + 3.0)),
        "markov3":     clamp_p((m3_b + 1.5) / (m3_b + m3_s + 3.0)),
        "ngram":       clamp_p((ng_b + 1.2) / (ng_b + ng_s + 2.4)) if ng_found else 0.5,
        "digit2size":  clamp_p((d2_b + 1.5) / (d2_b + d2_s + 3.0)),
        "dragon":      p_dragon,
        "mirror":      p_mirror,
        "streak_flip": p_flip,
        "sum_rule":    p_sum,
        "parity_oeo":  p_parity,
        "chop_trend":  p_chop,
        "balance":     p_bal,
        "momentum":    p_mom,
        "logreg":      p_lr,
        "knn_seq":     p_knn,
        "knn_multi":   p_knn_multi,
        "exp_smooth":  p_ema,
        "exp_decay13": p_d13,
        "maj3":        p_maj3,
        "maj5":        p_maj5,
    }
    return probs, feats


def pick_color_and_digit(digits: List[int], pred_size: str, issue: str) -> Tuple[str, int]:
    n = len(digits)
    if n == 0:
        return "Green", 5
    last_d = digits[-1]
    last_c = get_color(last_d)
    g_after = r_after = g_tot = r_tot = 0
    freq = [0] * 10
    d_next = [0] * 10
    for i, d in enumerate(digits):
        freq[d] += 1
        if i >= n - 30:
            if get_color(d) == "Green":
                g_tot += 1
            else:
                r_tot += 1
        if i < n - 1:
            if get_color(d) == last_c:
                if get_color(digits[i + 1]) == "Green":
                    g_after += 1
                else:
                    r_after += 1
            if d == last_d:
                d_next[digits[i + 1]] += 1
    p_green = 0.55 * ((g_after + 1.5) / (g_after + r_after + 3.0)) + 0.45 * ((r_tot + 1.5) / (g_tot + r_tot + 3.0))
    pred_color = "Green" if p_green >= 0.5 else "Red"
    max_f = max(freq) or 1
    seed = stable_hash(f"{issue}:{n}")
    candidates = []
    for d in range(10):
        score = (
            d_next[d] * 1.6
            + (max_f - freq[d]) * 0.25
            + (2.0 if get_size(d) == pred_size else 0.0)
            + (1.2 if get_color(d) == pred_color else 0.0)
        )
        candidates.append((score, -((d + seed) % 10), d))
    candidates.sort(reverse=True)
    for _, _, d in candidates:
        if get_size(d) == pred_size and get_color(d) == pred_color:
            return pred_color, d
    return pred_color, candidates[0][2]


def wilson_score(hits: int, total: int, z: float = 1.0) -> float:
    """Lower bound of Wilson score interval (penalizes tiny lucky samples fairly)."""
    if total <= 0:
        return 0.0
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = p + (z * z) / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return (center - margin) / denom


def generate_all_predictions(
    rows: List[Tuple[str, int, str]],
    next_issue: str,
    live_recent_scores: Dict[str, Tuple[int, int]] | None = None,
) -> Dict[str, Dict]:
    digits = [r[1] for r in rows]
    sizes = [1 if d >= 5 else 0 for d in digits]
    n = len(digits)

    if n == 0:
        return {}

    # Replay up to last 220 rounds to learn online Hedge weights, Bayesian scores, and LogReg weights
    hedge_w = {m: 1.0 for m in BASE_MODELS}
    log_post = {m: 0.0 for m in BASE_MODELS}
    lr_w = [0.0] * 12

    start = max(1, n - 220)
    eta = 0.25
    lr = 0.08
    reg = 0.015

    for i in range(start, n):
        probs, feats = compute_base_probs(digits, sizes, i, lr_w)
        y = sizes[i]
        for m in BASE_MODELS:
            p = clamp_p(probs[m])
            ok = (p >= 0.5) == (y == 1)
            hedge_w[m] = 0.96 * hedge_w[m] * math.exp(eta * (1.0 if ok else -1.0)) + 0.04
            # Bayesian log-likelihood with mild forgetting factor
            ll = math.log(p if y == 1 else (1.0 - p))
            log_post[m] = 0.97 * log_post[m] + ll

        err = probs["logreg"] - float(y)
        for j in range(12):
            lr_w[j] -= lr * (err * feats[j] + reg * lr_w[j])

    # Final step using ALL stored draws
    next_probs, _ = compute_base_probs(digits, sizes, n, lr_w)

    # Meta Hedge
    h_sum = sum(hedge_w.values()) or 1.0
    lo_hedge = sum((hedge_w[m] / h_sum) * logit(next_probs[m]) for m in BASE_MODELS)
    p_hedge = clamp_p(sigmoid(lo_hedge))

    # Meta Bayes (softmax over decaying log-likelihoods)
    max_lp = max(log_post.values())
    b_raw = {m: math.exp(max(-20.0, log_post[m] - max_lp)) for m in BASE_MODELS}
    b_sum = sum(b_raw.values()) or 1.0
    p_bayes = clamp_p(sum((b_raw[m] / b_sum) * next_probs[m] for m in BASE_MODELS))

    # Auto Best: follow the top Wilson-score live-graded model (checks base models + meta ensembles)
    best_model = "meta_bayes"
    best_score = -1.0
    candidate_map = dict(next_probs)
    candidate_map["meta_hedge"] = p_hedge
    candidate_map["meta_bayes"] = p_bayes
    if live_recent_scores:
        for m, p_val in candidate_map.items():
            hits, tot = live_recent_scores.get(m, (0, 0))
            if tot >= 1:
                sc = wilson_score(hits, tot, z=0.85)
                if sc > best_score:
                    best_score = sc
                    best_model = m
    p_auto = candidate_map.get(best_model, p_bayes)

    # Top-5 Vote: pruned weighted ensemble of ONLY the top 5 Wilson-scored live-graded models
    scored_base = []
    if live_recent_scores:
        for m in BASE_MODELS:
            hits, tot = live_recent_scores.get(m, (0, 0))
            if tot >= 1:
                sc = wilson_score(hits, tot, z=0.85)
                scored_base.append((sc, m))
    scored_base.sort(reverse=True)
    top5 = scored_base[:5]
    if top5:
        lo_t5 = 0.0
        w_sum = 0.0
        for sc, m in top5:
            wt = max(0.05, sc - 0.30)
            lo_t5 += wt * logit(next_probs[m])
            w_sum += wt
        p_top5 = clamp_p(sigmoid(lo_t5 / w_sum)) if w_sum > 0 else p_bayes
    else:
        p_top5 = p_bayes

    # Random baseline
    r_val = stable_hash(f"rnd:{next_issue}")
    p_rand = 0.51 if (r_val % 2 == 1) else 0.49

    full_probs = dict(next_probs)
    full_probs["meta_hedge"] = p_hedge
    full_probs["meta_bayes"] = p_bayes
    full_probs["auto_best"] = p_auto
    full_probs["top5_vote"] = p_top5
    full_probs["random"] = p_rand

    out = {}
    for m_id in MODEL_ORDER:
        pb = full_probs[m_id]
        sz = "Big" if pb >= 0.5 else "Small"
        col, dig = pick_color_and_digit(digits, sz, next_issue)
        out[m_id] = {
            "pred_size": sz,
            "p_big": round(pb, 4),
            "pred_color": col,
            "pred_digit": dig,
        }
    return out


def compute_randomness_diag(rows: List[Tuple[str, int, str]]) -> Dict:
    n = len(rows)
    if n == 0:
        return {"n": 0, "big": 0, "small": 0, "today": 0, "prev_days": 0, "days": 0,
                "runs_z": None, "lag1_corr": None, "verdict": "Waiting for draws…"}
    today = utc_today_key()
    dates = set()
    today_c = prev_c = big_c = 0
    sizes = []
    for issue, num, _ in rows:
        dk = issue[:8] if len(issue) >= 8 and issue[:8].isdigit() else today
        dates.add(dk)
        if dk == today:
            today_c += 1
        else:
            prev_c += 1
        s = 1 if num >= 5 else 0
        big_c += s
        sizes.append(s)
    small_c = n - big_c

    runs_z = None
    if n >= 12 and big_c > 0 and small_c > 0:
        runs = 1 + sum(1 for i in range(1, n) if sizes[i] != sizes[i - 1])
        mu = (2 * big_c * small_c) / n + 1
        var = (2 * big_c * small_c * (2 * big_c * small_c - n)) / (n * n * (n - 1))
        if var > 0:
            runs_z = round((runs - mu) / math.sqrt(var), 2)

    lag1 = None
    if n >= 12:
        mean = big_c / n
        num_v = sum((sizes[i] - mean) * (sizes[i + 1] - mean) for i in range(n - 1))
        den_v = sum((sizes[i] - mean) ** 2 for i in range(n))
        if den_v > 0:
            lag1 = round(num_v / den_v, 3)

    if runs_z is None or lag1 is None:
        verdict = "Collecting more rounds (need ≥12 for randomness test)."
    elif abs(runs_z) < 1.96 and abs(lag1) < 2.0 / math.sqrt(n):
        verdict = f"Consistent with random independent draws (|z|={abs(runs_z):.2f}, corr={lag1:.2f})."
    else:
        verdict = f"Short-term skew detected (z={runs_z:.2f}, corr={lag1:.2f}) — watch over more rounds."

    return {
        "n": n, "big": big_c, "small": small_c,
        "today": today_c, "prev_days": prev_c, "days": len(dates),
        "runs_z": runs_z, "lag1_corr": lag1, "verdict": verdict,
    }


def poll_game_once(conn: sqlite3.Connection, game: Dict) -> bool:
    gid = game["id"]
    url = f"{game['url']}?ts={int(time.time() * 1000)}"
    req = urllib.request.Request(url, headers={"User-Agent": "WinGoTracker/1.0"})
    now = time.time()
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        items = data.get("data", {}).get("list") or []
        if not items:
            raise ValueError("Empty feed list")

        # Sort oldest -> newest
        items_sorted = sorted(items, key=lambda x: str(x.get("issueNumber", "")))
        new_any = False
        for it in items_sorted:
            issue = str(it.get("issueNumber", "")).strip()
            num_s = str(it.get("number", "")).strip()
            if not issue or not num_s.isdigit():
                continue
            num = int(num_s)
            if not (0 <= num <= 9):
                continue
            col = str(it.get("color", "")).lower()
            cur = conn.execute(
                "INSERT OR IGNORE INTO draws(game, issue, number, color, ts) VALUES (?, ?, ?, ?, ?)",
                (gid, issue, num, col, now),
            )
            if cur.rowcount > 0:
                new_any = True

            # Grade any pending locked predictions for this issue!
            actual_size = get_size(num)
            actual_color = get_color(num)
            conn.execute(
                """
                UPDATE predictions
                SET actual_number=?,
                    size_hit = CASE WHEN pred_size=? THEN 1 ELSE 0 END,
                    color_hit = CASE WHEN pred_color=? THEN 1 ELSE 0 END,
                    digit_hit = CASE WHEN pred_digit=? THEN 1 ELSE 0 END
                WHERE game=? AND issue=? AND actual_number IS NULL
                """,
                (num, actual_size, actual_color, num, gid, issue),
            )

        rows = fetch_digits(conn, gid)
        if rows:
            latest_issue = rows[-1][0]
            next_issue = add_period(latest_issue, 1)

            # Lock predictions for next_issue ONCE strictly BEFORE draw arrives
            exists = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE game=? AND issue=?",
                (gid, next_issue),
            ).fetchone()[0]
            if exists < len(MODEL_ORDER):
                # Compute Wilson-scored rolling live performance (last 60 graded rounds) across base + meta models
                live_scores: Dict[str, Tuple[int, int]] = {}
                for m_id in (*BASE_MODELS, "meta_hedge", "meta_bayes"):
                    sr = conn.execute(
                        """
                        SELECT size_hit FROM predictions
                        WHERE game=? AND model=? AND actual_number IS NOT NULL
                        ORDER BY length(issue) DESC, issue DESC LIMIT 60
                        """,
                        (gid, m_id),
                    ).fetchall()
                    live_scores[m_id] = (sum(int(x[0]) for x in sr), len(sr))
                preds = generate_all_predictions(rows, next_issue, live_scores)
                for m_id, p in preds.items():
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO predictions
                        (game, issue, model, pred_size, p_big, pred_color, pred_digit, created_ts)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (gid, next_issue, m_id, p["pred_size"], p["p_big"], p["pred_color"], p["pred_digit"], now),
                    )
            with STATE_LOCK:
                RUNTIME_STATUS[gid] = {
                    "last_sync": now,
                    "last_error": None,
                    "latest_issue": latest_issue,
                    "current_period": next_issue,
                }
        conn.commit()
        return new_any
    except Exception as exc:
        with STATE_LOCK:
            RUNTIME_STATUS[gid]["last_error"] = str(exc)
        return False


def collector_loop() -> None:
    conn = init_db()
    last_polled = {g["id"]: 0.0 for g in GAMES}
    # Immediate initial fetch of all 4 games
    for g in GAMES:
        poll_game_once(conn, g)
        last_polled[g["id"]] = time.time()

    while True:
        now = time.time()
        now_ms = now * 1000.0
        for g in GAMES:
            gid = g["id"]
            p_ms = g["period_ms"]
            into = now_ms % p_ms
            near = (into < 7000) or ((p_ms - into) < 3500)
            base_interval = 2.6 if p_ms == 30_000 else (4.5 if p_ms == 60_000 else 8.0)
            interval = 1.4 if near else base_interval
            if now - last_polled[gid] >= interval:
                last_polled[gid] = now
                poll_game_once(conn, g)
        time.sleep(0.8)


def build_state_payload(conn: sqlite3.Connection, selected_game: str | None = None) -> Dict:
    now = time.time()
    today = utc_today_key()
    games_out = {}

    for g in GAMES:
        gid = g["id"]
        with STATE_LOCK:
            rt = dict(RUNTIME_STATUS[gid])

        rows = fetch_digits(conn, gid)
        diag = compute_randomness_diag(rows)
        cp = rt.get("current_period") or (add_period(rows[-1][0], 1) if rows else None)

        # Locked predictions for current period
        current_preds = {}
        if cp:
            for r in conn.execute(
                "SELECT model, pred_size, p_big, pred_color, pred_digit FROM predictions WHERE game=? AND issue=?",
                (gid, cp),
            ).fetchall():
                current_preds[r[0]] = {
                    "size": r[1], "p_big": r[2], "color": r[3], "digit": int(r[4])
                }

        # Aggregate Hit/Miss stats per model (overall, today, last 20)
        stats = {}
        for m in MODEL_ORDER:
            g_rows = conn.execute(
                """
                SELECT issue, size_hit, color_hit, digit_hit, p_big
                FROM predictions
                WHERE game=? AND model=? AND actual_number IS NOT NULL
                ORDER BY length(issue), issue
                """,
                (gid, m),
            ).fetchall()
            tot = len(g_rows)
            s_hits = sum(r[1] for r in g_rows)
            s_miss = tot - s_hits
            c_hits = sum(r[2] for r in g_rows)
            d_hits = sum(r[3] for r in g_rows)
            # High-edge filter stats (rounds where model leaned |p_big - 0.5| >= 0.06)
            hi_rows = [r for r in g_rows if abs(float(r[4]) - 0.5) >= 0.06]
            hi_tot = len(hi_rows)
            hi_hit = sum(r[1] for r in hi_rows)
            win_z = round((s_hits - 0.5 * tot) / math.sqrt(0.25 * tot), 2) if tot >= 5 else None
            t_rows = [r for r in g_rows if r[0].startswith(today)]
            t_tot = len(t_rows)
            t_hit = sum(r[1] for r in t_rows)
            l20 = g_rows[-20:]
            l20_hit = sum(r[1] for r in l20)
            l10_dots = [int(r[1]) for r in g_rows[-10:]]
            cur_streak = best_streak = 0
            # Honest 3-level cycle tracker (shows L1/L2/L3 wins AND real busts when 3 miss in a row)
            lvl = 1
            l1_w = l2_w = l3_w = busts = 0
            for r in g_rows:
                if r[1] == 1:
                    if lvl == 1:
                        l1_w += 1
                    elif lvl == 2:
                        l2_w += 1
                    else:
                        l3_w += 1
                    lvl = 1
                    cur_streak += 1
                    if cur_streak > best_streak:
                        best_streak = cur_streak
                else:
                    cur_streak = 0
                    if lvl >= 3:
                        busts += 1
                        lvl = 1
                    else:
                        lvl += 1
            stats[m] = {
                "total": tot, "hits": s_hits, "misses": s_miss,
                "win_pct": round((s_hits / tot) * 100.0, 1) if tot else None,
                "wilson": round(wilson_score(s_hits, tot, z=0.85) * 100.0, 1) if tot else 0.0,
                "win_z": win_z,
                "hi_total": hi_tot, "hi_hits": hi_hit,
                "hi_pct": round((hi_hit / hi_tot) * 100.0, 1) if hi_tot else None,
                "color_pct": round((c_hits / tot) * 100.0, 1) if tot else None,
                "digit_hits": d_hits,
                "today_total": t_tot, "today_hits": t_hit,
                "last20_total": len(l20), "last20_hits": l20_hit,
                "last10": l10_dots,
                "streak": cur_streak, "best_streak": best_streak,
                "lvl": {"cur": lvl, "l1": l1_w, "l2": l2_w, "l3": l3_w, "busts": busts},
            }

        # Always match the exact #1 non-random model shown at the top of the leaderboard
        eligible = [m_id for m_id in MODEL_ORDER if m_id not in ("random", "auto_best") and (stats.get(m_id, {}).get("total") or 0) >= 1]
        eligible.sort(key=lambda m_id: (
            stats[m_id].get("wilson") or 0.0,
            stats[m_id].get("win_pct") if stats[m_id].get("win_pct") is not None else -1.0,
            stats[m_id].get("total") or 0,
        ), reverse=True)
        leader_id = eligible[0] if eligible else "meta_bayes"

        # Consensus summary across all non-random models
        non_rand = [v for k, v in current_preds.items() if k != "random"]
        big_votes = sum(1 for v in non_rand if v["size"] == "Big")
        small_votes = len(non_rand) - big_votes
        avg_p_big = round(sum(v["p_big"] for v in non_rand) / len(non_rand), 4) if non_rand else 0.5
        maj = max(big_votes, small_votes)
        if not non_rand:
            tier, tier_msg = "Wait", "Locking predictions for this round…"
        elif maj >= int(len(non_rand) * 0.78):
            tier, tier_msg = "Strong Lean", f"{maj} of {len(non_rand)} models agree on {'BIG' if big_votes >= small_votes else 'SMALL'}."
        elif maj >= int(len(non_rand) * 0.60):
            tier, tier_msg = "Moderate", f"{maj} of {len(non_rand)} models lean {'BIG' if big_votes >= small_votes else 'SMALL'}."
        else:
            tier, tier_msg = "Split (Low Edge)", f"Models are nearly split ({big_votes} Big vs {small_votes} Small) — looks close to a coin flip."
        consensus = {
            "big_votes": big_votes,
            "small_votes": small_votes,
            "total_models": len(non_rand),
            "winner": "Big" if big_votes >= small_votes else "Small",
            "avg_p_big": avg_p_big,
            "tier": tier,
            "message": tier_msg,
        }

        # Recent 40 draws with predictions joined (only full for selected or all lightweight)
        include_detail = (selected_game is None) or (gid == selected_game)
        recent = []
        limit_n = 40 if include_detail else 5
        for issue, num, col in reversed(rows[-limit_n:]):
            p_map = {}
            if include_detail:
                for pr in conn.execute(
                    "SELECT model, pred_size, size_hit, pred_color, pred_digit FROM predictions WHERE game=? AND issue=?",
                    (gid, issue),
                ).fetchall():
                    p_map[pr[0]] = {"s": pr[1], "hit": pr[2], "c": pr[3], "d": int(pr[4])}
            recent.append({
                "issue": issue,
                "number": num,
                "size": get_size(num),
                "color": get_color(num),
                "violet": has_violet(num),
                "preds": p_map,
            })

        freq = [0] * 10
        if include_detail:
            for _, num, _ in rows:
                freq[num] += 1

        games_out[gid] = {
            "id": gid,
            "label": g["label"],
            "title": g["title"],
            "period_ms": g["period_ms"],
            "current_period": cp,
            "latest_issue": rt.get("latest_issue"),
            "last_sync": rt.get("last_sync"),
            "last_error": rt.get("last_error"),
            "current_preds": current_preds,
            "leader_id": leader_id,
            "consensus": consensus,
            "stats": stats,
            "diag": diag,
            "recent": recent,
            "freq": freq,
        }

    return {
        "server_time_ms": int(now * 1000),
        "uptime_sec": int(now - STARTED_AT),
        "models": ALL_MODELS,
        "games": games_out,
    }


def make_handler(conn_local_factory):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return  # keep background logs clean

        def _send_cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "*")

        def do_OPTIONS(self):
            self.send_response(204)
            self._send_cors()
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html", "/live.html"):
                try:
                    content = HTML_PATH.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self._send_cors()
                    self.send_header("Content-Length", str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)
                except Exception as exc:
                    msg = f"Error loading live.html: {exc}".encode("utf-8")
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(msg)
                return

            if path == "/api/state":
                conn = conn_local_factory()
                try:
                    payload = build_state_payload(conn)
                    body = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self._send_cors()
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                finally:
                    conn.close()
                return

            if path == "/api/export":
                conn = conn_local_factory()
                try:
                    out = {}
                    for g in GAMES:
                        gid = g["id"]
                        draws = [
                            {"issue": r[0], "number": r[1], "color": r[2], "ts": r[3]}
                            for r in conn.execute(
                                "SELECT issue, number, color, ts FROM draws WHERE game=? ORDER BY length(issue), issue",
                                (gid,),
                            ).fetchall()
                        ]
                        preds = [
                            {"issue": r[0], "model": r[1], "pred_size": r[2], "p_big": r[3],
                             "actual_number": r[4], "size_hit": r[5]}
                            for r in conn.execute(
                                "SELECT issue, model, pred_size, p_big, actual_number, size_hit FROM predictions WHERE game=? ORDER BY length(issue), issue",
                                (gid,),
                            ).fetchall()
                        ]
                        out[gid] = {"draws": draws, "predictions": preds}
                    body = json.dumps({"exported_at": datetime.now(timezone.utc).isoformat(), "games": out}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Disposition", f'attachment; filename="wingo-live-db-{utc_today_key()}.json"')
                    self._send_cors()
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                finally:
                    conn.close()
                return

            self.send_response(404)
            self._send_cors()
            self.end_headers()

    return Handler


def main() -> None:
    init_db().close()
    t = threading.Thread(target=collector_loop, daemon=True)
    t.start()

    def conn_factory() -> sqlite3.Connection:
        c = sqlite3.connect(str(DB_PATH), timeout=10)
        c.execute("PRAGMA query_only=ON;")
        return c

    server = ThreadingHTTPServer((HOST, PORT), make_handler(conn_factory))
    print(f"WinGo 24/7 Live Server running at http://{HOST}:{PORT} (DB: {DB_PATH})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
