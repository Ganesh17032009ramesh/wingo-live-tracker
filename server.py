#!/usr/bin/env python3
"""
WinGo 24/7 Live Collector, 100-Model Predictor & Honest Accuracy Tracker.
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


def build_model_catalog() -> List[Dict]:
    models: List[Dict] = []

    def add(mid: str, name: str, fam: str, desc: str):
        models.append({"id": mid, "name": name, "family": fam, "desc": desc})

    # 1. Markov (15)
    for order in (1, 2, 3, 4, 5):
        for alpha in (0.5, 1.5, 3.0):
            tag = str(alpha).replace(".", "")
            add(f"mk{order}_a{tag}", f"Markov-{order} (s={alpha})", "Markov",
                f"{order}-step Big/Small transition, smoothing={alpha}")

    # 2. N-Gram (10)
    for L in (2, 3, 4, 5, 6):
        add(f"ng{L}_u", f"NGram-{L} Unif", "NGram", f"Exact {L}-step sequence match (uniform weight)")
        add(f"ng{L}_r", f"NGram-{L} Rec", "NGram", f"Exact {L}-step sequence match (recency weighted)")

    # 3. EMA Crossovers (10)
    ema_pairs = [(3, 10), (4, 15), (5, 20), (6, 30), (8, 40)]
    for f, s in ema_pairs:
        add(f"ema_tr_{f}_{s}", f"EMA Trend {f}/{s}", "EMA", f"Trend-follow EMA({f}) vs EMA({s})")
        add(f"ema_rv_{f}_{s}", f"EMA Rev {f}/{s}", "EMA", f"Mean-revert EMA({f}) vs EMA({s})")

    # 4. Majority Windows (10)
    for w in (3, 5, 7, 9, 11, 13, 15, 19, 25, 35):
        add(f"maj{w}", f"Maj-{w}", "Majority", f"Follows majority of last {w} draws")

    # 5. Cold Balance / Mean-Reversion (10)
    for w in (6, 10, 14, 20, 30, 45, 60, 90, 120, 0):
        lbl = "All" if w == 0 else str(w)
        add(f"bal_{lbl.lower()}", f"Balance-{lbl}", "Balance", f"Reverts Big/Small imbalance over {'all' if w == 0 else f'last {w}'} draws")

    # 6. Streak Dragon / Flip (10)
    for th in (2, 3, 4, 5, 6):
        add(f"dragon{th}", f"Dragon-{th}", "Streak", f"Rides streak once length >= {th}")
        add(f"flip{th}", f"Flip-{th}", "Streak", f"Flips opposite once streak >= {th}")

    # 7. Decay & RSI (10)
    for d in (1.05, 1.10, 1.15, 1.20, 1.30, 1.40):
        tag = str(d).replace(".", "")
        add(f"dec_{tag}", f"Decay {d}x", "Momentum", f"Recency decay {d}^k over last 20 draws")
    for rw in (6, 10, 14, 21):
        add(f"rsi_{rw}", f"RSI-{rw}", "Momentum", f"Size RSI({rw}) mean-reversion")

    # 8. Rules / Digit / Parity / Mirror (10)
    add("digit2size", "Digit->Size",  "Rules",  "Previous digit 0-9 -> next Big/Small")
    add("streak_haz", "Streak Hazard","Streak", "Empirical P(run continues | length=k) from past runs")
    add("vom_kt",     "VOM-KT Mix",   "Markov", "Variable-Order Markov (1..5) with KT smoothing")
    add("sum3_rule",  "Sum-3 Rule", "Rules", "Last 3 digit sum >= 14 transition")
    add("sum4_rule",  "Sum-4 Rule", "Rules", "Last 4 digit sum >= 18 transition")
    add("parity1",    "Parity-1", "Rules", "Last Odd/Even -> next Big/Small")
    add("parity2",    "Parity-2", "Rules", "Last 2 Odd/Even -> next Big/Small")
    add("mirror3",    "Mirror-3", "Rules", "Ping-pong alternation run >= 3")
    add("mirror4",    "Mirror-4", "Rules", "4-draw palindrome symmetry rule")
    add("chop_trend", "Chop/Trend", "Rules", "Switch-rate regime detector (last 18)")

    # 9. kNN Similarity (8)
    for wk, kk in ((3, 5), (4, 5), (4, 9), (5, 7), (6, 7), (6, 11), (8, 9), (8, 13)):
        add(f"knn_w{wk}k{kk}", f"kNN w{wk}/k{kk}", "kNN", f"k={kk} closest {wk}-draw windows")

    # 10. Online ML (4)
    add("lr_s1", "LogReg Fast", "ML", "Online Logistic Regression (lr=0.12)")
    add("lr_s2", "LogReg Mid",  "ML", "Online Logistic Regression (lr=0.06)")
    add("lr_s3", "LogReg Slow", "ML", "Online Logistic Regression (lr=0.025)")
    add("perc",  "Perceptron",  "ML", "Online linear perceptron classifier")

    # 11. Meta / Baseline (3) -> Total = 100!
    add("meta_hedge", "Meta Hedge", "Meta", "Online Hedge weighted vote over base models")
    add("meta_bayes", "Meta Bayes", "Meta", "Bayesian log-loss weighted average")
    add("random",     "Random",     "Meta", "Fair coin-flip baseline for comparison")

    assert len(models) == 100, f"Expected 100 models, got {len(models)}"
    return models


ALL_MODELS = build_model_catalog()
MODEL_ORDER = [m["id"] for m in ALL_MODELS]
BASE_MODELS = [m["id"] for m in ALL_MODELS if m["family"] != "Meta"]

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
        return 1.0 / (1.0 + math.exp(-min(x, 30.0)))
    z = math.exp(max(x, -30.0))
    return z / (1.0 + z)


def add_period(issue: str, delta: int) -> str:
    if not issue.isdigit():
        return issue
    return str(max(0, int(issue) + delta)).zfill(len(issue))


def stable_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=4).digest(), "big")


def utc_today_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d")


def wilson_score(hits: int, total: int, z: float = 0.85) -> float:
    if total <= 0:
        return 0.0
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = p + (z * z) / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return (center - margin) / denom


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

        CREATE TABLE IF NOT EXISTS ledger (
            game TEXT NOT NULL,
            issue TEXT NOT NULL,
            model TEXT NOT NULL,
            pred_size TEXT NOT NULL,
            p_big REAL NOT NULL,
            actual_number INTEGER,
            size_hit INTEGER,
            created_ts REAL NOT NULL,
            PRIMARY KEY (game, issue)
        );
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


def compute_97_base(digits: List[int], sizes: List[int], ln: int,
                    lr_w1: List[float], lr_w2: List[float], lr_w3: List[float], perc_w: List[float]) -> Tuple[Dict[str, float], List[float]]:
    out: Dict[str, float] = {}
    last_d = digits[ln - 1]
    last_s = sizes[ln - 1]

    # 1. Markov orders 1..5
    mk_counts = {o: [0, 0] for o in (1, 2, 3, 4, 5)}
    for o in (1, 2, 3, 4, 5):
        if ln > o:
            tgt = sizes[ln - o:ln]
            b = s = 0
            for i in range(ln - o):
                if sizes[i:i + o] == tgt:
                    if sizes[i + o]:
                        b += 1
                    else:
                        s += 1
            mk_counts[o] = [b, s]
        b, s = mk_counts[o]
        for alpha in (0.5, 1.5, 3.0):
            tag = str(alpha).replace(".", "")
            out[f"mk{o}_a{tag}"] = clamp_p((b + alpha) / (b + s + 2.0 * alpha))

    # 2. N-Gram 2..6 (uniform + recency)
    for L in (2, 3, 4, 5, 6):
        bu = su = br = sr = 0.0
        if ln > L:
            tgt = sizes[ln - L:ln]
            lim = ln - L
            for i in range(lim):
                if sizes[i:i + L] == tgt:
                    rw = 0.4 + 0.6 * (i / max(1, lim))
                    if sizes[i + L]:
                        bu += 1.0
                        br += rw
                    else:
                        su += 1.0
                        sr += rw
        out[f"ng{L}_u"] = clamp_p((bu + 1.0) / (bu + su + 2.0))
        out[f"ng{L}_r"] = clamp_p((br + 1.0) / (br + sr + 2.0))

    # 3. EMA crossovers (fast/slow)
    for f, s in ((3, 10), (4, 15), (5, 20), (6, 30), (8, 40)):
        af = 2.0 / (f + 1.0)
        as_ = 2.0 / (s + 1.0)
        ef = es = 0.5
        for i in range(max(0, ln - s * 3), ln):
            x = float(sizes[i])
            ef = af * x + (1.0 - af) * ef
            es = as_ * x + (1.0 - as_) * es
        diff = (ef - es) * 0.9
        out[f"ema_tr_{f}_{s}"] = clamp_p(0.5 + diff)
        out[f"ema_rv_{f}_{s}"] = clamp_p(0.5 - diff)

    # 4. Majority windows
    for w in (3, 5, 7, 9, 11, 13, 15, 19, 25, 35):
        sl = sizes[max(0, ln - w):ln]
        out[f"maj{w}"] = clamp_p((sum(sl) + 1.0) / (len(sl) + 2.0)) if sl else 0.5

    # 5. Cold Balance
    for w in (6, 10, 14, 20, 30, 45, 60, 90, 120, 0):
        sl = sizes if w == 0 else sizes[max(0, ln - w):ln]
        lbl = "all" if w == 0 else str(w)
        r = sum(sl) / len(sl) if sl else 0.5
        out[f"bal_{lbl}"] = clamp_p(0.5 + (0.5 - r) * 0.85)

    # 6. Streak Dragon & Flip
    streak = 0
    for i in range(ln - 1, -1, -1):
        if sizes[i] == last_s:
            streak += 1
        else:
            break
    for th in (2, 3, 4, 5, 6):
        if streak >= th:
            edge = min(0.28, 0.08 + (streak - th) * 0.05)
            out[f"dragon{th}"] = clamp_p(0.5 + edge if last_s else 0.5 - edge)
            out[f"flip{th}"] = clamp_p(0.5 - edge if last_s else 0.5 + edge)
        else:
            out[f"dragon{th}"] = 0.52 if last_s else 0.48
            out[f"flip{th}"] = 0.48 if last_s else 0.52

    # 7. Decay & RSI
    lb = min(20, ln)
    for d in (1.05, 1.10, 1.15, 1.20, 1.30, 1.40):
        bw = sw = 0.0
        for idx in range(lb):
            w = d ** (lb - idx)
            if sizes[ln - 1 - idx]:
                bw += w
            else:
                sw += w
        tag = str(d).replace(".", "")
        out[f"dec_{tag}"] = clamp_p(bw / (bw + sw)) if (bw + sw) > 0 else 0.5

    for rw in (6, 10, 14, 21):
        sl = sizes[max(0, ln - rw):ln]
        if len(sl) >= 2:
            avg_up = sum(sl) / len(sl)
            out[f"rsi_{rw}"] = clamp_p(0.5 + (0.5 - avg_up) * 0.7)
        else:
            out[f"rsi_{rw}"] = 0.5

    # 8. Rules
    def trans_prob(cond_fn) -> float:
        b = s = 0
        for i in range(ln - 1):
            if cond_fn(i):
                if sizes[i + 1]:
                    b += 1
                else:
                    s += 1
        return clamp_p((b + 1.5) / (b + s + 3.0))

    out["digit2size"] = trans_prob(lambda i: digits[i] == last_d)

    # Streak Hazard (empirical run-length continuation probability from past runs)
    if ln >= 12:
        runs = []
        r_len = 1
        for i in range(1, ln):
            if sizes[i] == sizes[i - 1]:
                r_len += 1
            else:
                runs.append(r_len)
                r_len = 1
        k_cur = r_len
        reach = sum(1 for r in runs if r >= k_cur)
        cont = sum(1 for r in runs if r >= k_cur + 1)
        p_cont = (cont + 1.0) / (reach + 2.0)
        out["streak_haz"] = clamp_p(p_cont if last_s else (1.0 - p_cont))
    else:
        out["streak_haz"] = 0.5

    # Variable-Order Markov mixture (orders 1..5, weighted by 0.9^d * n/(n+4), KT smoothed)
    vom_num = 0.25
    vom_den = 0.50
    for d_ord in (1, 2, 3, 4, 5):
        b_o, s_o = mk_counts[d_ord]
        n_o = b_o + s_o
        if n_o > 0:
            wt = (0.9 ** d_ord) * (n_o / (n_o + 4.0))
            vom_num += wt * ((b_o + 0.5) / (n_o + 1.0))
            vom_den += wt
    out["vom_kt"] = clamp_p(vom_num / vom_den)

    if ln >= 3:
        ls3 = 1 if (digits[ln - 1] + digits[ln - 2] + digits[ln - 3]) >= 14 else 0
        b = s = 0
        for i in range(2, ln - 1):
            if (1 if (digits[i] + digits[i - 1] + digits[i - 2]) >= 14 else 0) == ls3:
                if sizes[i + 1]:
                    b += 1
                else:
                    s += 1
        out["sum3_rule"] = clamp_p((b + 1.5) / (b + s + 3.0))
    else:
        out["sum3_rule"] = 0.5

    if ln >= 4:
        ls4 = 1 if (digits[ln - 1] + digits[ln - 2] + digits[ln - 3] + digits[ln - 4]) >= 18 else 0
        b = s = 0
        for i in range(3, ln - 1):
            if (1 if (digits[i] + digits[i - 1] + digits[i - 2] + digits[i - 3]) >= 18 else 0) == ls4:
                if sizes[i + 1]:
                    b += 1
                else:
                    s += 1
        out["sum4_rule"] = clamp_p((b + 1.5) / (b + s + 3.0))
    else:
        out["sum4_rule"] = 0.5

    p1 = last_d % 2
    out["parity1"] = trans_prob(lambda i: digits[i] % 2 == p1)
    if ln >= 2:
        p2 = digits[ln - 2] % 2
        b = s = 0
        for i in range(1, ln - 1):
            if digits[i] % 2 == p1 and digits[i - 1] % 2 == p2:
                if sizes[i + 1]:
                    b += 1
                else:
                    s += 1
        out["parity2"] = clamp_p((b + 1.5) / (b + s + 3.0))
    else:
        out["parity2"] = 0.5

    alt_len = 1
    for i in range(ln - 1, 0, -1):
        if sizes[i] != sizes[i - 1]:
            alt_len += 1
        else:
            break
    out["mirror3"] = (0.34 if last_s else 0.66) if alt_len >= 3 else (0.46 if last_s else 0.54)
    if ln >= 4 and sizes[ln - 3] == sizes[ln - 2] and sizes[ln - 4] != last_s:
        out["mirror4"] = 0.68 if sizes[ln - 4] else 0.32
    else:
        out["mirror4"] = 0.48 if last_s else 0.52

    chop_start = max(1, ln - 18)
    sw = sum(1 for i in range(chop_start, ln) if sizes[i] != sizes[i - 1])
    sw_rate = sw / max(1, ln - chop_start)
    out["chop_trend"] = clamp_p(0.5 - (sw_rate - 0.5) * 0.65) if last_s else clamp_p(0.5 + (sw_rate - 0.5) * 0.65)

    # 9. kNN (8 configs)
    for wk, kk in ((3, 5), (4, 5), (4, 9), (5, 7), (6, 7), (6, 11), (8, 9), (8, 13)):
        if ln <= wk + 3:
            out[f"knn_w{wk}k{kk}"] = 0.5
            continue
        lim = ln - wk
        sc = max(0, lim - 180)
        dists = []
        for i in range(sc, lim):
            sq = 0.0
            for j in range(wk):
                dd = (digits[i + j] - digits[ln - wk + j]) / 9.0
                dv = sizes[i + j] - sizes[ln - wk + j]
                sq += dd * dd * 0.65 + dv * dv * 1.35
            dists.append((sq, sizes[i + wk]))
        dists.sort(key=lambda x: x[0])
        wb = ws = 0.0
        for sq, ns in dists[:kk]:
            w = 1.0 / (0.2 + sq)
            if ns:
                wb += w
            else:
                ws += w
        out[f"knn_w{wk}k{kk}"] = clamp_p((wb + 1.0) / (wb + ws + 2.0))

    # 10. Online ML features & predictions
    def sat(off: int) -> float:
        return (1.0 if sizes[ln - off] else -1.0) if ln - off >= 0 else 0.0

    sum3 = ((digits[ln - 1] + digits[ln - 2] + digits[ln - 3]) / 27.0 - 0.5) * 2.0 if ln >= 3 else 0.0
    r12 = sum(sizes[max(0, ln - 12):ln]) / min(ln, 12)
    feats = [
        1.0, sat(1), sat(2), sat(3), sat(4), sat(5),
        (last_d - 4.5) / 4.5, 1.0 if p1 else -1.0,
        min(streak, 6) / 6.0 * (1.0 if last_s else -1.0),
        sum3, (sw_rate - 0.5) * 2.0, (r12 - 0.5) * 2.0,
    ]
    out["lr_s1"] = clamp_p(sigmoid(sum(lr_w1[j] * feats[j] for j in range(12))))
    out["lr_s2"] = clamp_p(sigmoid(sum(lr_w2[j] * feats[j] for j in range(12))))
    out["lr_s3"] = clamp_p(sigmoid(sum(lr_w3[j] * feats[j] for j in range(12))))
    pz = sum(perc_w[j] * feats[j] for j in range(12))
    out["perc"] = clamp_p(0.62 if pz >= 0 else 0.38)

    return out, feats


def pick_color_and_digit(digits: List[int], pred_size: str, issue: str) -> Tuple[str, int]:
    n = len(digits)
    if n == 0:
        return "Green", 5
    last_d = digits[-1]
    last_c = get_color(last_d)
    ga = ra = gt = rt = 0
    freq = [0] * 10
    dn = [0] * 10
    for i, d in enumerate(digits):
        freq[d] += 1
        if i >= n - 30:
            if get_color(d) == "Green":
                gt += 1
            else:
                rt += 1
        if i < n - 1:
            if get_color(d) == last_c:
                if get_color(digits[i + 1]) == "Green":
                    ga += 1
                else:
                    ra += 1
            if d == last_d:
                dn[digits[i + 1]] += 1
    pg = 0.55 * ((ga + 1.5) / (ga + ra + 3.0)) + 0.45 * ((rt + 1.5) / (gt + rt + 3.0))
    col = "Green" if pg >= 0.5 else "Red"
    max_f = max(freq) or 1
    seed = stable_hash(f"{issue}:{n}")
    cands = sorted(
        [(dn[d] * 1.6 + (max_f - freq[d]) * 0.25 + (2.0 if get_size(d) == pred_size else 0.0) + (1.2 if get_color(d) == col else 0.0),
          -((d + seed) % 10), d) for d in range(10)],
        reverse=True,
    )
    for _, _, d in cands:
        if get_size(d) == pred_size and get_color(d) == col:
            return col, d
    return col, cands[0][2]


def select_top_model(conn: sqlite3.Connection, gid: str) -> str:
    """Always choose the exact #1 non-random model from the overall Wilson leaderboard."""
    cands = []
    for m_id, tot_m, hits_m in conn.execute(
        """
        SELECT model, COUNT(*), COALESCE(SUM(size_hit), 0)
        FROM predictions WHERE game=? AND actual_number IS NOT NULL AND model!='random'
        GROUP BY model
        """,
        (gid,),
    ).fetchall():
        if m_id in MODEL_ORDER and tot_m >= 1:
            t_i, h_i = int(tot_m), int(hits_m)
            cands.append((wilson_score(h_i, t_i, z=0.85), h_i / t_i, t_i, m_id))
    if cands:
        cands.sort(reverse=True)
        return cands[0][3]
    return "meta_bayes"


def generate_all_predictions(rows: List[Tuple[str, int, str]], next_issue: str) -> Dict[str, Dict]:
    digits = [r[1] for r in rows]
    sizes = [1 if d >= 5 else 0 for d in digits]
    n = len(digits)
    if n == 0:
        return {}

    hedge_w = {m: 1.0 for m in BASE_MODELS}
    log_post = {m: 0.0 for m in BASE_MODELS}
    lr_w1 = [0.0] * 12
    lr_w2 = [0.0] * 12
    lr_w3 = [0.0] * 12
    perc_w = [0.0] * 12

    # Longer warmup + softer learning rate + stronger regularization prevents 70%+ Big/Small drift
    start = max(1, n - 180)
    for i in range(start, n):
        probs, feats = compute_97_base(digits, sizes, i, lr_w1, lr_w2, lr_w3, perc_w)
        y = sizes[i]
        for m in BASE_MODELS:
            p = clamp_p(probs[m])
            ok = (p >= 0.5) == (y == 1)
            hedge_w[m] = 0.90 * hedge_w[m] * math.exp(0.08 * (1.0 if ok else -1.0)) + 0.10
            log_post[m] = 0.94 * log_post[m] + math.log(p if y else 1.0 - p)
        # Update online ML models with stronger L2 reg to avoid bias drift
        for w, lr in ((lr_w1, 0.05), (lr_w2, 0.025), (lr_w3, 0.012)):
            pr = sigmoid(sum(w[j] * feats[j] for j in range(12)))
            err = pr - float(y)
            for j in range(12):
                w[j] -= lr * (err * feats[j] + 0.06 * w[j])
        pred_bin = 1 if sum(perc_w[j] * feats[j] for j in range(12)) >= 0 else 0
        if pred_bin != y:
            sgn = 1.0 if y == 1 else -1.0
            for j in range(12):
                perc_w[j] = 0.97 * perc_w[j] + 0.04 * sgn * feats[j]

    next_probs, _ = compute_97_base(digits, sizes, n, lr_w1, lr_w2, lr_w3, perc_w)
    h_sum = sum(hedge_w.values()) or 1.0
    lo_hedge = sum((hedge_w[m] / h_sum) * logit(next_probs[m]) for m in BASE_MODELS)
    # Dampen correlated-model overconfidence (0.65x log-odds)
    p_hedge = clamp_p(sigmoid(0.65 * lo_hedge))
    max_lp = max(log_post.values())
    b_raw = {m: math.exp(max(-12.0, (log_post[m] - max_lp) * 0.5)) for m in BASE_MODELS}
    b_sum = sum(b_raw.values()) or 1.0
    p_bayes = clamp_p(sum((b_raw[m] / b_sum) * next_probs[m] for m in BASE_MODELS))
    p_rand = 0.51 if (stable_hash(f"rnd:{next_issue}") % 2 == 1) else 0.49

    full_p = dict(next_probs)
    full_p["meta_hedge"] = p_hedge
    full_p["meta_bayes"] = p_bayes
    full_p["random"] = p_rand

    # Cache color/digit per size so 100 models generate instantly
    cd_big = pick_color_and_digit(digits, "Big", next_issue)
    cd_sml = pick_color_and_digit(digits, "Small", next_issue)

    out = {}
    for m_id in MODEL_ORDER:
        pb = full_p[m_id]
        sz = "Big" if pb >= 0.5 else "Small"
        col, dig = cd_big if sz == "Big" else cd_sml
        out[m_id] = {"pred_size": sz, "p_big": round(pb, 4), "pred_color": col, "pred_digit": dig}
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
    runs_z = lag1 = None
    if n >= 12 and big_c > 0 and small_c > 0:
        runs = 1 + sum(1 for i in range(1, n) if sizes[i] != sizes[i - 1])
        mu = (2 * big_c * small_c) / n + 1
        var = (2 * big_c * small_c * (2 * big_c * small_c - n)) / (n * n * (n - 1))
        if var > 0:
            runs_z = round((runs - mu) / math.sqrt(var), 2)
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
    return {"n": n, "big": big_c, "small": small_c, "today": today_c, "prev_days": prev_c,
            "days": len(dates), "runs_z": runs_z, "lag1_corr": lag1, "verdict": verdict}


def poll_game_once(conn: sqlite3.Connection, game: Dict) -> bool:
    gid = game["id"]
    url = f"{game['url']}?ts={int(time.time() * 1000)}"
    req = urllib.request.Request(url, headers={"User-Agent": "WinGoTracker/2.0"})
    now = time.time()
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        items = data.get("data", {}).get("list") or []
        if not items:
            raise ValueError("Empty feed list")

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
            cur = conn.execute(
                "INSERT OR IGNORE INTO draws(game, issue, number, color, ts) VALUES (?, ?, ?, ?, ?)",
                (gid, issue, num, str(it.get("color", "")).lower(), now),
            )
            if cur.rowcount > 0:
                new_any = True
            conn.execute(
                """
                UPDATE predictions
                SET actual_number=?,
                    size_hit = CASE WHEN pred_size=? THEN 1 ELSE 0 END,
                    color_hit = CASE WHEN pred_color=? THEN 1 ELSE 0 END,
                    digit_hit = CASE WHEN pred_digit=? THEN 1 ELSE 0 END
                WHERE game=? AND issue=? AND actual_number IS NULL
                """,
                (num, get_size(num), get_color(num), num, gid, issue),
            )
            conn.execute(
                """
                UPDATE ledger
                SET actual_number=?,
                    size_hit = CASE WHEN pred_size=? THEN 1 ELSE 0 END
                WHERE game=? AND issue=? AND actual_number IS NULL
                """,
                (num, get_size(num), gid, issue),
            )

        rows = fetch_digits(conn, gid)
        if rows:
            latest_issue = rows[-1][0]
            next_issue = add_period(latest_issue, 1)
            exists = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE game=? AND issue=?", (gid, next_issue)
            ).fetchone()[0]
            if exists < len(MODEL_ORDER):
                preds = generate_all_predictions(rows, next_issue)
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO predictions
                    (game, issue, model, pred_size, p_big, pred_color, pred_digit, created_ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [(gid, next_issue, m_id, p["pred_size"], p["p_big"], p["pred_color"], p["pred_digit"], now)
                     for m_id, p in preds.items()],
                )
            # Permanently record the current #1 TOP model's pick into immutable ledger ONCE!
            led_exists = conn.execute(
                "SELECT 1 FROM ledger WHERE game=? AND issue=?", (gid, next_issue)
            ).fetchone()
            if not led_exists:
                chosen_m = select_top_model(conn, gid)
                row_p = conn.execute(
                    "SELECT pred_size, p_big FROM predictions WHERE game=? AND issue=? AND model=?",
                    (gid, next_issue, chosen_m),
                ).fetchone()
                if row_p:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO ledger (game, issue, model, pred_size, p_big, created_ts)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (gid, next_issue, chosen_m, row_p[0], float(row_p[1]), now),
                    )
            with STATE_LOCK:
                RUNTIME_STATUS[gid] = {"last_sync": now, "last_error": None, "latest_issue": latest_issue, "current_period": next_issue}
        conn.commit()
        return new_any
    except Exception as exc:
        with STATE_LOCK:
            RUNTIME_STATUS[gid]["last_error"] = str(exc)
        return False


def collector_loop() -> None:
    conn = init_db()
    last_polled = {g["id"]: 0.0 for g in GAMES}
    for g in GAMES:
        poll_game_once(conn, g)
        last_polled[g["id"]] = time.time()
    while True:
        now = time.time()
        now_ms = now * 1000.0
        for g in GAMES:
            gid, p_ms = g["id"], g["period_ms"]
            into = now_ms % p_ms
            near = (into < 7000) or ((p_ms - into) < 3500)
            interval = 1.6 if near else (3.0 if p_ms == 30_000 else (5.0 if p_ms == 60_000 else 9.0))
            if now - last_polled[gid] >= interval:
                last_polled[gid] = now
                poll_game_once(conn, g)
        time.sleep(0.8)


def _issue_to_end_ts(issue: str, period_ms: int) -> int | None:
    try:
        if len(issue) < 12 or not issue[:8].isdigit() or not issue[-4:].isdigit():
            return None
        d = datetime.strptime(issue[:8], "%Y%m%d").replace(tzinfo=timezone.utc)
        idx = int(issue[-4:])
        return int(d.timestamp()) + idx * (period_ms // 1000)
    except Exception:
        return None


def _pearson(xs: List[float], ys: List[float]) -> float | None:
    n = len(xs)
    if n < 5:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return round(num / (dx * dy), 3) if (dx > 0 and dy > 0) else 0.0


def _compute_pair_corr(map1: Dict[int, int], map2: Dict[int, int], label1: str, label2: str) -> Dict:
    common = sorted(set(map1.keys()) & set(map2.keys()))
    n = len(common)
    if n == 0:
        return {"pair": f"{label1} ↔ {label2}", "n": 0, "same_size_pct": None, "same_color_pct": None,
                "z": None, "size_r": None, "digit_r": None, "verdict": "No overlaps"}
    s1 = [1 if map1[t] >= 5 else 0 for t in common]
    s2 = [1 if map2[t] >= 5 else 0 for t in common]
    c1 = [map1[t] % 2 for t in common]
    c2 = [map2[t] % 2 for t in common]
    d1 = [float(map1[t]) for t in common]
    d2 = [float(map2[t]) for t in common]
    same_s = sum(1 for a, b in zip(s1, s2) if a == b)
    same_c = sum(1 for a, b in zip(c1, c2) if a == b)
    z = round((same_s - 0.5 * n) / math.sqrt(0.25 * n), 2) if n >= 5 else None
    sr = _pearson([float(x) for x in s1], [float(x) for x in s2])
    dr = _pearson(d1, d2)
    verdict = "Need more" if n < 15 else ("Significant" if (z is not None and abs(z) >= 1.96) else "Independent")
    return {
        "pair": f"{label1} ↔ {label2}", "n": n,
        "same_size_pct": round(100.0 * same_s / n, 1),
        "same_color_pct": round(100.0 * same_c / n, 1),
        "z": z, "size_r": sr, "digit_r": dr, "verdict": verdict,
    }


def compute_cross_period_and_monthly(conn: sqlite3.Connection) -> Tuple[List[Dict], List[Dict]]:
    ts_maps: Dict[str, Dict[int, int]] = {}
    monthly_raw: Dict[str, Dict[str, List[Tuple[str, int, str]]]] = {}
    monthly_ts: Dict[str, Dict[str, Dict[int, int]]] = {}

    for g in GAMES:
        gid = g["id"]
        rows = fetch_digits(conn, gid)
        tmap: Dict[int, int] = {}
        for iss, num, col in rows:
            ts = _issue_to_end_ts(iss, g["period_ms"])
            if ts is not None:
                tmap[ts] = num
            mk = f"{iss[:4]}-{iss[4:6]}" if (len(iss) >= 6 and iss[:6].isdigit()) else datetime.now(timezone.utc).strftime("%Y-%m")
            monthly_raw.setdefault(mk, {}).setdefault(gid, []).append((iss, num, col))
            if ts is not None:
                monthly_ts.setdefault(mk, {}).setdefault(gid, {})[ts] = num
        ts_maps[gid] = tmap

    cross_all = []
    for i in range(len(GAMES)):
        for j in range(i + 1, len(GAMES)):
            g1, g2 = GAMES[i], GAMES[j]
            cross_all.append(_compute_pair_corr(ts_maps[g1["id"]], ts_maps[g2["id"]], g1["label"], g2["label"]))

    # Monthly breakdown (latest months first — retains ALL months, highlights last 2+ months)
    monthly = []
    for mk in sorted(monthly_raw.keys(), reverse=True):
        g_stats = {}
        for g in GAMES:
            gid = g["id"]
            g_rows = monthly_raw[mk].get(gid, [])
            diag = compute_randomness_diag(g_rows)
            g_stats[gid] = {
                "label": g["label"],
                "n": diag["n"],
                "days": diag["days"],
                "big_pct": round(100.0 * diag["big"] / diag["n"], 1) if diag["n"] else None,
                "runs_z": diag["runs_z"],
                "lag1_corr": diag["lag1_corr"],
            }
        m_pairs = []
        mt = monthly_ts.get(mk, {})
        for i in range(len(GAMES)):
            for j in range(i + 1, len(GAMES)):
                g1, g2 = GAMES[i], GAMES[j]
                if g1["id"] in mt and g2["id"] in mt:
                    c_res = _compute_pair_corr(mt[g1["id"]], mt[g2["id"]], g1["label"], g2["label"])
                    if c_res["n"] > 0:
                        m_pairs.append(c_res)
        monthly.append({"month": mk, "games": g_stats, "cross": m_pairs})

    return cross_all, monthly


def build_state_payload(conn: sqlite3.Connection) -> Dict:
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

        current_preds = {}
        if cp:
            for r in conn.execute(
                "SELECT model, pred_size, p_big, pred_color, pred_digit FROM predictions WHERE game=? AND issue=?",
                (gid, cp),
            ).fetchall():
                current_preds[r[0]] = {"size": r[1], "p_big": r[2], "color": r[3], "digit": int(r[4])}

        # Fast single-query stats aggregation for all 100 models
        by_model: Dict[str, List[Tuple[str, int, float]]] = {m: [] for m in MODEL_ORDER}
        for issue, model, sh, pb in conn.execute(
            """
            SELECT issue, model, size_hit, p_big
            FROM predictions
            WHERE game=? AND actual_number IS NOT NULL
            ORDER BY length(issue), issue
            """,
            (gid,),
        ).fetchall():
            if model in by_model:
                by_model[model].append((issue, int(sh), float(pb)))

        stats = {}
        for m in MODEL_ORDER:
            gr = by_model[m]
            tot = len(gr)
            hits = sum(r[1] for r in gr)
            t_rows = [r for r in gr if r[0].startswith(today)]
            hi_rows = [r for r in gr if abs(r[2] - 0.5) >= 0.06]
            cur_s = best_s = 0
            lvl = 1
            l1 = l2 = l3 = busts = 0
            for _, ok, _ in gr:
                if ok:
                    if lvl == 1:
                        l1 += 1
                    elif lvl == 2:
                        l2 += 1
                    else:
                        l3 += 1
                    lvl = 1
                    cur_s += 1
                    if cur_s > best_s:
                        best_s = cur_s
                else:
                    cur_s = 0
                    if lvl >= 3:
                        busts += 1
                        lvl = 1
                    else:
                        lvl += 1
            stats[m] = {
                "total": tot, "hits": hits, "misses": tot - hits,
                "win_pct": round((hits / tot) * 100.0, 1) if tot else None,
                "wilson": round(wilson_score(hits, tot, z=0.85) * 100.0, 1) if tot else 0.0,
                "win_z": round((hits - 0.5 * tot) / math.sqrt(0.25 * tot), 2) if tot >= 5 else None,
                "hi_total": len(hi_rows), "hi_hits": sum(r[1] for r in hi_rows),
                "hi_pct": round((sum(r[1] for r in hi_rows) / len(hi_rows)) * 100.0, 1) if hi_rows else None,
                "today_total": len(t_rows), "today_hits": sum(r[1] for r in t_rows),
                "last10": [r[1] for r in gr[-10:]],
                "streak": cur_s, "best_streak": best_s,
                "lvl": {"cur": lvl, "l1": l1, "l2": l2, "l3": l3, "busts": busts},
            }

        # Average win % across all non-random models (important multiple-testing reality check)
        rated = [stats[m]["win_pct"] for m in MODEL_ORDER if m != "random" and stats[m]["win_pct"] is not None]
        avg_win_pct = round(sum(rated) / len(rated), 1) if rated else None

        # Always select the exact #1 top-ranked non-random model from the leaderboard
        eligible = [m for m in MODEL_ORDER if m != "random" and stats[m]["total"] >= 1]
        eligible.sort(key=lambda m: (stats[m]["wilson"], stats[m]["win_pct"] or -1.0, stats[m]["total"]), reverse=True)
        leader_id = eligible[0] if eligible else "meta_bayes"

        non_rand = [v for k, v in current_preds.items() if k != "random"]
        b_v = sum(1 for v in non_rand if v["size"] == "Big")
        s_v = len(non_rand) - b_v
        maj = max(b_v, s_v)
        tot_m = len(non_rand) or 1
        tier = "Wait" if not non_rand else ("Strong Lean" if maj >= int(tot_m * 0.72) else ("Moderate" if maj >= int(tot_m * 0.58) else "Split (Low Edge)"))
        consensus = {
            "big_votes": b_v, "small_votes": s_v, "total_models": len(non_rand),
            "winner": "Big" if b_v >= s_v else "Small",
            "avg_win_pct": avg_win_pct,
            "tier": tier,
            "message": f"{maj} of {len(non_rand)} models lean {'BIG' if b_v >= s_v else 'SMALL'}. Avg across all models: {avg_win_pct if avg_win_pct is not None else '—'}%." if non_rand else "Locking 100 models…",
        }

        recent_rows = rows[-35:][::-1]
        recent_issues = [r[0] for r in recent_rows]
        pred_lookup: Dict[Tuple[str, str], Dict] = {}
        if recent_issues:
            ph = ",".join("?" for _ in recent_issues)
            for iss, mdl, ps, sh in conn.execute(
                f"SELECT issue, model, pred_size, size_hit FROM predictions WHERE game=? AND issue IN ({ph})",
                (gid, *recent_issues),
            ).fetchall():
                pred_lookup[(iss, mdl)] = {"s": ps, "hit": sh}

        recent = []
        for iss, num, _ in recent_rows:
            p_map = {m: pred_lookup[(iss, m)] for m in MODEL_ORDER if (iss, m) in pred_lookup}
            recent.append({"issue": iss, "number": num, "size": get_size(num), "color": get_color(num), "violet": has_violet(num), "preds": p_map})

        freq = [0] * 10
        for _, num, _ in rows:
            freq[num] += 1

        # Immutable Session Ledger stats & entries (wins/losses never change when model switches!)
        led_rows = conn.execute(
            """
            SELECT issue, model, pred_size, p_big, actual_number, size_hit
            FROM ledger
            WHERE game=? AND actual_number IS NOT NULL
            ORDER BY length(issue), issue
            """,
            (gid,),
        ).fetchall()
        l_tot = len(led_rows)
        l_hits = sum(int(r[5]) for r in led_rows)
        l_today = [r for r in led_rows if r[0].startswith(today)]
        l_cur_s = l_best_s = 0
        llvl = 1
        ll1 = ll2 = ll3 = lbusts = 0
        for r in led_rows:
            if int(r[5]) == 1:
                if llvl == 1: ll1 += 1
                elif llvl == 2: ll2 += 1
                else: ll3 += 1
                llvl = 1; l_cur_s += 1
                if l_cur_s > l_best_s: l_best_s = l_cur_s
            else:
                l_cur_s = 0
                if llvl >= 3: lbusts += 1; llvl = 1
                else: llvl += 1
        ledger_stats = {
            "total": l_tot, "hits": l_hits, "misses": l_tot - l_hits,
            "win_pct": round((l_hits / l_tot) * 100.0, 1) if l_tot else None,
            "win_z": round((l_hits - 0.5 * l_tot) / math.sqrt(0.25 * l_tot), 2) if l_tot >= 5 else None,
            "today_total": len(l_today), "today_hits": sum(int(r[5]) for r in l_today),
            "last10": [int(r[5]) for r in led_rows[-10:]],
            "streak": l_cur_s, "best_streak": l_best_s,
            "lvl": {"cur": llvl, "l1": ll1, "l2": ll2, "l3": ll3, "busts": lbusts},
        }
        ledger_recent = [
            {"issue": r[0], "model": r[1], "pred_size": r[2], "number": int(r[4]), "size": get_size(int(r[4])), "hit": int(r[5])}
            for r in reversed(led_rows[-40:])
        ]

        games_out[gid] = {
            "id": gid, "label": g["label"], "title": g["title"], "period_ms": g["period_ms"],
            "current_period": cp, "latest_issue": rt.get("latest_issue"),
            "last_sync": rt.get("last_sync"), "last_error": rt.get("last_error"),
            "current_preds": current_preds, "leader_id": leader_id,
            "ledger_stats": ledger_stats, "ledger_recent": ledger_recent,
            "consensus": consensus, "stats": stats, "diag": diag,
            "recent": recent, "freq": freq,
        }

    cross_period, monthly = compute_cross_period_and_monthly(conn)
    return {
        "server_time_ms": int(now * 1000),
        "uptime_sec": int(now - STARTED_AT),
        "models": ALL_MODELS,
        "games": games_out,
        "cross_period": cross_period,
        "monthly": monthly,
    }


def make_handler(conn_factory):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "*")

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html", "/live.html"):
                body = HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self._cors()
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/state":
                conn = conn_factory()
                try:
                    body = json.dumps(build_state_payload(conn)).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self._cors()
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                finally:
                    conn.close()
                return
            if path == "/api/export-csv":
                conn = conn_factory()
                try:
                    lines = ["month,game,issue,number,size,color"]
                    for g in GAMES:
                        gid = g["id"]
                        for iss, num, col in conn.execute(
                            "SELECT issue, number, COALESCE(color,'') FROM draws WHERE game=? ORDER BY length(issue), issue",
                            (gid,),
                        ).fetchall():
                            mk = f"{iss[:4]}-{iss[4:6]}" if (len(iss) >= 6 and iss[:6].isdigit()) else ""
                            lines.append(f"{mk},{gid},{iss},{num},{get_size(int(num))},{get_color(int(num))}")
                    body = ("\n".join(lines) + "\n").encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="wingo-draws-{utc_today_key()}.csv"')
                    self._cors()
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                finally:
                    conn.close()
                return
            if path == "/api/export":
                conn = conn_factory()
                try:
                    out = {}
                    for g in GAMES:
                        gid = g["id"]
                        draws = [{"issue": r[0], "number": r[1], "color": r[2], "ts": r[3]}
                                 for r in conn.execute("SELECT issue, number, color, ts FROM draws WHERE game=? ORDER BY length(issue), issue", (gid,)).fetchall()]
                        out[gid] = {"draws": draws}
                    body = json.dumps({"exported_at": datetime.now(timezone.utc).isoformat(), "games": out}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Disposition", f'attachment; filename="wingo-100-db-{utc_today_key()}.json"')
                    self._cors()
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                finally:
                    conn.close()
                return
            self.send_response(404)
            self._cors()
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
    print(f"WinGo 100-Model Live Server running at http://{HOST}:{PORT} (DB: {DB_PATH}, Models: {len(ALL_MODELS)})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
