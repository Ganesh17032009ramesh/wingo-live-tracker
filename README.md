# WinGo Live Tracker

Live multi-period WinGo (`30S`, `1M`, `3M`, `5M`) tracker and statistical model comparison dashboard.

- **Web app (`index.html`)**: Works standalone on GitHub Pages — polls the public `draw.ar-lottery01.com` JSON feeds directly, stores history & locked pre-draw predictions in `localStorage`, compares 25 statistical/ML/heuristic models against a `Random` baseline, and auto-highlights the top Wilson-score model (`Auto #1`).
- **24/7 Local SQLite Server (`server.py` + `live.html`)**: Pure Python stdlib background collector that logs all draws & predictions to SQLite (`data/wingo.db`) even when your browser is closed. Run locally with:
  ```bash
  python3 server.py
  ```
  Then open `http://127.0.0.1:8787`.

> **Disclaimer:** This project is for statistical exploration and entertainment only. Real server-side draws cannot be reliably predicted with guaranteed accuracy.
