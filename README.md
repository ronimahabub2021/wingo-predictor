<div align="center">

```
██╗    ██╗██╗███╗   ██╗ ██████╗  ██████╗
██║    ██║██║████╗  ██║██╔════╝ ██╔═══██╗
██║ █╗ ██║██║██╔██╗ ██║██║  ███╗██║   ██║
██║███╗██║██║██║╚██╗██║██║   ██║██║   ██║
╚███╔███╔╝██║██║ ╚████║╚██████╔╝╚██████╔╝
 ╚══╝╚══╝ ╚═╝╚═╝  ╚═══╝ ╚═════╝  ╚═════╝
    SMART PREDICTOR  ·  v2.0
```

# 🎯 WinGo Smart Predictor v2.0

**12-Algorithm Weighted Voting Engine with Markov Chain, Bayesian Updating & Entropy Detection**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Algorithms](https://img.shields.io/badge/Algorithms-12-orange?style=for-the-badge)](wingo_predictor_v2.py)
[![Status](https://img.shields.io/badge/Status-Educational-red?style=for-the-badge)](README.md)

> ⚠️ **For Educational & Data Analysis Purposes Only**

</div>

---

## 📸 Preview

```
══════════════════════════════════════════════════════════════════════
          WINGO ADVANCED PREDICTOR  v2.0
   12-Algorithm · Markov Chain · Bayesian · Entropy Engine
══════════════════════════════════════════════════════════════════════
  Dragon · Balance · Momentum · Pattern · Cluster · Volatility
  Parity · Zone · Markov-2 · Entropy · Gap-Analysis · SessionBias
  Min data: 50  |  Consensus gate: 3/12  |  Fetch: 5s
══════════════════════════════════════════════════════════════════════

──────────────────────────────────────────────────────────────────────
  Period: 20260506100010177   Result: 7 (Big)   Data: 641   Prior: B=51%
──────────────────────────────────────────────────────────────────────
  SIGNAL  : BIG    ◆ SUPER STRONG
  Confidence: ████████████████████░░░░░░░░ 83%
  Score   :  Big  412.3   Small  198.7   Agree  8/12
  Backtest: 61.2%   Session: 58.0% (29/50)   Recent-20: 63.0%
  Entropy : 0.934  (lower = more predictable)
  Logic   : [Markov] Markov-2 (Small,Big)→Big (71% of 17)
──────────────────────────────────────────────────────────────────────
  ✓ Dragon        BIG          78%  w=1.4  Dragon continue (3× Big)
  ✓ Markov        BIG          85%  w=1.7  Markov-2 →Big (71% of 17)
  ✓ Pattern       BIG          81%  w=1.6  Seq-3 match: Big 8/11
  ✓ Momentum      BIG          74%  w=1.2  Big momentum (0.28)
  ✗ Balance       SMALL        69%  w=1.3  Big overload reversal
──────────────────────────────────────────────────────────────────────
```

---

## 🧠 How It Works

This tool uses a **12-algorithm multi-layer voting engine** to analyze WinGo historical data. Each algorithm independently analyzes different statistical patterns, then a weighted voting system combines all signals into a final prediction.

### Architecture

```
Live Data (API)
      │
      ▼
 CSV Storage ──► Load DataFrame
                      │
          ┌───────────┴───────────┐
          │   12 Algorithm Layer  │
          │                       │
          │  ① Dragon/Streak      │
          │  ② Statistical Balance│
          │  ③ Momentum Score     │
          │  ④ Pattern Matching   │
          │  ⑤ Number Cluster     │
          │  ⑥ Volatility (SD)    │
          │  ⑦ Parity Cycle       │
          │  ⑧ Zone Bias          │
          │  ⑨ Markov Chain ★     │
          │  ⑩ Entropy Collapse ★ │
          │  ⑪ Gap Analysis ★     │
          │  ⑫ Session Bias ★     │
          └───────────┬───────────┘
                      │
          ┌───────────▼───────────┐
          │  Weighted Vote Engine │
          │  + Consensus Gate     │
          │  + Bayesian Prior     │
          │  + Sigmoid Calibration│
          └───────────┬───────────┘
                      │
                 Final Signal
              (BIG / SMALL / WAIT)
```

---

## ⚙️ Algorithm Details

| # | Algorithm | Weight | Description |
|---|-----------|--------|-------------|
| 1 | **Dragon/Streak** | 1.4 | Detects streak continuation vs reversal based on historical avg streak length |
| 2 | **Statistical Balance** | 1.3 | Multi-window overload detection (100/50/20 round windows) |
| 3 | **Momentum Score** | 1.2 | Weighted recent trend (last 5/10/20 rounds) |
| 4 | **Pattern Matching** | 1.6 | Order-3 & order-4 sequence lookup in full history |
| 5 | **Number Cluster** | 1.0 | Hot number cooldown / continuation analysis |
| 6 | **Volatility (SD)** | 0.9 | Standard deviation-based regime detection |
| 7 | **Parity Cycle** | 1.0 | Odd/even number imbalance correction |
| 8 | **Zone Bias** | 0.9 | Low(0-2) / Mid(3-6) / High(7-9) zone overload |
| 9 | **Markov Chain ★** | 1.7 | 2nd-order transition probability matrix |
| 10 | **Entropy Collapse ★** | 1.1 | Shannon entropy drop = increased predictability |
| 11 | **Gap Analysis ★** | 0.8 | Overdue number detection for Big/Small sides |
| 12 | **Session Bias ★** | 1.2 | Bayesian-updated session skew detector |

★ = New in v2.0

---

## 🔬 Advanced Features

### Markov Chain (Order-2)
Builds a complete transition table: `(prev2, prev1) → next`. Only fires when empirical probability ≥ 58% with at least 5 historical occurrences.

### Bayesian Prior Updater
Uses a **Beta distribution** `(α, β)` that updates every round based on actual outcomes. The prior starts at 50% and adjusts to reflect true session bias.

### Consensus Gate
Signal is only emitted when **≥3 algorithms agree** on the direction. This cuts false positives significantly.

### Sigmoid Confidence Calibration
Replaces naive linear capping with a proper sigmoid curve:
```
conf = 50 + 47 / (1 + e^(-0.08 * (raw - 60)))
```
Prevents over-inflated confidence on weak signals.

### Rolling Walk-Forward Backtest
Win rate is calculated using proper train/test splits — not in-sample fitting — giving an honest accuracy number.

---

## 🚀 Installation & Usage

### Prerequisites
```bash
pip install pandas requests
```

### Run
```bash
python wingo_predictor_v2.py
```

### Requirements
- Python 3.8+
- Internet connection (fetches live data every 5 seconds)
- Minimum 50 data points before predictions start

---

## 📁 Project Structure

```
wingo-predictor/
│
├── wingo_predictor_v2.py   # Main predictor script
├── wingo_data.csv          # Auto-generated data file (gitignored)
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🛠️ Configuration

Edit these constants at the top of the script:

```python
MIN_DATA        = 50    # Minimum rounds before predicting
FETCH_INTERVAL  = 5     # Seconds between API calls
MIN_CONSENSUS   = 3     # Minimum algorithms that must agree
BACKTEST_WINDOW = 80    # Rounds used for walk-forward backtest
```

---

## 📊 Output Explained

| Field | Meaning |
|-------|---------|
| **SIGNAL** | Final prediction: BIG or SMALL |
| **Confidence** | Sigmoid-calibrated confidence % |
| **Score** | Weighted vote scores for Big vs Small |
| **Agree** | How many algorithms voted for the winner |
| **Backtest** | Walk-forward historical accuracy |
| **Session** | Live accuracy since script started |
| **Recent-20** | Accuracy over last 20 predictions |
| **Entropy** | Shannon entropy (lower = more predictable) |
| **Prior** | Bayesian-updated Big probability |

---

## ⚠️ Disclaimer

> This project is built for **educational purposes** and statistical analysis only.
>
> - WinGo results are **pseudo-random** — no algorithm can guarantee future outcomes
> - Past patterns do **not** predict future results in random number games
> - **Do not use this tool for real money gambling decisions**
> - The author is not responsible for any financial losses
>
> This is a demonstration of applied data science concepts: Markov chains, Bayesian inference, Shannon entropy, and ensemble voting systems.

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.

---

<div align="center">

Made with ❤️ and Python · Educational Project

⭐ Star this repo if you found it interesting!

</div>
