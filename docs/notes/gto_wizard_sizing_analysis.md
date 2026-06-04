# GTO Wizard Opponent Sizing Analysis

**Dataset:** `HUNL200BB_v2_api.jsonl` — 206 completed hands, HUNL 200BB (100bb starting stack, blinds 50/100)

---

## Preflop Sizings

| Action | GTO Wizard (Villain) | Stanford PokerLM (Hero) | Delta |
|---|---|---|---|
| **Open** | 2.25bb median, 2.40bb mean (150% pot) | 2.00bb median, 3.86bb mean (256% pot) | Hero −0.25bb median |
| **3-Bet** | 10.00bb median, 11.07bb mean (308% pot) | 8.00bb median, 9.32bb mean (267% pot) | Hero −2bb smaller |
| **4-Bet** | 150.00bb median, 107.86bb mean (282% pot) | 18.00bb median, 50.34bb mean (218% pot) | Hero −132bb far smaller |

### Notes
- Villain's open is very consistent: tight range of **2.2–2.8bb** with median 2.25bb.
- Hero's mean open inflates to 3.86bb due to occasional large raises (up to 20bb); median is a more representative 2.0bb.
- Villain 3-bets to ~10bb (~3x the open), slightly larger than hero's 8bb.
- **Biggest divergence: 4-bet sizing.** Villain near-shoves with median 150bb; hero mini-4-bets at 18bb. Hero is pricing villain in with tiny 4-bets instead of jamming or folding — a significant leak.

---

## Postflop Sizings

| Street / Action | GTO Wizard | Hero | Delta |
|---|---|---|---|
| **Flop 1st Bet** | 27.6bb median (46% pot) | 15.0bb median (422% pot*) | Villain +12.6bb larger |
| **Flop Raise** | 10.6bb (74% pot) | 41.1bb median (121% pot) | Hero much larger (small n) |
| **Turn 1st Bet** | 36.8bb median (73% pot) | 15.0bb median (58% pot) | Villain +21.8bb larger |
| **Turn Raise** | 100.0bb median (135% pot) | 75.0bb median (179% pot) | Similar |
| **Turn Re-Raise** | 160.6bb median (120% pot) | 155.0bb median (154% pot) | Similar |
| **River 1st Bet** | 73.3bb median (57% pot) | 50.0bb median (68% pot) | Villain +23.3bb larger |
| **River Raise** | — (no data) | 164.0bb median (332% pot) | — |

*Hero's flop bet pot% is inflated because hero frequently bets into very small pots (limped/checked-down boards).

### Notes
- **Villain rarely bets the flop** (n=2 as aggressor) — consistent with GTO range-checking from BB to protect the checking range. When villain is SB (IP), c-bet frequency is ~60%.
- Villain's flop sizing when it does bet: ~half-pot (46%).
- On turn and river, villain sizes up significantly: **73% pot on turn, 57% pot on river** (median), with high-variance overbets mixed in (mean river bet is 154% pot — polarized bluff/value).
- Hero's postflop bets are smaller than villain's on turn and river, but with very high variance (stdev on flop pot% = 6.7x), indicating unsystematic sizing without clear range partitioning.

---

## Villain Action Frequency by Street

| Street | Check | Bet | Call | Fold |
|---|---|---|---|---|
| Flop (as BB/OOP) | **100%** | 0% | 0% | 0% |
| Flop (as SB/IP) | 0% | **60%** | 20% | 20% |
| Turn (as BB) | 45% | 40% | 15% | 0% |
| Turn (as SB) | 0% | **67%** | 33% | 0% |
| River (as BB) | 20% | 40% | 30% | 10% |
| River (as SB) | 0% | 50% | 50% | 0% |

---

## Key Takeaways

1. **Villain standard open: 2.25bb** — tight, consistent, close to solver-standard 2.0–2.5bb HU open.
2. **Villain standard 3-bet: 10bb** (~3x open) — slightly larger than typical IP 3-bet but standard for BB 3-bet in position OOP.
3. **Villain 4-bets are near-shoves (150bb median)** — polarized jam-or-fold strategy. Hero's 18bb 4-bet is a major exploitable leak.
4. **Villain is a flop check-back machine from BB** — 100% check frequency OOP on flop, consistent with balanced GTO range construction.
5. **Villain escalates sizing on later streets** — turn and river bets approach or exceed pot, reflecting polar value/bluff ranges. Hero's postflop sizing is smaller and inconsistent.
6. **Hero over-bets flop into tiny pots** — high mean pot% (422%) suggests betting without regard to pot size, a common LLM poker failure mode.
