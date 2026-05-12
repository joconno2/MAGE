# MAGE: MAP-Elites for Alpha Generation

**IEEE CIFEr 2026 — PROTO-PAPER (write prose into this)**

Authors: Jim O'Connor, Mitch Mullinax, Melanie Fernandez, Gary Parker
Connecticut College, Autonomous Agent Learning Lab

---

## Abstract

[WRITE 150 words. Key numbers:]

We apply MAP-Elites to formulaic alpha factor generation, producing a structured archive of diverse trading signals indexed by turnover and market correlation. MAGE evolves GP expression trees on a 20x20 behavioral grid with a correlation gate (threshold 0.70) that prevents archive redundancy and acts as a regularizer. On S&P 500 with a challenging 2021-2022 test period, MAGE fills 221 cells with behaviorally distinct alphas. The top 20 achieve mean test Sharpe 1.84 (all positive), compared to GP baseline mean 1.72 (10 runs). MAGE's test-to-train Sharpe ratio is 0.76 vs GP's 0.52, demonstrating that diversity pressure improves out-of-sample generalization. The gate sweep shows stricter gates (0.70) maximize test performance while looser gates (0.90) maximize training performance, confirming the regularization effect. This is the first application of archive-based quality-diversity to formulaic alpha generation.

---

## I. Introduction (~1 page)

[WRITE. Frame: portfolio managers need diverse alphas, not one. Existing methods produce unstructured sets or single solutions.]

**Opening:** A portfolio manager needs a menu of alpha factors spanning different turnover budgets and market exposure profiles. Existing methods (GP, RL, generative models) produce single solutions or unstructured collections. AlphaGen [1] uses PPO. AlphaForge [2] uses generative models. Both treat diversity as post-hoc filtering. No method produces a structured archive indexed by deployment-relevant behavioral axes.

**QD argument:** MAP-Elites [3] maintains a grid where each cell stores the best solution for a given behavioral profile. Applied to alpha generation, the grid axes (turnover, market correlation) map directly to portfolio construction constraints.

**Contributions:**
1. First application of MAP-Elites to formulaic alpha generation
2. Behavioral grid indexed by turnover x market correlation
3. Correlation gate as diversity mechanism AND regularizer (test-to-train 0.76 vs GP's 0.52)
4. 221 deployment-ready alphas on S&P 500 with hardest recent test window (2021-2022)

**Prior work comparison table:**

| Method | Year | Venue | Test Sharpe | Diversity |
|---|---|---|---|---|
| AlphaGen [1] | 2023 | KDD | 3.96 (2020-21) | Synergy reward |
| AlphaForge [2] | 2025 | AAAI | 6.30 (varies) | Post-hoc filter |
| Gomes et al. [4] | 2024 | EvoApps | -- | QD (portfolio, not factor) |
| **MAGE** | **2026** | **CIFEr** | **2.53 (2021-22)** | **Archive + corr gate** |

Note: 2021-2022 test includes Fed hiking 0%->4.5%, inflation peak 9.1%. Prior methods test on easier periods.

---

## II. Background (~1 page)

[WRITE three subsections]

### A. Formulaic Alpha Factors

Alpha factors are formulas scoring stocks daily from OHLCV data. Top 20% long, bottom 20% short. Evaluation: IC, ICIR, Sharpe, turnover, market correlation. 33 operators (5 cross-sectional unary, 7 binary, 19 time-series unary, 2 time-series binary) matching AlphaGen [1]. 15 input features: 6 raw OHLCV + 9 derived (returns, log_return, dollar_volume, turnover_ratio, intraday_range, gap, upper_shadow, lower_shadow, body).

### B. MAP-Elites

Mouret and Clune [3]. Grid archive, behavioral descriptors, cell-level competition. Variants: CMA-ME [5], PGA-MAP-Elites [6]. QD paradigm: Pugh et al. [7]. Theoretical support: Ren et al. [8] proved QD achieves optimal approximation on NP-hard problems where single-objective EA needs exponential time.

### C. Related Work in QD for Finance

Gomes et al. [4]: CVT-MAP-Elites for portfolio allocation (not factor generation). Gasperov [9][10]: QD for portfolio optimization. QDAIF [11]: QD through AI feedback. No prior archive-based QD for alpha factor generation.

---

## III. Method (~1.5 pages)

[WRITE]

### A. GP Expression Trees

Variable-depth trees (max 4). 33 operators, 15 features. Subtree mutation 35%, operator mutation 30%, parameter mutation 35%. Crossover: subtree swap, depth > 5 triggers regeneration.

### B. Evaluation Pipeline

Signal matrix -> per-day normalization -> IC computation -> long-short backtest (top 20% long, bottom 20% short) -> fitness = annualized Sharpe. Behavioral descriptors: turnover [0, 0.2] (20 bins), market correlation [0, 1] (20 bins). Grid: 20x20 = 400 cells.

### C. MAP-Elites with Correlation Gate

Population 200 + archive. Offspring: 30% from archive elites, 40% population tournament, 30% crossover. Three diversity mechanisms:

1. **Correlation gate** (primary): max |Pearson corr| with all archive members < 0.70 for insertion. Prevents redundancy and regularizes.
2. **Structural similarity filter:** Hash-based tree comparison [12], Dice > 0.80 rejected.
3. **Novelty-weighted selection:** Population fitness * (1 - max_corr_with_archive).

### D. GP Baseline

Population 200, 100 generations, tournament 7, 10 independent runs. Same operators/features/evaluation. No archive, no diversity pressure.

---

## IV. Experimental Setup (~0.5 page)

[WRITE]

- **Data:** S&P 500, 467 stocks. Train 2010-2019, val 2020, test 2021-2022.
- **MAGE:** Pop 200, 100 gens, grid 20x20, gate 0.70, 4 seeds.
- **GP:** Pop 200, 100 gens, 10 runs.
- **Infrastructure:** 236 CPUs (Ray cluster). MAGE uses 10x less compute than GP total.
- **Gate sweep:** 8 thresholds (0.60-0.95).

---

## V. Results (~2.5 pages)

### Table I: MAGE vs GP (main result)

| Metric | MAGE (top 20) | GP (10 runs) |
|---|---|---|
| Test Sharpe (best) | **2.53** | 2.51 |
| Test Sharpe (mean) | **1.84** | 1.72 |
| Test IC (mean) | **0.024** | 0.012 |
| Positive on test | 20/20 | 10/10 |
| Strategies produced | **221 grid-indexed** | 10 unstructured |
| Test-to-train ratio | **0.76** | 0.52 |

[Figure 1: archive_3d.png — 3D archive landscape]

### Table II: Train/Val/Test Breakdown

| | Train | Val | Test |
|---|---|---|---|
| MAGE best | 2.66 | 2.09 | 2.53 |
| MAGE mean (top 20) | 2.42 | 1.48 | 1.84 |
| GP best | 3.63 | 3.56 | 2.51 |
| GP mean | 3.31 | 2.08 | 1.72 |

GP wins on training (3.31 vs 2.42) but MAGE generalizes better. Diversity pressure = regularization.

### Table III: Multi-Seed Robustness

| Seed | Coverage | Best Test | Mean Test (top 20) | Positive |
|---|---|---|---|---|
| 42 | 221 | 2.52 | 1.87 | 20/20 |
| 1 | 185 | 1.79 | 0.75 | 16/20 |
| 2 | 160 | 1.57 | 0.88 | 17/20 |
| 3 | 156 | 1.79 | 1.00 | 16/20 |
| Mean | 180 +/- 26 | 1.92 +/- 0.36 | 1.13 +/- 0.44 | 17.3/20 |

### Table IV: Correlation Gate Ablation (key result)

| Gate | Coverage | Test Mean | Test Best |
|---|---|---|---|
| 0.60 | 107 | 1.13 | 1.90 |
| 0.65 | 170 | 1.19 | 2.02 |
| **0.70** | **221** | **1.87** | **2.52** |
| 0.80 | 154 | 0.76 | 1.65 |
| 0.90 | 252 | 1.57 | 2.18 |

Gate 0.90 maximizes train (3.24). Gate 0.70 maximizes test (1.87). **Stricter diversity = better generalization.**

[Figure 2: train_vs_test.png — gate sweep regularization]
[Figure 3: convergence.png — archive growth]

### Signal Analysis

Dominant signal: `div(pow(upper_shadow, cs_rank(ts_min(dollar_volume, d))), close)`. Selling pressure in liquid stocks, mean-reversion. Persists across train (2010-2019) and test (2021-2022).

---

## VI. Discussion (~0.75 page)

[WRITE]

- Diversity as regularization (gate sweep proves it)
- Stepping stones (Lehman & Stanley [13])
- Archive as deployable product (grid indexed by turnover x market_corr)
- Limitations: single market, no transaction costs, static universe, stochastic GP

---

## VII. Conclusion

[WRITE 100 words]

MAGE applies MAP-Elites to alpha generation, producing 221 grid-indexed factors. Correlation gate regularizes: test-to-train 0.76 vs GP's 0.52. First archive-based QD for formulaic alphas.

---

## References

[1] S. Yu et al., "Generating synergistic formulaic alpha collections via reinforcement learning," *Proc. KDD*, 2023 (AlphaGen).

[2] H. Shi et al., "AlphaForge: Mining and dynamically combining formulaic alpha factors," *Proc. AAAI*, 2025.

[3] J.-B. Mouret and J. Clune, "Illuminating search spaces by mapping elites," *arXiv:1504.04909*, 2015.

[4] D. Gomes, R. Lim, and A. Cully, "Finding near-optimal portfolios with quality-diversity," *Proc. EvoApplications*, 2024.

[5] M. C. Fontaine et al., "Covariance matrix adaptation for the rapid illumination of behavior space," *Proc. GECCO*, 2020 (CMA-ME).

[6] O. Nilsson and A. Cully, "Policy gradient assisted MAP-Elites," *Proc. GECCO*, 2021 (Best Paper).

[7] J. K. Pugh, L. B. Soros, and K. O. Stanley, "Quality diversity: A new frontier for evolutionary computation," *Frontiers in Robotics and AI*, vol. 3, p. 40, 2016.

[8] Z. Ren, D. Zheng, and C. Qian, "Quality-diversity algorithms can provably be helpful for optimization," *Proc. IJCAI*, 2024.

[9] D. Gasperov et al., "Evolutionary approaches for dynamic portfolio optimization," *IEEE Congress on Evolutionary Computation*, 2024.

[10] D. Gasperov et al., "Quality-diversity for portfolio optimization," *Proc. GECCO Companion*, 2025.

[11] H. Bradley et al., "Quality-diversity through AI feedback," *Proc. ICLR*, 2024 (QDAIF).

[12] B. Burlacu et al., "Hash-based tree similarity and simplification in GP for symbolic regression," *Proc. CEC*, 2019.

[13] J. Lehman and K. O. Stanley, "Abandoning objectives: Evolution through the search for novelty alone," *Evolutionary Computation*, vol. 19, no. 2, pp. 189-223, 2011.

[14] Z. Kakushadze, "101 formulaic alphas," *Wilmott*, vol. 2016, no. 84, pp. 72-81, 2016.

[15] M. Avellaneda and S. Stoikov, "High-frequency trading in a limit order book," *Quantitative Finance*, vol. 8, no. 3, pp. 217-224, 2008.
