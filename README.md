<div align="center">

# Black-winged Kite Algorithm vs Ant Lion Optimizer vs Grey Wolf Optimizer

**Code, data and extended experiments for our IEEE paper on nature-inspired global optimization**

[![Paper](https://img.shields.io/badge/IEEE-10.1109%2FIEEECONF64992.2025.10962946-00629B?logo=ieee&logoColor=white)](https://doi.org/10.1109/IEEECONF64992.2025.10962946)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#reproduce-everything)
[![tests](https://github.com/ArinSrini/BWKA-ALO-GWO-Comparative-Analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/ArinSrini/BWKA-ALO-GWO-Comparative-Analysis/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

> **Comparative Analysis of the Black-winged Kite Algorithm (BWKA) with Ant Lion Optimizer and Grey Wolf Optimizer using Benchmark Functions for Global Optimization**
> Narayanan Ganesh, Aravind Shankar R, **Srinivasan Arindham**, Arvind Venkat Ramanan
> *2025 AI-Driven Smart Healthcare for Society 5.0* (IEEE), Kolkata, India, 14-15 Feb 2025, pp. 131-136
> [doi:10.1109/IEEECONF64992.2025.10962946](https://doi.org/10.1109/IEEECONF64992.2025.10962946) · [IEEE Xplore](https://ieeexplore.ieee.org/document/10962946) · School of Computer Science and Engineering, VIT Chennai

The paper compares the **Black-winged Kite Algorithm (BWKA)**, a 2024 metaheuristic modelled on how black-winged kites hover, dive and migrate, against two established swarm optimizers, the **Ant Lion Optimizer (ALO)** and the **Grey Wolf Optimizer (GWO)**, on twelve benchmark functions, and proposes a **BWKA-PSO hybrid** as future work.

This repository turns that study into a reproducible package and then pushes it further: a tested Python implementation of all algorithms, a 30-run statistical re-evaluation with significance tests, an implementation of the hybrid the paper proposed, and a robustness study that the original protocol could not see.

---

## Highlights

| | Finding |
|---|---|
| 🥇 | **BWKA ranks first** on the paper's suite (Friedman average rank **1.17** of 5). It beats GWO on 10/12 functions and ALO on 12/12 (Wilcoxon rank-sum, p < 10⁻⁶), and reaches **exactly 0** on Rastrigin (F10) and Griewank (F12) in all 30 runs. |
| ⚖️ | The ranking **holds at an equal budget**. BWKA evaluates each kite twice per iteration, so we re-scored every run at 15,000 function evaluations. BWKA still beats GWO on 10/12 functions. |
| 🔀 | **The paper's proposed BWKA-PSO hybrid works.** Implemented here, it switches from BWKA to PSO on an iteration threshold or on stagnation. At an equal evaluation budget it **ties BWKA for first place** (rank 1.58 each), and over 500 iterations it needs about 27 % fewer evaluations than BWKA. |
| 🎯 | **Centre bias.** All twelve functions have their optimum at the origin. Moving it away (as the CEC suites do) changes the picture sharply: BWKA falls **from first to last** (Friedman rank 1.17 → 4.42) and GWO degrades too, while ALO is essentially unaffected. The **hybrid becomes the best algorithm overall** and beats plain BWKA on all 12 shifted functions. |
| 🔬 | **A one-line implementation detail is worth ~97 orders of magnitude.** The official BKA MATLAB code scales the migration step by a *single* Cauchy number. Drawing one per dimension, as the equations are usually read, turns 2.8 × 10⁻⁹⁴ on the Sphere function into 1.1 × 10³. |

---

## Contents

- [The paper](#the-paper)
- [What this repository adds](#what-this-repository-adds)
- [Results](#results)
- [Reproduce everything](#reproduce-everything)
- [Use the optimizers in your own code](#use-the-optimizers-in-your-own-code)
- [Repository layout](#repository-layout)
- [Citation](#citation)

---

## The paper

### Algorithms

| Algorithm | Inspiration | Exploration | Exploitation |
|---|---|---|---|
| **BWKA** (Wang et al., 2024) | Black-winged kites hovering, diving on prey and migrating | Cauchy-distributed migration steps relative to a leader kite | Hover-and-dive "attack" moves that shrink as `n = 0.05·exp(-2(t/T)²)` |
| **GWO** (Mirjalili et al., 2014) | Leadership hierarchy and encircling of grey wolves | Coefficient `\|A\| > 1` pushes wolves away from prey | Positions averaged over the α, β, δ wolves as `a` decays from 2 to 0 |
| **ALO** (Mirjalili, 2015) | Antlions trapping ants in sand cones | Bounded random walks of ants around roulette-selected antlions | Traps shrink with iteration (`I` grows to 10⁶), elitism |

### Method

<p align="center"><img src="figures/paper/architecture.png" width="300" alt="Study pipeline from the paper: input set-up, execution of BWKA, ALO and GWO, performance evaluation, comparison and analysis"></p>
<p align="center"><sub><b>Fig. 1 of the paper.</b> Study pipeline: set up benchmarks and parameters, run each optimizer, collect metrics, compare.</sub></p>

### Benchmark suite (D = 30, global minimum f(x\*) = 0 at x\* = 0)

| | Function | f(x) | Range | Type |
|---|---|---|---|---|
| F1 | Sphere | $\sum_{i} x_i^2$ | [-100, 100] | unimodal |
| F2 | Schwefel 2.22 | $\sum_i \lvert x_i\rvert + \prod_i \lvert x_i\rvert$ | [-10, 10] | unimodal |
| F3 | Schwefel 1.2 | $\sum_i \big(\sum_{j\le i} x_j\big)^2$ | [-10, 10] | unimodal |
| F4 | Schwefel 2.21 | $\max_i \lvert x_i\rvert$ | [-10, 10] | unimodal |
| F5 | Weighted fourth power | $\sum_i i\,x_i^4$ | [-1.28, 1.28] | unimodal |
| F6 | Sum of different powers | $\sum_i \lvert x_i\rvert^{i}$ | [-1, 1] | unimodal |
| F7 | Weighted sphere | $\sum_i i\,x_i^2$ | [-10, 10] | unimodal |
| F8 | Mixed power terms | $\sum_i \big(x_i^2 + 0.5D\,x_i^2 + 0.5D\,x_i^4\big)$ | [-5, 10] | unimodal |
| F9 | Scaled fourth power | $\sum_i 0.5D\,x_i^4$ | [-100, 100] | unimodal |
| F10 | Rastrigin | $\sum_i \big(x_i^2 - 10\cos(2\pi x_i) + 10\big)$ | [-5.12, 5.12] | multimodal |
| F11 | Alpine N.1 | $\sum_i \lvert x_i \sin x_i + 0.1\,x_i\rvert$ | [-10, 10] | multimodal |
| F12 | Griewank | $\sum_i \frac{x_i^2}{4000} - \prod_i \cos\frac{x_i}{\sqrt{i}} + 1$ | [-600, 600] | multimodal |

<p align="center"><img src="figures/benchmark_landscapes.png" width="100%" alt="3-D surface plots of the twelve benchmark functions in two dimensions"></p>

### Published convergence curves

<p align="center"><img src="figures/paper/convergence_F1_F12.png" width="100%" alt="Convergence curves of BWKA, GWO and ALO on F1 to F12 as published in the paper"></p>
<p align="center"><sub><b>Figs. 14-25 of the paper.</b> Best score vs. iteration for one run per function. BWKA (red) descends in characteristic plateaus-then-drops steps, while GWO (blue) and ALO (green) converge faster early on.</sub></p>

### Published results (Table 1 of the paper)

Best and average scores per function as reported in the paper (the source file in the project was `normalized_scores_across_functions.csv`, i.e. scores normalised per function). Full table with worst and std: [`results/published/table1_published.csv`](results/published/table1_published.csv).

| | BWKA best | BWKA avg | ALO best | ALO avg | GWO best | GWO avg |
|---|---|---|---|---|---|---|
| F1 | 3.30e-18 | 1.70e-06 | 1.03e-08 | 3.60e-07 | 2.08e-21 | 2.42e-07 |
| F3 | 6.38e-11 | 3.33e-08 | 2.37e-10 | 2.24e-09 | 6.63e-20 | 3.93e-09 |
| F5 | 3.42e-27 | 3.85e-10 | 3.57e-15 | 1.19e-10 | 4.09e-33 | 4.45e-11 |
| F6 | 1.61e-25 | 3.24e-11 | 2.67e-13 | 1.19e-11 | 0.00e+00 | 9.25e-12 |
| F8 | 1.82e-19 | 4.56e-07 | 1.32e-08 | 3.01e-07 | 8.28e-21 | 6.84e-08 |
| F10 | 3.12e-08 | 8.34e-08 | 9.42e-08 | 9.69e-08 | 1.97e-19 | 8.60e-09 |
| F12 | 9.63e-11 | 1.64e-08 | 2.73e-09 | 5.86e-09 | 4.06e-11 | 2.44e-09 |

**Paper's conclusions.** BWKA explores more and converges more slowly than GWO and ALO, with a stepped plateau-then-drop pattern. It is competitive or better on harder landscapes (F3, F5, F6, F8, F10, F11) and slower on simple smooth ones (F1, F2, F4). Overall it often outperforms ALO and closely rivals GWO. The paper proposes a **BWKA → PSO hybrid** (BWKA for global search, PSO for exploitation) as future work.

---

## What this repository adds

| | Paper | This repository |
|---|---|---|
| Implementation | Exploratory Jupyter notebook ([`notebooks/original_analysis.ipynb`](notebooks/original_analysis.ipynb)) | Tested, vectorised Python package [`metaheuristics/`](metaheuristics), checked against the authors' MATLAB code ([`matlab/`](matlab)) |
| Protocol | Curves from single runs; normalised statistics | **30 independent runs** per function and algorithm, fixed seeds, common random numbers across algorithms |
| Statistics | Best / average / worst / std | Plus median, **Wilcoxon rank-sum** tests, **Friedman** ranks, and an **equal-function-evaluation** re-scoring |
| Hybrid | Proposed as future work | **Implemented and evaluated** ([`metaheuristics/hybrid.py`](metaheuristics/hybrid.py)) |
| Robustness | Optimum always at the origin | **Shifted-optimum suite** to test for centre bias |
| Ablation | – | Scalar vs per-dimension Cauchy step in BWKA |
| Engineering | – | 55 unit tests, GitHub Actions CI, one-command reproduction, raw data for every run |

---

## Results

All numbers below come from [`results/`](results) and are regenerated by the commands in [Reproduce everything](#reproduce-everything). Settings follow the paper: D = 30, 30 search agents, 500 iterations, now repeated over **30 independent runs**. The full tables (mean ± std for all 6 variants on both suites, every Wilcoxon p-value) are in [`results/RESULTS.md`](results/RESULTS.md).

### 1. Paper protocol, 30 runs: BWKA comes out on top

<p align="center"><img src="figures/results/convergence_standard_paper.png" width="100%" alt="Median convergence curves with inter-quartile bands of BWKA, GWO and ALO on F1-F12"></p>

Mean final fitness over 30 runs (lower is better, bold = best) and two-sided Wilcoxon rank-sum test at α = 0.05:

| | BWKA | GWO | ALO | BWKA vs GWO | BWKA vs ALO |
|---|---|---|---|:---:|:---:|
| F1 | **2.77e-94** | 1.76e-27 | 6.02e-04 | ✅ better | ✅ better |
| F2 | **1.24e-49** | 1.00e-16 | 4.63e+01 | ✅ better | ✅ better |
| F3 | **5.03e-96** | 4.71e-07 | 4.93e+01 | ✅ better | ✅ better |
| F4 | **5.04e-49** | 7.77e-08 | 2.23e+00 | ✅ better | ✅ better |
| F5 | **7.32e-195** | 1.56e-50 | 1.06e-07 | ✅ better | ✅ better |
| F6 | 7.38e-65 | **1.77e-75** | 1.45e-03 | ❌ worse | ✅ better |
| F7 | **5.05e-95** | 1.63e-28 | 5.16e+00 | ✅ better | ✅ better |
| F8 | **2.74e-95** | 4.26e-28 | 4.06e-06 | ✅ better | ✅ better |
| F9 | **2.42e-189** | 4.24e-43 | 1.33e-01 | ✅ better | ✅ better |
| F10 | **0** | 2.08e+00 | 6.30e+01 | ✅ better | ✅ better |
| F11 | **5.08e-49** | 4.15e-04 | 7.95e+00 | ✅ better | ✅ better |
| F12 | **0** | 3.28e-03 | 6.98e-02 | ≈ tie | ✅ better |

BWKA's median curve is a near-straight line on a log scale on most functions: a linear convergence rate. GWO's curves flatten in the second half of the run, and ALO's stay within a few orders of magnitude of the start. GWO beats it only on F6. Exact zeros on F10 and F12 appear as vertical drops to the 10⁻³⁰⁰ floor.

### 2. Equal budget: is BWKA just spending more evaluations?

BWKA's attack and migration phases each evaluate every kite, so 500 iterations cost **30,030** evaluations versus **15,000** for GWO, ALO and PSO. Re-scoring every run at 15,000 evaluations:

| Algorithm | Friedman rank, 500 iterations | Friedman rank, 15,000 evaluations |
|---|:---:|:---:|
| BWKA | **1.17** | **1.58** |
| BWKA-PSO | 2.00 | **1.58** |
| GWO | 2.83 | 2.83 |
| ALO | 4.50 | 4.50 |
| PSO | 4.50 | 4.50 |

At the equal budget, BWKA still beats GWO on 10/12 functions and ALO and PSO on 12/12 (Wilcoxon, α = 0.05).

The conclusions do not change. The paper's iteration-based comparison was therefore not inflated by BWKA's larger budget.

### 3. The BWKA-PSO hybrid from the paper's Future Work

[`bwka_pso`](metaheuristics/hybrid.py) runs BWKA for global search and hands the **whole population** to a constriction-coefficient PSO (χ = 0.7298, c₁ = c₂ = 1.49618). The switch happens at whichever of the paper's two triggers fires first: an **iteration threshold** (50 % of the budget) or **stagnation** (no relative improvement > 10⁻⁶ for 25 iterations).

| Suite | Hybrid vs plain BWKA (Wilcoxon, 12 functions) | Hybrid's Friedman rank | Evaluations used (mean) |
|---|---|:---:|:---:|
| Optimum at origin | better 0 · tie 2 · worse 10 | 2.00 (1.58 at equal budget, tied 1st) | 21,886 vs 30,030 |
| Shifted optimum | **better 12 · tie 0 · worse 0** | **1.75 (1st of 5)** | 22,466 vs 30,030 |

- **When the optimum is at the origin**, BWKA's own contraction is already extremely efficient (see §5), and handing over to PSO halts the exponential descent. The hybrid ends worse than BWKA at 500 iterations, but it uses about 27 % fewer evaluations, and at an equal budget the two tie for first place. On F10 and F12, BWKA reaches exactly 0 early, the stagnation trigger fires (60 of 360 runs), and the hybrid also finishes at exactly 0.
- **When the optimum is shifted**, the hybrid does what the paper hoped. It beats plain BWKA on every function (p ≤ 0.004) and becomes the best of the five algorithms overall, for example on F7 (0.76 vs 696), F9 (8.7 × 10² vs 9.3 × 10⁷) and F6 (1.4 × 10⁻⁷ vs 5.8 × 10⁻⁴).
- **Caveat.** With a 50 % switch point the hybrid has not yet reached its PSO phase at 15,000 evaluations, so under a strict 15k budget on the shifted suite it ranks 3.96. Scheduling the switch by evaluations rather than iterations is the obvious next step.

### 4. Centre bias: what happens when the optimum is not at the origin?

Every function in the paper, as in most of the metaheuristics literature that uses this classic suite, has its optimum at **x\* = 0**, the centre of the search box. An optimizer whose update rules drift toward the origin can then look excellent without really searching. The standard remedy, used by the CEC benchmark suites, is to shift the optimum to a random point. We moved it to a fixed random location in the central 60 % of each box ([`config.json`](results/shifted/config.json)) and reran everything.

<p align="center"><img src="figures/results/center_bias_heatmap.png" width="100%" alt="Heatmap of log10 median final fitness for six algorithm variants on F1-F12, with the optimum at the origin (left) and shifted (right)"></p>

Shifting the optimum costs each algorithm, in median orders of magnitude of final accuracy across the 12 functions:

| BWKA | GWO | BWKA-PSO | BWKA-vector | ALO | PSO |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **−103** | **−30** | −52 | −1.0 | **−0.3** | −0.2 |

- **BWKA drops from first to last** (Friedman rank 1.17 → 4.42). On the shifted suite it loses to GWO on 10/12 functions and to PSO on 12/12. Its 10⁻⁹⁴ on the Sphere becomes 5.1 × 10³.
- **GWO degrades too** (2.83 → 3.33). This reproduces the known *centre bias* of GWO reported by Niu et al. (2019).
- **ALO is essentially shift-invariant**: F1 6.0 × 10⁻⁴ → 8.1 × 10⁻⁴, F8 4.1 × 10⁻⁶ → 4.5 × 10⁻⁶, F12 0.070 → 0.070. Its random walks are bounded relative to the antlions, not to the origin. It is the best algorithm on shifted F1, F8 and F12.
- **The paper's qualitative observations still stand.** BWKA explores more slowly and in steps, and GWO converges fastest early on. The *magnitude* of BWKA's advantage on this suite, however, is tied to where the optimum is. This is the same pitfall discussed for many recent metaheuristics by Kudela (2023).

<p align="center"><img src="figures/results/friedman_ranks.png" width="640" alt="Friedman average rank of each algorithm with the optimum at the origin and with a shifted optimum"></p>

<details>
<summary>Convergence curves on the shifted suite</summary>
<p align="center"><img src="figures/results/convergence_shifted_paper.png" width="100%" alt="Median convergence of BWKA, GWO and ALO on the shifted suite"></p>
</details>

### 5. Ablation: one Cauchy number or thirty?

The BKA paper writes the migration step as `y + C·(y − L)` with `C` Cauchy-distributed. The official MATLAB code computes a 30-dimensional Cauchy vector but then indexes `cauchy_value(:, dim)`, which uses only its **last element**. Every coordinate is therefore scaled by the same random number, so a kite moves along the straight line through itself and the leader, and contracts toward the origin.

| | Sphere F1, optimum at origin | Sphere F1, shifted | Median over F1-F12, origin → shifted |
|---|:---:|:---:|:---:|
| `cauchy="scalar"` (official code) | **2.8 × 10⁻⁹⁴** | 5.1 × 10³ | 10⁻⁹⁹·⁶ → 10¹·⁷ |
| `cauchy="vector"` (per dimension) | 1.1 × 10³ | 1.0 × 10⁴ | 10¹·⁷ → 10²·⁴ |

The scalar step is better in both settings. Its advantage, however, shrinks from **~100 orders of magnitude to a factor of 2-5** once the optimum leaves the origin. Most of BWKA's spectacular accuracy on this suite comes from the interaction between a line-search-like migration step and an optimum at the centre of the box. Anyone re-implementing BKA from the paper's equations alone would get very different numbers from those in the literature.

Both variants are available via `bwka(..., cauchy="scalar" | "vector")`. The default reproduces the authors' code, and therefore the algorithm as it has been benchmarked in the literature.

### What we take away

1. **On the paper's protocol, BWKA is the strongest of the three** and the paper's ranking (BWKA ≳ GWO > ALO) holds, with statistical significance and at an equal evaluation budget.
2. **Benchmarks with the optimum at the origin are not enough.** BWKA and GWO both owe orders of magnitude of their accuracy to it. ALO, the weakest on the original suite, is the most robust once the optimum moves. Shifted (and ideally rotated) functions such as CEC 2017/2022 should be part of any future BWKA evaluation.
3. **The BWKA-PSO hybrid proposed in the paper is worthwhile.** It is the most robust variant here (first on the shifted suite, tied first at equal budget on the original one). Making its switch point budget-aware is the natural next step.
4. **Implementation details matter enough to be reported.** One indexing choice in the reference code changes results by ~100 orders of magnitude, which is why this repository ships tests, seeds, both variants and every raw run.

---

## Reproduce everything

```bash
git clone https://github.com/ArinSrini/BWKA-ALO-GWO-Comparative-Analysis.git
cd BWKA-ALO-GWO-Comparative-Analysis
pip install -r requirements.txt

pytest -q                                                    # 55 tests, < 1 s

python experiments/run_benchmarks.py --suite standard --out results/standard \
       --algorithms BWKA GWO ALO PSO BWKA-PSO BWKA-vector    # ~10 min on 2 cores
python experiments/run_benchmarks.py --suite shifted  --out results/shifted \
       --algorithms BWKA GWO ALO PSO BWKA-PSO BWKA-vector    # ~10 min on 2 cores
python experiments/analyze.py                                # tables + figures
python experiments/plot_landscapes.py                        # benchmark surfaces
```

Seeds are derived from `(suite, function, run)`, so a rerun reproduces `results/` bit-for-bit on the same NumPy version. Every algorithm gets the same seed for the same `(function, run)` pair (common random numbers), which reduces the variance of the comparisons. A short tour with plots is in [`notebooks/quickstart.ipynb`](notebooks/quickstart.ipynb).

## Use the optimizers in your own code

All optimizers share the MATLAB-style signature `(pop, max_iter, lb, ub, dim, fobj, seed=None)`:

```python
import numpy as np
from metaheuristics import bwka, gwo, alo, bwka_pso, get_function

# any objective that maps a (dim,) vector to a float works
def rosenbrock(x):
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))

res = bwka_pso(pop=30, max_iter=500, lb=-5, ub=10, dim=10, fobj=rosenbrock, seed=0)
print(res.best_fitness, res.best_position, res.info)   # info: switch iteration + reason

# built-in suite, optionally with a shifted optimum
lb, ub, dim, f = get_function("F10", dim=30, shift=np.full(30, 1.5))
print(gwo(30, 500, lb, ub, dim, f, seed=1).best_fitness)
```

Each call returns an `OptimizationResult` with `best_fitness`, `best_position`, the best-so-far `curve` per iteration and the cumulative `nfe` (function evaluations) per iteration.

## Repository layout

```
metaheuristics/            Python package
  benchmarks.py            F1-F12 (vectorised, optional optimum shift)
  bwka.py  gwo.py  alo.py  ports of the reference MATLAB implementations
  pso.py   hybrid.py       PSO and the BWKA-PSO hybrid from the paper's future work
experiments/
  run_benchmarks.py        parallel 30-run study, saves every run and curve
  analyze.py               statistics, Markdown tables, figures
  plot_landscapes.py       benchmark surface plots
results/
  published/               Table 1 of the paper
  standard/  shifted/      runs.csv, curves.npz, summary, Wilcoxon, ranks, config
  RESULTS.md               all tables
figures/
  paper/                   figures from the paper
  results/                 figures generated from results/
notebooks/
  original_analysis.ipynb  the exploratory notebook behind the paper
  quickstart.ipynb         5-minute tour of the package
matlab/                    authors' reference MATLAB code (BSD licences)
tests/                     unit tests (pytest)
```

## Citation

If this work or code is useful to you, please cite the paper:

```bibtex
@inproceedings{ganesh2025bwka,
  author    = {Ganesh, Narayanan and R, Aravind Shankar and Arindham, Srinivasan and Ramanan, Arvind Venkat},
  title     = {Comparative Analysis of the Black-winged Kite Algorithm ({BWKA}) with Ant Lion Optimizer and Grey Wolf Optimizer using Benchmark Functions for Global Optimization},
  booktitle = {2025 AI-Driven Smart Healthcare for Society 5.0},
  pages     = {131--136},
  year      = {2025},
  publisher = {IEEE},
  address   = {Kolkata, India},
  doi       = {10.1109/IEEECONF64992.2025.10962946}
}
```

## Acknowledgements and references

The study was carried out at the School of Computer Science and Engineering, VIT Chennai, under the supervision of Dr. Narayanan Ganesh. The MATLAB implementations in [`matlab/`](matlab) are the original authors' code, redistributed under their BSD licences.

- J. Wang, W. Wang, X. Hu et al. Black-winged kite algorithm: a nature-inspired meta-heuristic for solving benchmark functions and engineering problems. *Artificial Intelligence Review* 57, 98 (2024). [doi:10.1007/s10462-024-10723-4](https://doi.org/10.1007/s10462-024-10723-4)
- S. Mirjalili, S. M. Mirjalili, A. Lewis. Grey Wolf Optimizer. *Advances in Engineering Software* 69, 46-61 (2014). [doi:10.1016/j.advengsoft.2013.12.007](https://doi.org/10.1016/j.advengsoft.2013.12.007)
- S. Mirjalili. The Ant Lion Optimizer. *Advances in Engineering Software* 83, 80-98 (2015). [doi:10.1016/j.advengsoft.2015.01.010](https://doi.org/10.1016/j.advengsoft.2015.01.010)
- J. Kennedy, R. Eberhart. Particle swarm optimization. *Proc. ICNN'95*, 1942-1948 (1995). [doi:10.1109/ICNN.1995.488968](https://doi.org/10.1109/ICNN.1995.488968)
- P. Niu, S. Niu, N. Liu, L. Chang. The defect of the Grey Wolf optimization algorithm and its verification method. *Knowledge-Based Systems* 171, 37-43 (2019). [doi:10.1016/j.knosys.2019.01.018](https://doi.org/10.1016/j.knosys.2019.01.018)
- J. Kudela. The evolutionary computation methods no one should use. arXiv:2301.01984 (2023). [arxiv.org/abs/2301.01984](https://arxiv.org/abs/2301.01984)
- M. Clerc, J. Kennedy. The particle swarm: explosion, stability, and convergence in a multidimensional complex space. *IEEE Trans. Evol. Comput.* 6(1), 58-73 (2002). [doi:10.1109/4235.985692](https://doi.org/10.1109/4235.985692)

Code is released under the [MIT License](LICENSE).
