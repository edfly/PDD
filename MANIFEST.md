# SpikeRPGNN — Final Submission Package (MANIFEST)

**Manuscript:** *Commanded Firing Rates in Spiking Graph Neural Networks: A Capacity-Matched Evaluation Discipline*
**Author:** Kehui Jiang (Hunan Women's University, Changsha, China)
**Target journal:** *Neurocomputing* (Elsevier), Type 1 Regular article
**Package date:** 2026-11-25
**Main PDF:** 46 pages, 0 LaTeX errors, 0 undefined citations
**Supplementary PDF:** 11 pages | **Cover letter PDF:** 4 pages

---

## 1. File inventory

| Path | Contents |
|---|---|
| `manuscript/` | Main LaTeX source (`SpikeRPGNN.tex`), `references.bib`, Elsevier CAS class/style (`cas-dc.cls`, `cas-common.sty`, `model1-num-names.bst`), and `tables/` (15 generated table fragments, incl. `energy_silicon_table.tex` and the Appendix-C learnable-c control table) |
| `manuscript/SpikeRPGNN.pdf` | **Compiled main manuscript (45 pp)** |
| `supplementary/` | `Supplementary.tex` + compiled `Supplementary.pdf` (11 pp, full proofs of Proposition 4.1 / Theorem 5.1) |
| `cover_letter/` | `Cover_Letter.tex` + compiled `Cover_Letter.pdf` (4 pp) |
| `figures/` | 7 vector figures (PDF) + PNG previews: `graphical_abstract`, `chart_ablation`, `chart_energy`, `chart_pareto`, `fig_c_sensitivity`, `energy_silicon_projection`, `fig_learnable_c_control` |
| `code/` | `spikergnn/` (model package), `msg_baseline/` (capacity-matched MSG* baseline), `scripts/` (reproduction + verification scripts, incl. `neuromorphic_silicon_projection.py` and `make_silicon_figure_pdf.py`), `figureCode/` (figure-generation scripts), `requirements.txt`, `mutag_sop_checkpoint.pt` |
| `results/` | 42 result JSONs — every number in the manuscript is derived from these (incl. `energy_silicon_projection.json`, `gat_baselines_v30.json`, `sigma0_control.json` and the six `s0_*` shards it is merged from, `dd_credit_assignment_signif.json` behind Table `tab:dd_signif`, `learnable_c_control.json` behind Appendix C, `learnable_c_strong.json` behind the strong-curvature mechanism probe of Appendix D, `shd_manifold_flat.json` behind the SHD equal-parameter paragraph in `\S`~\ref{sec:limitations}, and `analysis_v30.json`, whose `significance` block is the 60-cell BH-FDR family) |
| `verification/` | 9-gate machine-verification suite (`check_all.sh` + 16 `*.py`; 9 of them are gating gates, the rest are helpers/specs) |
| `README.md` | How to reproduce / run the gates |

## 2. Machine-verification gates

`bash verification/check_all.sh --compile` → **all 9 gates PASSED**. Point `PY` at an interpreter providing `numpy`, `torch` and `torch_geometric` (the system default `python3` may not provide them):

| # | Gate | Result |
|---|---|---|
| 1 | Data-consistency audit (result JSONs) | **836** checks pass |
| 2 | Table-number traceability (manuscript ↔ data) | **857** checks pass |
| 3 | Hyperparameter disclosure (runtime reflection vs declaration) | **28** checks pass |
| 4 | Algorithm-to-code mapping | **29** steps match |
| 5 | Euclidean-control completeness | **10 / 10** items (9 gate assertions) |
| 6 | Table bold = best-in-column | **82** cells |
| 7 | Narrative-claim recomputation (significance tests + σ=0 control) | **63** checks pass |
| 8 | Venue compliance (*Neurocomputing* / Elsevier mandatory items) | **47** checks pass |
| 9 | Cross-file consistency (manuscript / tables / cover letter / MANIFEST / README) | **63** checks pass |

Note: gates 3–6 read `code/spikergnn` and require `torch` + `torch_geometric`; the remaining gates use only the Python standard library plus `numpy`/`scipy`.

## 3. Key reported numbers (all traced to `results/`)

- **Energy (analytic SOP model, 0.9 pJ/SOP vs 4.6 pJ/FLOP, T=8-aware):** SpikeRPGNN **8.88 µJ/graph** vs capacity- & backbone-matched dense Proto-GIN 13.61 µJ/graph, i.e. a **34.8 %** reduction. (A single-step count that omits the T=8 temporal integration factor would report 1.11 µJ / 91.8 %; that figure is superseded and is retained only as this cautionary note.)
- **Silicon projection (constant-rescaling, NOT a device measurement) — sign reversed under the T-aware accounting.** The same independently re-derived spike-driven SOP counts are re-priced onto published per-event constants of real fabricated chips — Intel Loihi **23.6 pJ/SOP** (Davies et al., 2018) and IBM TrueNorth **26 pJ/SOP** (Merolla et al., 2014). Because the spiking model is charged for all **T=8** integration steps, on the *same* substrate it now **overruns** the dense Proto-GIN reference by roughly **218–233 %** (SpikeRPGNN 3.33×, Euclidean control 3.18×), replacing the superseded 58–60 % saving that a single-step count had produced. **This reversal is reported in the manuscript rather than suppressed:** the paper no longer claims a substrate-matched efficiency gain. What the controllable r̄ provides on this axis is a selectable, reproducible operating point, not a guaranteed saving, since cost scales as T·r̄.
- **Rate controllability:** 115 / 125 main-protocol runs inside target band [0.3, 0.5]; 1-shot std ≤ 0.005 on PROTEINS/ENZYMES.
- **Four adverse cells stated up front (BH-FDR over the complete 60-cell family), after the n>=20 power extension:** Proto-GIN Rdt-M5k 1-shot -4.39 pp (q=0.000, paired n=20); Proto-GAT DD 1-shot -6.70 pp (q=0.032, Welch) and PROTEINS 5-shot -3.35 pp (q=0.010, Welch); and the Euclidean spiking control PROTEINS 5-shot -4.25 pp (q=0.028, paired n=20; the accuracy side of a significant Pareto domination). The legacy Proto-GIN DD 1-shot deficit dissolved with the extension (-2.5 pp, q=0.062), and the apparent Rdt-M5k 1-shot Euclidean deficit dissolved as well (-1.5 pp, q=0.126); only the five Proto-GAT rows remain unequal-count (20 vs 5, Welch). Against the four adverse cells, SpikeRPGNN wins **23** cells significantly, against five of the six baselines in the family (MSG*, Proto-GCN, Proto-SAGE, Proto-GIN, Proto-GAT) and none against the Euclidean spiking control.
- **Capacity-matched MSG\*:** fails as a graph-level few-shot learner under the unified protocol (chance on DD/ENZYMES, near-chance on MUTAG) — no accuracy claim rests on it.
- **Seven-variant ablation + seven-point λ_sr sweep** + BH-FDR testing over **all 60** capacity-matched cells (paired *t*-tests where the two arms share a run count; Welch's *t*-test on the 12 cells where they do not). Effect sizes are Cohen's *d*<sub>z</sub> on the paired cells and standard pooled Cohen's *d* on the Welch cells; the table note states which is which.
- **DD credit-assignment study (§6.5), recomputed and reported as found.** The stored *q*-values had been produced without the BH step-up monotonicisation, which inflated every *q*. Recomputing with the standard step-up procedure (cross-checked against `scipy.stats.false_discovery_control`) drops the minimum *q* from 0.0586 to 0.0195: **4 of the 15** comparisons are now significant at *q*<0.05, and **none of the four involves the estimator the paper adopts**. The §6.5 prose was rewritten to say so instead of repeating the superseded "no scheme attains a significant advantage" claim.

## 3. Limitations (stated in manuscript, cover letter, and README)

1. Energy figures are **analytic estimates, not hardware measurements**. The Loihi/TrueNorth column is a *constant-rescaling projection* of the measured SOP counts onto published per-event constants — it is not a measurement on physical neuromorphic silicon. The ±50 % per-constant sensitivity analysis bounds the analytic projection; priced at Loihi/TrueNorth per-event constants the same-substrate comparison reverses sign (a ~218–233 % overrun), while the absolute edge vs a von-Neumann accelerator is explicitly **not** claimed (24–26 pJ > 4.6 pJ/MAC).
2. The method holds the best mean accuracy in **0 of 10** dataset–shot cells; every cell's best mean belongs to a baseline, by 0.4–6.7 pp. The training objective carries a firing-rate constraint that the accuracy-only baselines do not carry, so an accuracy-only ranking does not test the paper's claim; the Pareto relation quoted in the paper describes the *measured* accuracy–energy pairs, and is **not** the training objective (the rate penalty carries no accuracy term, so it is a constraint, not a weighted scalarization).
3. **Empirical scale is modest**: 5 benchmarks, 5 runs/config (10 on DD & Rdt-M5k 1-shot), fixed CPU budget for all main-table results. The exploratory 2-shot learnable-c control (Appendix C) ran on CUDA and contributes no main-table or energy row.

## 4. Reproduction

```bash
# Regenerate analysis + tables, then verify every number
python code/scripts/analyze_results_v30.py
python code/scripts/paper_tables_to_tex.py
PY=<python-with-torch-and-torch_geometric> bash verification/check_all.sh --compile

# Independent SOP-count check (3 separate implementations agree exactly)
python code/scripts/verify_sop_counting.py --checkpoint code/mutag_sop_checkpoint.pt
```

No neuromorphic hardware was used for the reported results; all energy figures are analytic estimates.

---

Competing interests, funding, CRediT authorship, data availability and the reproducibility statement are declared in the manuscript.
