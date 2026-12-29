# Frankenstein-Lab-247

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25760156.svg)](https://doi.org/10.5281/zenodo.25760156)

> **Official Preprint (Zenodo / CERN OpenAIRE):** *Automated Cross-Domain Hypothesis Synthesis and Simulation-Grounded Hallucination Filtering via Multi-Threaded LLM Pipelines* — [Read Preprint (`DOI: 10.5281/zenodo.25760156`)](https://doi.org)

## Overview

**Frankenstein-Lab-247** is a serverless, 6-thread autonomous R&D discovery pipeline deployed on GitHub Actions (`cron: 0 */6 * * *`, 5.5-hour execution windows per marathon batch). It collides random domain fragments across **10 open scientific archives** under structured cognitive constraints, forces LLMs to emit executable numerical validation scripts (`RDKit`, `Brian2`, `SciPy`, `NumPy`, `SymPy`, `NetworkX`), runs up to 3 runtime self-healing retries on `stderr` tracebacks, and filters candidates through two-stage automated thermodynamic refereeing and evolutionary refinement.

## System Architecture

1. **Multi-Archive Stochastic Sampler (`sources.py`):** Queries 16 domain endpoints across **arXiv** (`cond-mat.mtrl-sci`, `physics.app-ph`, `cs.RO`, `q-bio.NC`), **Europe PMC / PubMed**, **OpenAlex**, **CrossRef**, **Semantic Scholar**, **NASA NTRS**, **Internet Archive** (1850–1985 historical monographs), **GBIF**, **iNaturalist**, and **Wikipedia** with randomized pagination offsets.
2. **Ontological Collision Engine (`collider.py`):** 6 concurrent worker threads synthesize cross-domain mechanisms conditioned on four structured lenses (`MULTIVERSE_ARBITRAGE`, `PARACONSISTENT_FUSION`, `FRACTAL_TOPOLOGY_11D`, `OMEGA_POINT_COLLAPSE`) routed across Google Gemma/Gemini models with Groq fallback.
3. **Self-Healing Execution Sandbox (`run_sim`):** Executes generated scripts in an isolated subprocess (25 s timeout), enforces tabular numerical output (`>= 4` data rows), and feeds error tracebacks back to the LLM (`T = 0.1`) for up to 3 automatic repair passes.
4. **Thermodynamic Referee & Evolutionary Upgrade:** Scores valid runs (`1.0–10.0`), triggers a second-round evolutionary refinement pass for mid-high candidates (`7.2 <= score < 8.8`), and archives high-scoring breakthroughs (`>= 7.5`) to `WINNERS.md` via thread-locked Git commits.

## Verified Case Studies & Standalone Benchmarks

To eliminate first-pass LLM simulation artifacts (such as energy conservation drift or ungrounded toy relaxations), top-ranked candidate mechanisms were extracted into standalone, zero-leakage simulation repositories:

- **[ENI-BCI-Resilience](https://github.com)** — Zero-leakage `Session-to-Session` motor imagery benchmark (`PhysioNet EEGBCI`, N = 10) evaluating LMMSE waveform reconstruction under 50% random electrode failure.
- **[SMNI-Spintronic-SNN](https://github.com)** — 15-seed Monte-Carlo simulation of non-collinear antiferromagnetic Mn3SnN `LIF` crossbars (`300 K – 460 K`) with dynamic thermal threshold homeostasis.
- **[APOMORPH-VDW-Metamaterial](https://github.com)** — 2nd-order Runge-Kutta (`RK2`) impact simulation (`2.00 – 12.00 m/s`) of adaptive TaSe2/MoS2 stiffness-switching lattices with AlN piezoelectric energy recovery.
- **[BSPR-3D-PFAS-Reactor](https://github.com)** — 4-way ablation benchmark comparing `LIF` spiking neural power gating and ZIF-8 encapsulation for photocatalytic PFOA remediation.
- **[BAC-Gen-Biocement](https://github.com)** — 28-day 4-way phenomenological ablation benchmark of CO2-fixing *Halomonas* + `Fe3O4` self-healing biocement under 3 cyclic reload shocks.

## How to Cite

```bibtex
@misc{mikhaylov2026frankenstein,
  author       = {Mikhaylov, Slava},
  title        = {{Automated Cross-Domain Hypothesis Synthesis and Simulation-Grounded Hallucination Filtering via Multi-Threaded LLM Pipelines}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25760156},
  url          = {https://doi.org}
}
```
