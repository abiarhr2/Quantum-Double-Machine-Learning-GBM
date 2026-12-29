# Literature and proposed controlled experiments

Full texts were consulted through the journal HTML/PDF for Moussa and arXiv HTML/PDF for Herbst, including their methods, figure captions, result tables and limitations. The Moussa author manuscript was cross-checked against the published journal version. References below use section and figure numbers to avoid PDF pagination differences.

| Source and location | Published evidence and limits | Experiment 09 coverage | Provisional Experiment 10 hypothesis |
|---|---|---|---|
| Moussa, Patel, Dunjko, Bäck and van Rijn, 2024, Sections 3.2–3.4, 5.1–5.3, Table 3, Figures 1 and 5 | Random configurations and validated forests support variance attribution. Seven datasets, accuracy and a different circuit family limit transfer. | Adaptive conditional grids and log loss | Assess coverage, use paired conditional sensitivity and complete-grid decomposition. |
| Same source, Section 5.4, Figures 7–8 and Section 6 | Priors and Hyperband were assessed using surrogate-driven experiments. Surrogate bias and the reference domain affect interpretation. | Early stopping traces only | Require comparable budget assessment and retention checks before early elimination. |
| Herbst, De Maio and Brandic, 2024, Sections 3.3, 5.2 and 6, Figure 4 and Table 6 | Initialization effects varied. Matching beta moments often removed differences, motivating scale/shape separation. | Gaussian SD search | Compare centered/scaled beta with its moment-matched Gaussian control. Beta(2,5) is our provisional choice. |
| Same source, Sections 3.2 and 5.3, Figures 5–6 | COBYLA, SPSA and Nelder–Mead comparisons were dataset-dependent. Adam was absent. | Adam only | Compare Adam with optimizer-specific COBYLA/SPSA under explicit call and runtime accounting. |
| Same source, Sections 3.3–3.4, 5.5–5.7 and 6.1, Figures 7–9 | Ansatz and feature-map results depend on dataset, initialization, noise and simulator. | RY, default CNOT ranges and re-uploading | Test linear CNOT or RX/IQP individually when Experiment 09 evidence supports their priority. |

Sources are [Moussa et al., Machine Learning 113, 1941–1966](https://link.springer.com/article/10.1007/s10994-023-06389-8) and [Herbst et al., arXiv:2403.18579v1](https://arxiv.org/html/2403.18579v1).

All numerical settings in configs/provisional_candidates.json are provisional project choices. No published result establishes an optimum for GBM/GSM. Identity-block initialization remains deferred pending a separately reviewed inverse-block circuit, with [Grant et al. (2019)](https://arxiv.org/abs/1903.05076) as additional background.

Experiment 10 now restricts every candidate to one initial encoding stage. This is a conservative design choice for the 183-patient cohort, intended to limit unnecessary expressivity and potential overfitting. It is not evidence that re-uploading causes overfitting. Experiment 09 D1 is preserved and will supply the paired validation evidence. RY/RX/IQP comparisons remain provisional single-stage alternatives. No new depth, re-uploading or progressive-training grid is automatically repeated.
