# `interp` — Mechanistic Interpretability & Policy Manifold Toolkit

Prospective interpretability and geometry suite for `ActorCriticEntityTx` checkpoints in `agudo2`.

## Module Layout

- `checkpoints.py`: Discovers compatible `EntityTx` checkpoint bundles across `runs/` (handling extra/missing critic or auxiliary heads by intersecting shared parameter keys), resolves exact `parent_policy_hash` lineage, and joins joint Bradley-Terry Elos (`runs/gauntlet_8anchor_5b_ledger/ledger.sqlite` + `gauntlet_frontier_*.json`) and `1v1`/`2v2`/`3v3` behavioral telemetry (`runs/tier2_ablations/evals/`).
- `manifold.py`:
  - **Weight-Space Trajectory PCA**: Computes raw delta-from-reference SVD ($\theta_t - \theta_{\mathrm{ref}}$) and Li et al. (2018) filter/tensor-normalized PCA, reporting explained variance ratios, PC coordinates, Euclidean distances, and off-manifold residual norms.
  - **Functional Policy Manifold**: Samples real `EntityObs` states via `sim_core.make_sim_group` (`1v1` and `2v2` rollouts), evaluates `actor_logits` + `critic_values` (`v_sparse`) across checkpoints, and computes functional PCA alongside pairwise Jensen-Shannon divergence (JSD), symmetric KL, and top-1 action agreement matrices.
- `conflict.py`: Extracts exact parent $\to$ child task vectors $\tau_{\mathrm{exp}} = \theta_{\mathrm{child}} - \theta_{\mathrm{parent}}$ from `meta.json` `parent_policy_hash` links, computes pairwise cosine matrices across shared `actor_trunk + actor_head` as well as `blocks.0..2`, `actor_head`, and `critic_trunk`, and flags aligned ($\cos > 0.20$), orthogonal, and conflicting ($\cos < 0$) pairs plus alignment with multi-step trunk rays (`10B -> 17B`).
- `traits.py`: Fits L2-regularized (Ridge) linear regression in the top-$k$ PCA subspace with strict leak-free leave-one-out CV $R^2$ to estimate behavioral and Elo trait directions (`high_air_pct`, `aerial_touch_pct`, `ko_first_touch_pct`, `mean_boost`, `1v1_chronos_wr`, `1v1_elo`, `2v2_elo`, `3v3_elo`, etc.) and their pairwise directional cosines.
- `plots.py` & `run_initial_analysis.py`: End-to-end CLI pipeline producing publication-grade figures and `initial_findings.json` in `interp/outputs/`.

## Literature Grounding

- **Trajectory PCA & Filter Normalization**: Li et al. (2018), *Visualizing the Loss Landscape of Neural Nets* (NeurIPS).
- **Functional Policy Manifold**: Harb et al. (2020), *Policy Evaluation Networks* (evaluating policies via behavioral/probabilistic fingerprints on shared probe states).
- **Task Arithmetic & Gradient/Task Conflict**: Ilharco et al. (2023), *Editing Models with Task Arithmetic* (ICLR); Yu et al. (2020), *Gradient Surgery for Multi-Task Learning* (NeurIPS).
- **Subspace Linear Probing**: Top-$k$ PCA Ridge regression with leave-one-out cross-validation to avoid overfitting in $D \approx 2.4\text{M}$ parameter space at $n \sim 20\text{--}40$.

## CLI Usage

```powershell
c:\Users\jneve\Desktop\Projects\agudo2\.venv\Scripts\python.exe -m interp.run_initial_analysis
```

Outputs are written to `interp/outputs/`:
- `01_lineage_trajectory_pca.png`
- `02_weight_vs_functional_pca.png`
- `03_task_vector_conflict_matrix.png`
- `04_trait_directions_and_metrics.png`
- `initial_findings.json`
