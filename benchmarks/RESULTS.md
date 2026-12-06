# Collated Benchmark Results: FedDA → FedGCC → FLOW → FLOW + FedGCC

All experiments were executed locally on Apple Silicon (CPU / MPS) using the Telecom Italia **Milano** (`milano.h5`, 1,344 hourly steps × 9,953 cells) and **Trentino** (`trento.h5`, 1,344 hourly steps × 6,259 cells) datasets. Raw per-run JSON logs are kept locally in `results/` (gitignored), while curated summary tables and figures are stored here in `benchmarks/` and `assets/`.

---

## Phase 1 — FedDA vs. FedAvg & FedAtt Baselines (INFOCOM 2021)

- **Setup:** 100 base stations, `frac=0.1`, 100 rounds, Dual-Stream 2-layer LSTM (`close=3, period=3, hidden=64`), `FedDA` with `cluster=16, rho=0.2, w_epoch=150, w_lr=0.1`.
- **CSV:** [`phase1_baselines_summary.csv`](./phase1_baselines_summary.csv)

| Dataset | Traffic | FedAvg MSE | FedAtt MSE | **FedDA MSE** | Gain vs. FedAvg | FedDA R² | Uplink+Aux (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `milano` | `net` | 0.1097 | 0.1097 | **0.1030** | -6.1% | 0.8628 | 385.09 |
| `milano` | `sms` | 0.3740 | 0.3663 | **0.3435** | -8.2% | 0.7565 | 385.09 |
| `milano` | `call` | 0.0775 | 0.0773 | **0.0708** | -8.6% | 0.8950 | 385.09 |
| `trento` | `net` | 4.8224 | 4.7878 | **4.2106** | -12.7% | 0.5413 | 385.09 |
| `trento` | `sms` | 2.2377 | 2.2163 | **1.9400** | -13.3% | 0.7187 | 385.09 |
| `trento` | `call` | 1.5948 | 1.5865 | **1.1157** | **-30.0%** | 0.6879 | 385.09 |

Reproduces the paper's headline gains (up to ~10% on Milano and 30% on Trentino).

---

## Phase 2 — FedGCC: Gradient Compression & Correlation-Driven FL (IEEE TCCN 2025)

- **Setup:** 100 base stations, `frac=0.1`, 200 rounds, 3-layer `TrafficMLP` (`p=6 → 128 → 128 → 1`, 17,537 params), $\tau=5$ local SGD steps (`local_bs=20`, LR `0.1` with milestones `[100, 150]`), `net` traffic, first 7 weeks train / last 1 week test.
  *(Note: the paper aggregated 10-minute CDRs into SCUs; here we evaluate on the hourly cell-level HDF5 splits for direct continuity with FedDA and FLOW.)*
- **CSV:** [`phase2_fedgcc_table2.csv`](./phase2_fedgcc_table2.csv)

| Dataset | Method | $\gamma$ | MSE | RMSE | MAE | R² | Uplink (MB) | Reduction |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `milano` | FedAvg | 1.00 | 0.1328 | 0.3645 | 0.2735 | 0.8230 | 133.80 | 1× |
| `milano` | FedProx ($\mu=0.1$) | 1.00 | 0.1328 | 0.3644 | 0.2734 | 0.8230 | 133.80 | 1× |
| `milano` | FedAtt | 1.00 | 0.1328 | 0.3645 | 0.2734 | 0.8230 | 133.80 | 1× |
| `milano` | FedGCC (`mean`, no corr) | 0.01 | 0.1404 | 0.3747 | 0.2864 | 0.8129 | 2.67 | 50× |
| `milano` | **FedGCC (`k-relevant`)** | **0.01** | **0.1335** | **0.3654** | **0.2771** | **0.8221** | **2.67** | **50×** |
| `milano` | **FedGCC (`k-relevant`)** | **0.10** | **0.1323** | **0.3638** | **0.2718** | **0.8236** | **26.75** | **5×** |
| `trento` | FedAvg | 1.00 | 1.5292 | 1.2366 | 0.7018 | 0.8334 | 133.80 | 1× |
| `trento` | FedProx ($\mu=0.1$) | 1.00 | 1.5244 | 1.2347 | 0.7007 | 0.8339 | 133.80 | 1× |
| `trento` | FedAtt | 1.00 | 1.5286 | 1.2363 | 0.7011 | 0.8335 | 133.80 | 1× |
| `trento` | FedGCC (`mean`, no corr) | 0.01 | 1.7978 | 1.3408 | 0.7624 | 0.8041 | 2.67 | 50× |
| `trento` | **FedGCC (`k-relevant`)** | **0.01** | **1.5707** | **1.2533** | **0.7134** | **0.8289** | **2.67** | **50×** |
| `trento` | **FedGCC (`k-relevant`)** | **0.10** | **1.3681** | **1.1697** | **0.6716** | **0.8509** | **26.75** | **5×** |

![FedGCC Convergence and Communication Efficiency](../assets/fedgcc_convergence_comm.png)

![FedGCC Parameter Sensitivity on Trentino](../assets/fedgcc_sensitivity.png)

---

## Phase 3 — FLOW: Federated Large Model with LoRA (IEEE ICCT 2025)

- **Setup:** 50 randomly sampled base stations, $L_{\text{hist}}=96\text{h}$, $F=24\text{h}$, last 7 days test, batch size 32, LoRA $r=16, \alpha=32$. Documented defaults for paper-omitted hyperparameters: `patch_len=16, stride=8, d_model=128, lr=1e-3, eta_global=1.0`.
- **CSV:** [`phase3_flow_summary.csv`](./phase3_flow_summary.csv)

### Main Benchmarks vs. Paper Table I (`net` traffic)

| Dataset | Model | Data | Reproduced MSE | Paper Table I MSE | Reproduced MAE | Paper Table I MAE | Uplink (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `milano` | `FLOW (GPT-2)` (full 50 BS) | 100% | **0.2405** | 0.254 | **0.3460** | 0.355 | 3,681.44 |
| `milano` | `FLOW (BERT)` (full 50 BS) | 100% | **0.2320** | 0.238 | **0.3375** | 0.343 | 1,712.69 |
| `trento` | `FLOW (BERT)` (`client_frac=0.2`) | 100% | 3.0351 | 2.902 | **0.9262** | 0.925 | 685.08 |
| `trento` | `DLinear` (few-shot) | 5% | 3.1333 | — | 1.0403 | — | 0.00 |
| `trento` | **`FLOW (BERT)` (few-shot)** | **5%** | **2.3342** | 3.363 (avg) | **0.9065** | 0.979 (avg) | 685.08 |

### Hyperparameter & Component Ablation (`milano.h5` `net`, `FLOW(BERT)`, `client_frac=0.2`)

| Variant | MSE | MAE | R² | Delta vs. Reference |
| :--- | ---: | ---: | ---: | ---: |
| **Reference (`patch=16/8`, `lr=1e-3`, +prompt, +LoRA)** | **0.2358** | **0.3425** | **0.6776** | baseline |
| `lr=5e-4` | 0.2360 | 0.3435 | 0.6773 | +0.1% |
| `patch=24/8` | 0.2375 | 0.3434 | 0.6752 | +0.7% |
| `patch=8/4` | 0.2405 | 0.3476 | 0.6711 | +2.0% |
| `--no_lora` (frozen backbone) | 0.2727 | 0.3781 | 0.6271 | **+15.6% worse** |
| `--no_prompt` (no structured prompt) | 0.2767 | 0.3758 | 0.6217 | **+17.3% worse** |

![FLOW Reproduction and Ablation](../assets/flow_benchmarks_ablation.png)

---

## Phase 4A — Extension: FLOW + FedGCC (Sparse, Correlation-Driven Federated LoRA)

- **Idea:** Apply FedGCC's Top-$\gamma$ magnitude sparsification, error feedback, and `k-relevant` Pearson correlation aggregation directly to FLOW's trainable parameters (`897,944` params = 0.81% of BERT-base: Modal Alignment + LoRA adapters + Output Head).
- **Setup:** `milano.h5` (`net`), `FLOW(BERT)`, 10 rounds × 5 batches, `client_frac=0.2`, `k=4`, Apple Silicon MPS.
- **CSV:** [`phase4a_flow_fedgcc_tradeoff.csv`](./phase4a_flow_fedgcc_tradeoff.csv)

| Experiment | $\gamma$ | Agg | Error Feedback | MSE | MAE | R² | Uplink (MB) | Savings |
| :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| FLOW (Dense baseline) | 1.00 | `mean` | N/A | 0.2358 | 0.3425 | 0.6776 | 342.54 | 1.0× |
| FLOW + FedGCC (100%) | 1.00 | `k-relevant` | N/A | 0.2430 | 0.3507 | 0.6677 | 342.54 | 1.0× |
| **FLOW + FedGCC (10%)** | **0.10** | **`k-relevant`** | **Yes** | **0.2648** | **0.3674** | **0.6379** | **68.51** | **5.0×** |
| **FLOW + FedGCC (5%)** | **0.05** | **`k-relevant`** | **Yes** | **0.2977** | **0.3978** | **0.5929** | **34.25** | **10.0×** |
| FLOW + FedGCC (1%) | 0.01 | `k-relevant` | Yes | 0.3936 | 0.4809 | 0.4618 | 6.85 | 50.0× |
| FLOW + Top-k (10%, no corr) | 0.10 | `mean` | Yes | 0.2718 | 0.3738 | 0.6283 | 68.51 | 5.0× |
| FLOW + Top-k (1%, no corr) | 0.01 | `mean` | Yes | 0.3976 | 0.4838 | 0.4563 | 6.85 | 50.0× |
| FLOW + FedGCC (1%, **no EF**) | 0.01 | `k-relevant` | **No** | 0.4769 | 0.5317 | 0.3478 | 6.85 | 50.0× |

![FLOW + FedGCC Communication vs. Accuracy Trade-Off](../assets/milano_bert_flow_fedgcc_tradeoff.png)

### Key Takeaways from Phase 4A
1. **5×–10× uplink savings with strong accuracy:** At $\gamma=0.10$ (`68.5 MB`, `MSE 0.2648`) and $\gamma=0.05$ (`34.3 MB`, `MSE 0.2977`), `FLOW + FedGCC` outperforms the published `TimeLLM` baseline (`0.300`) at a fraction of the uplink budget.
2. **Error feedback + correlation both matter under compression:** Removing error feedback at 1% sparsity degrades MSE by **+21.2%** (`0.3936 → 0.4769`), and `k-relevant` correlation improves over plain `mean` at both 10% and 1% sparsity.
3. **Why 1% is harder in 10-round FLOW than 200-round FedGCC:** Under `client_frac=0.2` over only 10 rounds, each base station participates ~2 times—not enough rounds for the error-feedback buffer to flush 99% of accumulated LoRA gradients. Extending rounds or using $\gamma \in [0.05, 0.10]$ hits the sweet spot.
