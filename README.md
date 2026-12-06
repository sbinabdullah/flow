# Federated Wireless Traffic Prediction: FedDA → FedGCC → FLOW (+ FedGCC-LoRA)

This repository builds on the official **FedDA** (IEEE INFOCOM 2021) PyTorch codebase and extends it into a unified, reproducible benchmark suite covering three papers on privacy-preserving wireless traffic forecasting over the Telecom Italia **Milano** and **Trentino** cellular datasets, plus a principled synthesis (**FLOW + FedGCC**):

```text
  FedDA (INFOCOM 2021)           FedGCC (IEEE TCCN 2025)         FLOW (IEEE ICCT 2025)
  Dual-Stream LSTM               3-Layer MLP (p=6)               Frozen GPT-2 / BERT + LoRA (r=16)
  Geo+Traffic Clustering    ──►  Top-γ Sparsification + EF   ──► Modal Alignment + Stat Prompts
  Dual-Attention Aggregation     Pearson Gradient Correlation    96h -> 24h Few-Shot Forecasting
                                              │                                │
                                              └──────────────┬─────────────────┘
                                                             v
                                              Extension (Phase 4A): FLOW + FedGCC
                                              Top-γ Sparsification + Error Feedback +
                                              k-Relevant Correlation on LoRA Gradients
```

---

## Quickstart (`uv` + Apple MPS / CUDA / CPU)

1. **Install dependencies:**
   ```bash
   uv sync
   ```
2. **Download datasets** into `dataset/` as `milano.h5` and `trento.h5`:
   - [Milano (`milano.h5`)](https://drive.google.com/file/d/1aKh1icdmK9ho3mOZiNg593ivgIeycWKz/view?usp=sharing)
   - [Trentino (`trento.h5`)](https://drive.google.com/file/d/1R-hrUVS1TY6Eec6k6aN_ce4u56LeYNHv/view?usp=sharing)
3. **Run experiments & unit tests** (auto-selects `cuda` → Apple `mps` → `cpu`, or pass `--device cpu|mps|cuda`):
   ```bash
   uv run python -m unittest discover -s tests -v                         # 12 unit tests
   uv run python scripts/run_baselines.py --device cpu --workers 6        # Phase 1: FedAvg, FedAtt, FedDA
   uv run python scripts/run_fedgcc_suite.py --device cpu --workers 6     # Phase 2: FedGCC & Fig. 6/8 sweeps
   uv run python -m flow.train_flow --backbone bert --file milano.h5      # Phase 3: FLOW (BERT / GPT-2 + LoRA)
   uv run python scripts/run_flow_fedgcc.py --file milano.h5 --device mps # Phase 4A: FLOW + FedGCC trade-off
   ```

---

## Phase 4A Extension: `FLOW + FedGCC` (Sparse, Correlation-Driven Federated LoRA)

Even with BERT-base frozen (99.2%) and only **`897,944` trainable parameters** (`Modal Alignment + LoRA adapters + Output Head`), dense federated uploads still consume **342.5 MB** over 10 rounds (`client_frac=0.2`, or **1.71 GB** at full 50-client participation). In **Phase 4A**, we apply **FedGCC's** Top-$\gamma$ magnitude sparsification, error feedback ($e_t^k$), and `k-relevant` Pearson correlation aggregation directly to FLOW's trainable LoRA/alignment gradients.

### Results (`milano.h5` `net`, `FLOW(BERT)`, 10 rounds × 5 batches, `client_frac=0.2`)

| Experiment | $\gamma$ | Agg | Error Feedback | MSE | MAE | R² | Uplink (MB) | Savings |
| :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| FLOW (Dense baseline) | 1.00 | `mean` | N/A | 0.2358 | 0.3425 | 0.6776 | 342.54 | 1.0× |
| **FLOW + FedGCC (10%)** | **0.10** | **`k-relevant`** | **Yes** | **0.2648** | **0.3674** | **0.6379** | **68.51** | **5.0×** |
| **FLOW + FedGCC (5%)** | **0.05** | **`k-relevant`** | **Yes** | **0.2977** | **0.3978** | **0.5929** | **34.25** | **10.0×** |
| FLOW + FedGCC (1%) | 0.01 | `k-relevant` | Yes | 0.3936 | 0.4809 | 0.4618 | 6.85 | 50.0× |
| FLOW + Top-k (10%, no corr) | 0.10 | `mean` | Yes | 0.2718 | 0.3738 | 0.6283 | 68.51 | 5.0× |
| FLOW + FedGCC (1%, **no EF**) | 0.01 | `k-relevant` | **No** | 0.4769 | 0.5317 | 0.3478 | 6.85 | 50.0× |

![FLOW + FedGCC Communication vs. Accuracy Trade-Off](./assets/milano_bert_flow_fedgcc_tradeoff.png)

### Key Takeaways
- **5×–10× uplink savings with strong accuracy:** `FLOW + FedGCC` at $\gamma=0.10$ (`68.5 MB`, `MSE 0.2648`) and $\gamma=0.05$ (`34.3 MB`, `MSE 0.2977`) both remain stronger than the published `TimeLLM` baseline (`0.300`) while cutting uplink volume by **5×–10×**.
- **Error feedback and correlation both protect sparse LoRA updates:** Removing error feedback at 1% sparsity degrades MSE by **+21.2%** (`0.3936 → 0.4769`), and `k-relevant` correlation outperforms plain `mean` aggregation at both 10% and 1% sparsity.
- **Short-horizon vs. long-horizon compression dynamics:** Unlike FedGCC's 200-round MLP regime (where 1% sparsity matched dense FedAvg at 50× lower uplink), FLOW's 10-round regime gives each client only ~2 participations under `client_frac=0.2`—too few rounds for error feedback to flush a 99%-sparsified residual, making $\gamma \in [0.05, 0.10]$ the practical sweet spot for short-round federated LoRA.

---

## Reproduced Paper Benchmarks (Phases 1–3)

Full tables, ablations, CSVs, and convergence/sensitivity plots are collated in [**`benchmarks/RESULTS.md`**](./benchmarks/RESULTS.md).

| Phase / Method | Dataset (`net`) | Key Reproduced Result | Published Reference |
| :--- | :--- | :--- | :--- |
| **Phase 1: FedDA** (`fed_dual_att.py`) | Milano / Trentino | `-6.1%` to `-8.6%` MSE on Milano; `-12.7%` to **`-30.0%`** MSE on Trentino vs. `FedAvg` | Up to 10% (Milano) / 30% (Trentino) |
| **Phase 2: FedGCC** (`fed_gcc_algo.py`) | Milano / Trentino | **50×** uplink cut (`133.8 → 2.67 MB`) at $\gamma=0.01$ matching `FedAvg`; **-10.5% MSE** on Trentino at $\gamma=0.10$ (`5×` less uplink) | Up to 1–2 orders of magnitude uplink savings |
| **Phase 3: FLOW** (`flow/train_flow.py`) | Milano (50 BS, 96h→24h) | `FLOW(BERT)` **MSE `0.2320`** (`MAE 0.3375`); `FLOW(GPT-2)` **MSE `0.2405`** (`MAE 0.3460`); removing LoRA/prompt hurts MSE by `+15.7%`/`+17.4%` | Table I: BERT `0.238` (`0.343`), GPT-2 `0.254` (`0.355`) |

![FLOW Reproduction and Ablation](./assets/flow_benchmarks_ablation.png)

---

## Reproducibility Notes & Documented Defaults

- **FLOW paper-omitted hyperparameters:** The ICCT 2025 paper omits exact values for patch length $L_{\text{patch}}$, stride $s$, convolutional width $d_{\text{model}}$, local learning rate, and the verbatim prompt string. We adopt `patch_len=16`, `stride=8`, `d_model=128`, `lr=1e-3`, `eta_global=1.0`, and a compact `[DATA]/[TASK]/[STATS]` prompt template (~50 tokens)—validated as the best configuration in our 6-run ablation above.
- **FedGCC dataset granularity alignment:** The TCCN 2025 paper aggregated 10-minute CDRs into SCUs (88 Milan / 223 Trentino). For continuity across all four phases, our FedGCC suite evaluates on the exact same hourly cell-level `milano.h5` / `trento.h5` 7-week/1-week splits using the paper's 3-layer MLP (`p=6 → 128 → 128 → 1`) and Algorithm 1 updates.
- **FedGCC stability notes:** Local updates accumulate unscaled pseudo-gradients $g_t^m = (w_t - w_{t,\tau}^m)/\epsilon$ so error feedback ($e_t^m$) and gradient tracking ($h_t^m$) stay invariant across LR decay milestones `[100, 150]`, and `k-relevant` / `delta-threshold` neighbor weights are normalized so all three aggregation rules share the same effective server step size $\eta = 1.0$.

---

## Repository Layout

```text
├── fed_avg_algo.py             # FedAvg baseline (LSTM)
├── fed_att_algo.py             # FedAtt baseline (LSTM)
├── fed_dual_att.py             # FedDA (INFOCOM 2021)
├── fed_prox_algo.py            # FedAvg / FedProx / FedAtt baselines on shared TrafficMLP
├── fed_gcc_algo.py             # FedGCC (IEEE TCCN 2025): Top-γ + EF + GT + Pearson correlation
├── flow/                       # FLOW (IEEE ICCT 2025): ModalAlignment, Prompts, LoRA, DLinear
├── utils/                      # misc.py, models.py, fed_update.py, metrics.py, compression.py
├── scripts/                    # Local runners & figure generators (baselines, FedGCC, FLOW, 4A)
├── tests/                      # 12 unit tests covering FedGCC math & FLOW/LoRA pipelines
├── benchmarks/                 # Collated CSV tables and RESULTS.md
└── assets/                     # Generated trade-off, convergence, and ablation figures
```

---

## Original FedDA System Model & Update Rules

You can also inspect the original runnable capsule at [CodeOcean](https://codeocean.com/capsule/4767521/tree).

![FedDA system model](./system_diagram.png)

![Federated Optimization](./update_rules.png)

---

## References

1. **FedDA:** C. Zhang, S. Dang, B. Shihada, and M.-S. Alouini, *"Dual Attention-Based Federated Learning for Wireless Traffic Prediction,"* IEEE INFOCOM 2021, pp. 1–10.
2. **FedGCC:** C. Zhang, H. Zhang, S. Dang, B. Shihada, and M.-S. Alouini, *"Gradient Compression and Correlation Driven Federated Learning for Wireless Traffic Prediction,"* IEEE Trans. Cogn. Commun. Netw. (TCCN), vol. 11, no. 4, pp. 2246–2258, Aug. 2025.
3. **FLOW:** R. Wang, C. Zhang, H. Zhang, L. Zhang, B. Shihada, and J. Qiao, *"FLOW: Federated Large Model for Wireless Traffic Prediction,"* IEEE ICCT 2025, pp. 276–280.
