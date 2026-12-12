# TwinSense-6G: 28 GHz Blind-Corner Sensing & Proactive Handover with PC-GAT

![TwinSense-6G architecture and benchmark overview](assets/twinsense-6g-architecture-banner.png)

## Overview
TwinSense-6G is a **simulation-trained prototype** for 6G wireless sensing and proactive beam handover prediction in a **28 GHz** non-line-of-sight (`LoS = 0`) 90-degree urban blind-corner canyon. It combines [NVIDIA Sionna RT](https://nvlabs.github.io/sionna/) ray-tracing data with a **Physics-Coupled Graph Attention Network (`PC-GAT`)**.

[NVIDIA Aerial Omniverse Digital Twin (AODT)](https://developer.nvidia.com/aerial-omniverse-digital-twin) is referenced as broader 3D digital-twin architectural inspiration. This project is not a live AODT deployment.

**[▶ Live Interactive 3D Demo](https://suhaibafther.github.io/TwinSense-6G/)** (single-file `index.html` served via GitHub Pages, no build step)

## Quickstart
```bash
pip install -r requirements.txt
pytest
python evaluate_local.py
```
`evaluate_local.py` uses `data/twinsense_dataset.npz` if present, otherwise the bundled 30-sample slice `data/sample_split1_30.npz`. The slice is only a smoke check, so its numbers will differ from the 150-sample tables below.

## Visuals
![28 GHz blind-corner multipath ray propagation scene](assets/twinsense-6g-blind-corner-rays.png)
*Conceptual illustration of the 28 GHz blind-corner scenario, the multipath rays and the proactive handover trigger (not a simulation output).*

![Top-down 3D blind-corner ray-tracing render](assets/twinsense-6g-ray-tracing-render.jpg)
*Top-down 3D blind-corner ray-tracing render (`LoS = 0`) from the simulation.*

## Zero-Shot Results (Unseen Intersection B / Split 1, 150 Samples)
Mean L2 Pos Err is the mean Euclidean (L2) distance between predicted and true position.

| Model | Median L2 Pos Err (m) | Mean L2 Pos Err (m) | Mean Vel Err (m/s) | Handover Acc |
| :--- | :---: | :---: | :---: | :---: |
| Baseline MLP | 7.24 m | 7.01 m | 3.99 m/s | 90.7% |
| PC-GAT (Baseline) | 6.40 m | 6.37 m | 2.33 m/s | 92.0% |
| **PC-GAT (Cosine LR + Tuned Loss, Colab)** | **4.93 m** | **5.06 m** | **3.23 m/s** | **94.0%** |
| **PC-GAT (`pc_gat_twinsense_tuned.pt`, Local CPU)** | **4.98 m** | **5.11 m** | **3.15 m/s** | **94.0%** |

All rows above are verified single runs on one split.

### Multi-seed and classical baseline (to be filled in after running the scripts)
Run `python -m src.train --seeds 0 1 2 3 4` (writes `results/multiseed.json`) and `python -m src.classical_baseline` (writes `results/classical_baseline.json`), then copy the printed values here.

| Model | Median L2 Pos Err (m) | Mean L2 Pos Err (m) | Mean Vel Err (m/s) | Handover Acc (%) |
| :--- | :---: | :---: | :---: | :---: |
| PC-GAT retrained, 5 seeds (mean ± std) | TBD ± TBD | TBD ± TBD | TBD ± TBD | TBD ± TBD |
| Ridge regression on ray features (classical baseline) | TBD | TBD | TBD | TBD |

### Confidence intervals
`python -m src.stats_eval` computes 10,000-resample 95% percentile bootstrap CIs for median L2 position error, mean L2 position error and handover accuracy over the 150 test samples. With `--baseline-preds` (an `.npz` exported from the MLP baseline, same sample order) it also reports a paired bootstrap difference and an exact two-sided McNemar test for handover accuracy. Results go to `results/stats.json`. These quantify sampling uncertainty on this one test set; they do not show generalisation to other intersections.

## Physics-Bias Ablation (Unseen Intersection B / Split 1)
| Variant | Median Pos Err | Mean L2 Pos Err |
| :--- | :---: | :---: |
| **WITH Physics Bias** | **4.93 m** | **5.06 m** |
| WITHOUT Physics Bias | 5.80 m | 5.74 m |

## Model
`src/model.py` holds the PC-GAT architecture. Each multipath ray is a node with 7 features. A learned projection of three of them (propagation delay, bounce count, Doppler) is scaled by 0.1 and added to each ray's hidden state in both attention blocks: `h <- LayerNorm(h + MHA(h) + 0.1 * proj(delay, bounces, Doppler))`. It is a per-ray bias on the residual stream. It is not a pairwise term and it is not added to the attention logits. Mean-pooled ray features feed three heads: position, velocity and a handover logit. `use_phys=False` disables the prior for the ablation.

## Training and Multi-Seed Evaluation
```bash
python -m src.train --data data/twinsense_dataset.npz --seeds 0 1 2 3 4
```
Trains on Split 0 (10% held out for checkpoint selection), reports on Split 1, and prints mean ± std over seeds. Loss weights are set with `--lambda-vel` and `--lambda-ho`. Existing checkpoints are never overwritten. `src/train.py` is a reference implementation and is not guaranteed to reproduce the reported Colab numbers.

To rebuild the small verification slice from the full dataset:
```bash
python scripts/make_sample_slice.py --data data/twinsense_dataset.npz --out data/sample_split1_30.npz
```

## Limitations & Scope
- Simulation only: all data comes from Sionna RT ray tracing of one synthetic blind-corner scenario. There are no real-world measurements.
- Small evaluation: 150 test samples from a single unseen intersection and a single split. A 3-point handover accuracy gap (90.7% vs 94.0%) is only a few samples and is not statistically established yet.
- Single-run numbers: the table reports individual runs, not mean ± std over seeds.
- A median error of about 4.9 m is a research-prototype result, not suitable for safety-critical positioning.
- The physics prior is a learned bias on ray features, not an explicit wave-propagation constraint.
- AODT is architectural inspiration only. This project does not use or deploy AODT.
- The training script is a reference implementation, and the original Colab training recipe is not included.
- The classical baseline is a ridge regression on ray features, not a geometric range/bearing solver (that needs scene geometry that is not part of this repo).

## Workspace Structure
- `src/model.py`: PC-GAT architecture. `src/train.py`: multi-seed training. `src/common.py`: data loading, metrics and feature-column constants.
- `src/stats_eval.py`: bootstrap CIs, paired bootstrap and McNemar test. `src/classical_baseline.py`: ridge-regression baseline.
- `evaluate_local.py`: Evaluation on unseen Split 1 (full dataset or the bundled sample slice).
- `inspect_artifacts.py`: Dataset and artifact integrity check.
- `scripts/make_sample_slice.py`: Exports the 30-sample verification slice.
- `tests/`: Forward-pass, physics-bias masking and training smoke tests.
- `data/twinsense_dataset.npz` (generated): Ray features (`X_rays`), position (`Y_pos`), velocity (`Y_vel`), handover labels (`Y_handover`) and split IDs (`Split_id`).
- `models/pc_gat_twinsense.pt` and `models/pc_gat_twinsense_tuned.pt`: Trained PC-GAT checkpoints.
- `plots/twinsense_blind_corner_3d.png` (generated): Top-down 3D blind-corner ray-tracing render.
- `paper/`: Abstract/Methods and Results/Discussion write-ups.
- `index.html`: Interactive 3D digital-twin simulation (served via GitHub Pages).
- `assets/`: Images used in this README.

## License
MIT. See `LICENSE`.
