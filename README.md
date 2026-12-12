# TwinSense-6G: 28 GHz Blind-Corner Sensing & Proactive Handover with PC-GAT

![TwinSense-6G architecture and benchmark overview](assets/twinsense-6g-architecture-banner.png)

## Overview
TwinSense-6G is a **simulation-trained prototype** for 6G wireless sensing and proactive beam handover prediction in a **28 GHz** non-line-of-sight (`LoS = 0`) 90-degree urban blind-corner canyon. It combines [NVIDIA Sionna RT](https://nvlabs.github.io/sionna/) ray-tracing data with a **Physics-Coupled Graph Attention Network (`PC-GAT`)**.

[NVIDIA Aerial Omniverse Digital Twin (AODT)](https://developer.nvidia.com/aerial-omniverse-digital-twin) is referenced as broader 3D digital-twin architectural inspiration. This project is not a live AODT deployment.

**[▶ Live Interactive 3D Demo](https://suhaibafther.github.io/TwinSense-6G/)** (single-file `index.html` served via GitHub Pages, no build step)

## Visuals
![28 GHz blind-corner multipath ray propagation scene](assets/twinsense-6g-blind-corner-rays.png)
*Conceptual illustration of the 28 GHz blind-corner scenario, the multipath rays and the proactive handover trigger.*

![Top-down 3D blind-corner ray-tracing render](assets/twinsense-6g-ray-tracing-render.jpg)
*Top-down 3D blind-corner ray-tracing render (`LoS = 0`) from the simulation.*

## Zero-Shot Results (Unseen Intersection B / Split 1, 150 Samples)
| Model | Median Pos Err | Mean Pos Err (MAE) | Mean Vel Err | Handover Acc |
| :--- | :---: | :---: | :---: | :---: |
| Baseline MLP | 7.24 m | 7.01 m | 3.99 m/s | 90.7% |
| PC-GAT (Baseline) | 6.40 m | 6.37 m | 2.33 m/s | 92.0% |
| **PC-GAT (Cosine LR + Tuned Loss, Colab)** | **4.93 m** | **5.06 m** | **3.23 m/s** | **94.0%** |
| **PC-GAT (`pc_gat_twinsense_tuned.pt`, Local CPU)** | **4.98 m** | **5.11 m** | **3.15 m/s** | **94.0%** |

## Physics-Bias Ablation (Unseen Intersection B / Split 1)
| Variant | Median Pos Err | Mean Pos Err (MAE) |
| :--- | :---: | :---: |
| **WITH Physics Bias** | **4.93 m** | **5.06 m** |
| WITHOUT Physics Bias | 5.80 m | 5.74 m |

## How to Run Locally
```bash
pip install torch numpy
python inspect_artifacts.py
python evaluate_local.py --checkpoint models/pc_gat_twinsense_tuned.pt --data data/twinsense_dataset.npz
```
Run both scripts from the repository root.

> **Note:** `data/`, `models/` and `plots/` are generated locally or in Colab and are excluded from Git via `.gitignore`. Place the generated files at the paths below before running the scripts.

## Workspace Structure
- `evaluate_local.py`: Standalone PyTorch PC-GAT evaluation script for unseen Split 1.
- `inspect_artifacts.py`: Dataset and artifact integrity check (dataset, both checkpoints, 3D plot).
- `data/twinsense_dataset.npz` (generated): Multi-bounce ray features (`X_rays`), position (`Y_pos`), velocity (`Y_vel`), handover labels (`Y_handover`) and split IDs (`Split_id`).
- `models/pc_gat_twinsense.pt` and `models/pc_gat_twinsense_tuned.pt` (generated): Trained PC-GAT checkpoints.
- `plots/twinsense_blind_corner_3d.png` (generated): Top-down 3D blind-corner ray-tracing render.
- `paper/`: Abstract/Methods and Results/Discussion write-ups.
- `index.html`: Interactive 3D digital-twin simulation (served via GitHub Pages).
- `assets/`: Images used in this README.
