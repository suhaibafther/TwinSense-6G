# TwinSense-6G: 28 GHz Blind-Corner Sensing & Proactive Handover with PC-GAT

## Overview
Physics-coupled 6G wireless sensing and proactive beam handover prediction in a **28 GHz** non-line-of-sight (`LoS = 0`) 90-degree urban blind-corner canyon using [Sionna RT](https://colab.research.google.com/) ray tracing in [TwinSense-6G - Colab](https://colab.research.google.com/) and a **Physics-Coupled Graph Attention Network (`PC-GAT`)** (referencing 3D digital-twin concepts from [Aerial Omniverse Digital Twin](https://developer.nvidia.com/aerial-omniverse-digital-twin)).

## Zero-Shot Results (Unseen Intersection B / Split 1, 150 Samples)
| Model | Median Pos Err | Mean Pos Err (MAE) | Mean Vel Err | Handover Acc |
| :--- | :---: | :---: | :---: | :---: |
| Baseline MLP | 7.24 m | 7.01 m | 3.99 m/s | 90.7% |
| PC-GAT (Baseline) | 6.40 m | 6.37 m | 2.33 m/s | 92.0% |
| **PC-GAT (Cosine LR + Tuned Loss)** | **4.93 m** | **5.06 m** | **3.23 m/s** | **94.0%** |

## Physics-Bias Ablation (Unseen Intersection B / Split 1)
| Variant | Median Pos Err | Mean Pos Err (MAE) |
| :--- | :---: | :---: |
| **WITH Physics Bias** | **4.93 m** | **5.06 m** |
| WITHOUT Physics Bias | 5.80 m | 5.74 m |

## Local Workspace Artifacts
- `data/twinsense_dataset.npz`: Multi-bounce ray features (`X_rays`), position (`Y_pos`), velocity (`Y_vel`), handover labels (`Y_handover`), and split IDs (`Split_id`).
- `models/pc_gat_twinsense.pt` & `models/pc_gat_twinsense_tuned.pt`: Trained `PC-GAT` checkpoints.
- `plots/twinsense_blind_corner_3d.png`: Top-down 3D blind-corner ray-tracing render.
