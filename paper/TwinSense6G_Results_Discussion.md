# TwinSense-6G: Results & Discussion

## Quantitative Summary (Unseen Intersection B / Split 1, 150 Samples)
| Configuration | Median Pos Err | Mean L2 Pos Err | Mean Vel Err | Handover Acc | Source / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Baseline MLP | 7.24 m | - | - | 90.7% | Earlier Colab benchmark |
| PC-GAT (Baseline Checkpoint) | 6.40 m | 6.37 m | 2.33 m/s | 92.0% | `models/pc_gat_twinsense.pt` (`evaluate_local.py`) |
| PC-GAT (Tuned Checkpoint) | 4.98 m (local) / 4.93 m (Colab) | 5.11 m (local) / 5.06 m (Colab) | 3.15 m/s (local) | 94.0% | `models/pc_gat_twinsense_tuned.pt` |
| Ablation: WITH Physics Bias | 4.93 m | 5.06 m | 3.23 m/s | 94.0% | Colab Cell `[22]` (`LoS = 0`, 28 GHz) |
| Ablation: WITHOUT Physics Bias | 5.80 m | 5.74 m | 2.63 m/s | 94.0% | Colab Cell `[22]` (`LoS = 0`, 28 GHz) |

## Key Findings & Trade-Offs
- **Zero-Shot Blind-Corner Localization:** On **Unseen Intersection B (`Split 1`)** under non-line-of-sight (`LoS = 0`) conditions at **28 GHz**, the tuned `PC-GAT` reduces median position error to **4.93 m** in Colab (**4.98 m** locally) and reaches **94.0%** handover accuracy.
- **Physics Coupling Impact:** Injecting explicit physics bias (`delay`, `bounces`, `doppler`) improves median position error by **0.87 m** (**4.93 m** vs. **5.80 m**) and mean L2 error by **0.68 m** (**5.06 m** vs. **5.74 m**) in Cell `[22]` while keeping handover accuracy at **94.0%**.
- **Position vs. Velocity Trade-Off:** Enabling physics bias lowers position error at the cost of higher mean velocity error (**3.23 m/s** vs. **2.63 m/s** without physics bias; **3.15 m/s** locally on the tuned checkpoint vs. **2.33 m/s** on the baseline checkpoint), making velocity loss weighting (`w_vel`) a clear target for future refinement.
