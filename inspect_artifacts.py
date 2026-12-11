import os
import numpy as np

data = np.load("data/twinsense_dataset.npz")
print("Keys:", list(data.keys()))
print("X_rays shape:", data["X_rays"].shape)
print("Split 0 count:", int(np.sum(data["Split_id"] == 0)))
print("Split 1 count:", int(np.sum(data["Split_id"] == 1)))
print("Handover positive rate:", f"{100.0 * np.mean(data['Y_handover']):.1f}%")
print("Checkpoint exists:", os.path.exists("models/pc_gat_twinsense.pt"))
print("3D plot exists:", os.path.exists("plots/twinsense_blind_corner_3d.png"))
