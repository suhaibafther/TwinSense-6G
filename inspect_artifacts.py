import os

import numpy as np

DATA_PATH = "data/twinsense_dataset.npz"
SAMPLE_PATH = "data/sample_split1_30.npz"
CHECKPOINTS = [
    "models/pc_gat_twinsense.pt",
    "models/pc_gat_twinsense_tuned.pt",
]
PLOT_PATH = "plots/twinsense_blind_corner_3d.png"


def main():
    if not os.path.exists(DATA_PATH):
        print(f"Dataset missing: {DATA_PATH} (generate it in Colab or copy it here)")
    else:
        data = np.load(DATA_PATH)
        print("Keys:", list(data.keys()))
        print("X_rays shape:", data["X_rays"].shape)
        print("Split 0 count:", int(np.sum(data["Split_id"] == 0)))
        print("Split 1 count:", int(np.sum(data["Split_id"] == 1)))
        print("Handover positive rate:", f"{100.0 * np.mean(data['Y_handover']):.1f}%")

    print(f"Sample slice exists ({SAMPLE_PATH}):", os.path.exists(SAMPLE_PATH))
    for ckpt in CHECKPOINTS:
        print(f"Checkpoint exists ({ckpt}):", os.path.exists(ckpt))
    print(f"3D plot exists ({PLOT_PATH}):", os.path.exists(PLOT_PATH))


if __name__ == "__main__":
    main()
