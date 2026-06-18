"""
Training script for the Brainwave ML model.
Loads historical EEG data, trains a Random Forest model, and saves it.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from backend.ml.brainwave_ml_model import brainwave_ml

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "brainwave_data.json"
)
MODEL_SAVE_PATH = os.path.join(
    os.path.dirname(__file__), "models", "brainwave_model.pkl"
)


def main():
    if not os.path.exists(DATA_PATH):
        print(f"[Train] Data file not found: {DATA_PATH}")
        print("[Train] Run the brainwave sensor first to collect data.")
        sys.exit(1)

    print(f"[Train] Loading data from {DATA_PATH}")
    print("[Train] Training ML model on historical EEG data...")
    brainwave_ml.train(data_filepath=DATA_PATH)

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    brainwave_ml.save(MODEL_SAVE_PATH)

    print("[Train] Training complete. Model ready for inference.")
    print("[Train] You can now run 'enhanced_ws_server.py' to use the ML model.")


if __name__ == "__main__":
    main()
