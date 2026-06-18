"""
Real Machine Learning Model for Brainwave-based Emotion Analysis.
Uses Random Forest trained on historical EEG data from BrainLink headset.
"""
import json
import pickle
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, mean_absolute_error

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "brainwave_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "brainwave_scaler.pkl")
FEATURE_NAMES = ["delta", "theta", "lowAlpha", "highAlpha",
                 "lowBeta", "highBeta", "lowGamma", "highGamma",
                 "attention", "meditation"]

BAND_NAMES = ["delta", "theta", "lowAlpha", "highAlpha",
              "lowBeta", "highBeta", "lowGamma", "highGamma"]

STATE_LABELS = {
    0: "neutral",
    1: "focused",
    2: "relaxed",
    3: "stressed",
    4: "drowsy",
    5: "alert"
}
STATE_TO_ID = {v: k for k, v in STATE_LABELS.items()}


class BrainwaveMLModel:
    def __init__(self):
        self.clf = None
        self.stress_reg = None
        self.engagement_reg = None
        self.relaxation_reg = None
        self.scaler = None
        self.is_trained = False

    def _compute_band_ratios(self, features):
        ratios = []
        total_power = sum(features[b] for b in BAND_NAMES) + 1e-10
        ratios.append(features["delta"] / total_power)
        ratios.append(features["theta"] / total_power)
        ratios.append((features["lowAlpha"] + features["highAlpha"]) / total_power)
        ratios.append((features["lowBeta"] + features["highBeta"]) / total_power)
        ratios.append((features["lowGamma"] + features["highGamma"]) / total_power)
        alpha = features["lowAlpha"] + features["highAlpha"] + 1e-10
        beta = features["lowBeta"] + features["highBeta"] + 1e-10
        ratios.append(beta / alpha if alpha > 0 else 0.5)
        ratios.append(features["theta"] / alpha if alpha > 0 else 0.5)
        ratios.append(features["highGamma"] / total_power if total_power > 0 else 0)
        return np.array(ratios)

    def extract_features(self, data_point):
        base = np.array([data_point.get(f, 0) for f in FEATURE_NAMES], dtype=np.float64)
        band_ratios = self._compute_band_ratios(data_point)
        rolling_mean = np.full(8, np.mean(base[:8]) if np.any(base[:8]) else 0)
        return np.concatenate([base, band_ratios, rolling_mean])

    def _generate_pseudo_labels(self, data):
        features = []
        states = []
        stress_targets = []
        engagement_targets = []
        relaxation_targets = []

        for dp in data:
            attn = dp.get("attention", 50)
            med = dp.get("meditation", 50)
            delta = dp.get("delta", 0)
            theta = dp.get("theta", 0)
            low_alpha = dp.get("lowAlpha", 0)
            high_alpha = dp.get("highAlpha", 0)
            low_beta = dp.get("lowBeta", 0)
            high_beta = dp.get("highBeta", 0)
            low_gamma = dp.get("lowGamma", 0)
            high_gamma = dp.get("highGamma", 0)

            total = delta + theta + low_alpha + high_alpha + low_beta + high_beta + low_gamma + high_gamma
            if total < 100:
                continue

            alpha_power = low_alpha + high_alpha
            beta_power = low_beta + high_beta
            gamma_power = low_gamma + high_gamma
            alpha_beta_ratio = beta_power / max(alpha_power, 1)

            stress = min(98, max(5, int(alpha_beta_ratio * 25) + (100 - med) // 2))
            engagement = min(98, max(5, int(attn * 0.5 + (gamma_power / max(total, 1)) * 100 * 0.3)))
            relaxation = min(98, max(5, int(med * 0.5 + (alpha_power / max(total, 1)) * 100 * 0.3)))

            delta_ratio = delta / max(total, 1)
            theta_ratio = theta / max(total, 1)

            if stress > 65 and attn > 55:
                state = "stressed"
            elif relaxation > 65 and stress < 40:
                state = "relaxed"
            elif attn > 65 and stress < 50:
                state = "focused"
            elif theta_ratio > 0.3 and delta_ratio > 0.3 and med < 45:
                state = "drowsy"
            elif attn > 50 and stress < 55:
                state = "alert"
            else:
                state = "neutral"

            feats = self.extract_features(dp)
            features.append(feats)
            states.append(STATE_TO_ID[state])
            stress_targets.append(stress)
            engagement_targets.append(engagement)
            relaxation_targets.append(relaxation)

        return np.array(features), np.array(states), np.array(stress_targets), np.array(engagement_targets), np.array(relaxation_targets)

    def train(self, data_filepath=None, data_list=None):
        raw_data = []
        if data_filepath:
            with open(data_filepath) as f:
                db = json.load(f)
            for session in db.get("sessions", []):
                raw_data.extend(session.get("data", []))
        elif data_list:
            raw_data = data_list
        else:
            raise ValueError("Provide data_filepath or data_list")

        X, y_state, y_stress, y_eng, y_rel = self._generate_pseudo_labels(raw_data)
        if len(X) < 10:
            raise ValueError(f"Not enough valid training samples ({len(X)}). Need ≥10.")

        self.scaler = RobustScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.clf = RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_split=4,
            min_samples_leaf=2, class_weight="balanced", random_state=42,
            n_jobs=-1
        )
        self.clf.fit(X_scaled, y_state)

        self.stress_reg = RandomForestRegressor(
            n_estimators=150, max_depth=10, random_state=42, n_jobs=-1
        )
        self.stress_reg.fit(X_scaled, y_stress)

        self.engagement_reg = RandomForestRegressor(
            n_estimators=150, max_depth=10, random_state=42, n_jobs=-1
        )
        self.engagement_reg.fit(X_scaled, y_eng)

        self.relaxation_reg = RandomForestRegressor(
            n_estimators=150, max_depth=10, random_state=42, n_jobs=-1
        )
        self.relaxation_reg.fit(X_scaled, y_rel)

        self.is_trained = True

        preds = self.clf.predict(X_scaled)
        print(f"[BrainwaveML] Trained on {len(X)} samples. "
              f"States: {dict(zip(*np.unique(y_state, return_counts=True)))}")
        print(f"[BrainwaveML] Classification accuracy: {np.mean(preds == y_state):.3f}")
        print(f"[BrainwaveML] Stress MAE: {mean_absolute_error(y_stress, self.stress_reg.predict(X_scaled)):.2f}")
        print(f"[BrainwaveML] Engagement MAE: {mean_absolute_error(y_eng, self.engagement_reg.predict(X_scaled)):.2f}")
        print(f"[BrainwaveML] Relaxation MAE: {mean_absolute_error(y_rel, self.relaxation_reg.predict(X_scaled)):.2f}")

    def predict(self, data_point):
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        feats = self.extract_features(data_point).reshape(1, -1)
        X_scaled = self.scaler.transform(feats)

        state_id = self.clf.predict(X_scaled)[0]
        state = STATE_LABELS.get(state_id, "neutral")
        state_proba = self.clf.predict_proba(X_scaled)[0]
        confidence = float(np.max(state_proba))

        stress = float(np.clip(self.stress_reg.predict(X_scaled)[0], 0, 100))
        engagement = float(np.clip(self.engagement_reg.predict(X_scaled)[0], 0, 100))
        relaxation = float(np.clip(self.relaxation_reg.predict(X_scaled)[0], 0, 100))
        arousal = float(np.clip((engagement + (100 - relaxation)) / 2, 0, 100))

        valence_score = (data_point.get("lowAlpha", 0) + data_point.get("highAlpha", 0) +
                         data_point.get("lowBeta", 0)) - \
                        (data_point.get("highBeta", 0) + data_point.get("theta", 0))
        if valence_score > 2000:
            valence = "positive"
        elif valence_score < -2000:
            valence = "negative"
        else:
            valence = "neutral"

        return {
            "dominant_state": state,
            "emotional_valence": valence,
            "stress_level": int(round(stress)),
            "engagement": int(round(engagement)),
            "relaxation": int(round(relaxation)),
            "arousal": int(round(arousal)),
            "confidence": round(confidence, 3)
        }

    def save(self, path=None):
        if not self.is_trained:
            raise RuntimeError("No trained model to save.")
        path = path or MODEL_PATH
        scaler_path = os.path.join(os.path.dirname(path), "brainwave_scaler.pkl")
        with open(path, "wb") as f:
            pickle.dump({
                "clf": self.clf,
                "stress_reg": self.stress_reg,
                "engagement_reg": self.engagement_reg,
                "relaxation_reg": self.relaxation_reg
            }, f)
        with open(scaler_path, "wb") as f:
            pickle.dump(self.scaler, f)
        print(f"[BrainwaveML] Model saved to {path}")

    def load(self, path=None):
        path = path or MODEL_PATH
        scaler_path = os.path.join(os.path.dirname(path), "brainwave_scaler.pkl")
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.clf = data["clf"]
        self.stress_reg = data["stress_reg"]
        self.engagement_reg = data["engagement_reg"]
        self.relaxation_reg = data["relaxation_reg"]
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)
        self.is_trained = True
        print(f"[BrainwaveML] Model loaded from {path}")


brainwave_ml = BrainwaveMLModel()
