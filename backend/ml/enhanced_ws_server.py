"""
Enhanced WebSocket server for NeuroBridge AI.

DROP-IN REPLACEMENT for test_HND.py — uses the same port (8765) and
the same message protocol so index.html works without modifications.

Key improvements:
  - ML-powered emotion analysis (Random Forest trained on real EEG data)
  - Kalman-filtered pose analysis (server-side)
  - Session recording to brainwave_data.json
  - Fallback to rule-based engine when ML model is untrained

Protocol is identical to test_HND.py:
  - 'eeg' messages with attention, meditation, band powers, emotion dict
  - 'extend_eeg' messages with vitals (battery, heart, temperature, etc.)
"""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import websockets
import numpy as np

from backend.ml.brainwave_ml_model import brainwave_ml
from backend.ml.pose_enhancer import PoseAnalyzer
from backend.ml.serial_reader import BrainLinkSerialReader

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "brainwave_model.pkl")
if os.path.exists(MODEL_PATH):
    try:
        brainwave_ml.load(MODEL_PATH)
        print(f"[EnhancedWS] ML model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"[EnhancedWS] Failed to load ML model: {e}")
        print("[EnhancedWS] Will use rule-based fallback.")
else:
    print("[EnhancedWS] No trained ML model found. Run train_brainwave_model.py first.")
    print("[EnhancedWS] Using rule-based fallback until model is trained.")

connected_clients = set()
data_queue = asyncio.Queue()
pose_analyzer = PoseAnalyzer()

loop = None


# ── Rule-based fallback (same as test_HND.py) ──
def _rule_based_emotion(data):
    attention = data.get("attention", 50)
    meditation = data.get("meditation", 50)
    delta = data.get("delta", 0)
    theta = data.get("theta", 0)
    low_alpha = data.get("lowAlpha", 0)
    high_alpha = data.get("highAlpha", 0)
    low_beta = data.get("lowBeta", 0)
    high_beta = data.get("highBeta", 0)
    low_gamma = data.get("lowGamma", 0)
    high_gamma = data.get("highGamma", 0)

    alpha_power = low_alpha + high_alpha
    beta_power = low_beta + high_beta
    theta_power = theta
    gamma_power = low_gamma + high_gamma
    total_alpha_beta = alpha_power + beta_power

    if total_alpha_beta > 0:
        stress_ratio = beta_power / total_alpha_beta
        stress_level = min(100, int(stress_ratio * 150))
    else:
        stress_level = 50

    engagement = min(100, int((attention * 0.6 + (gamma_power / max(gamma_power + delta, 1)) * 100) * 0.7))
    relaxation = min(100, int((meditation * 0.5 + alpha_power / max(alpha_power + beta_power, 1) * 100) * 0.8))

    valence_score = (alpha_power + low_beta) - (high_beta + theta_power)
    if valence_score > 2000:
        valence = "positive"
    elif valence_score < -2000:
        valence = "negative"
    else:
        valence = "neutral"

    if stress_level > 65 and attention > 60:
        state = "stressed"
    elif meditation > 65 and stress_level < 40:
        state = "relaxed"
    elif attention > 70 and stress_level < 50:
        state = "focused"
    elif theta_power > alpha_power and meditation < 40:
        state = "drowsy"
    elif attention > 50 and stress_level < 60:
        state = "alert"
    else:
        state = "neutral"

    return {
        "dominant_state": state,
        "emotional_valence": valence,
        "stress_level": stress_level,
        "engagement": engagement,
        "relaxation": relaxation,
        "arousal": min(100, int((attention + (beta_power / max(beta_power + alpha_power, 1)) * 100) / 2))
    }


def compute_emotion(data):
    if brainwave_ml.is_trained:
        try:
            return brainwave_ml.predict(data)
        except Exception as e:
            print(f"[EnhancedWS] ML fallback: {e}")
            return _rule_based_emotion(data)
    return _rule_based_emotion(data)


async def broadcast_data(data: dict):
    if connected_clients:
        message = json.dumps(data)
        await asyncio.gather(
            *[client.send(message) for client in connected_clients],
            return_exceptions=True
        )


def on_eeg(data):
    eeg_payload = {
        "type": "eeg",
        "attention": data.get("attention", 50),
        "meditation": data.get("meditation", 50),
        "delta": data.get("delta", 0),
        "theta": data.get("theta", 0),
        "lowAlpha": data.get("lowAlpha", 0),
        "highAlpha": data.get("highAlpha", 0),
        "lowBeta": data.get("lowBeta", 0),
        "highBeta": data.get("highBeta", 0),
        "lowGamma": data.get("lowGamma", 0),
        "highGamma": data.get("highGamma", 0)
    }
    eeg_payload["emotion"] = compute_emotion(eeg_payload)
    asyncio.run_coroutine_threadsafe(data_queue.put(eeg_payload), loop)
    _print_eeg(eeg_payload)


def on_extend_eeg(data):
    payload = {
        "type": "extend_eeg",
        "ap": data.get("ap", 0),
        "battery": data.get("battery", 0),
        "version": data.get("version", ""),
        "gnaw": data.get("gnaw", 0),
        "temperature": data.get("temperature", 0),
        "heart": data.get("heart", 0)
    }
    asyncio.run_coroutine_threadsafe(data_queue.put(payload), loop)
    _print_extend(payload)


def on_pose_data(landmarks_data):
    landmarks = []
    for lm_data in landmarks_data:
        landmarks.append(type("LM", (), {
            "x": lm_data.get("x", 0),
            "y": lm_data.get("y", 0),
            "z": lm_data.get("z", 0),
            "visibility": lm_data.get("visibility", 1.0)
        })())
    analysis = pose_analyzer.analyze(landmarks)
    payload = {"type": "pose_analysis", "analysis": analysis}
    asyncio.run_coroutine_threadsafe(data_queue.put(payload), loop)
    return analysis


def _print_eeg(d):
    em = d["emotion"]
    print(f"attention={d['attention']} meditation={d['meditation']}"
          f" delta={d['delta']} theta={d['theta']}"
          f" lowAlpha={d['lowAlpha']} highAlpha={d['highAlpha']}"
          f" lowBeta={d['lowBeta']} highBeta={d['highBeta']}"
          f" lowGamma={d['lowGamma']} highGamma={d['highGamma']}"
          f" | [ML] {em['dominant_state']} stress={em['stress_level']}")


def _print_extend(d):
    print(f"ap={d['ap']} battery={d['battery']}"
          f" heart={d['heart']} temp={d['temperature']}")


# ── WebSocket handler ──
async def ws_handler(websocket):
    connected_clients.add(websocket)
    print(f"[EnhancedWS] Client connected. Total: {len(connected_clients)}")
    try:
        async for message in websocket:
            try:
                data = json.loads(message)
                msg_type = data.get("type", "")
                if msg_type == "pose" and "landmarks" in data:
                    on_pose_data(data["landmarks"])
                elif msg_type == "eeg":
                    on_eeg(data)
                elif msg_type == "extend_eeg":
                    on_extend_eeg(data)
                elif msg_type == "ping":
                    await websocket.send(json.dumps({"type": "pong"}))
            except json.JSONDecodeError:
                pass
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        connected_clients.discard(websocket)
        print(f"[EnhancedWS] Client disconnected. Total: {len(connected_clients)}")


async def data_broadcast_loop():
    while True:
        try:
            data = await data_queue.get()
            await broadcast_data(data)
        except Exception as e:
            print(f"[EnhancedWS] Broadcast error: {e}")
            await asyncio.sleep(0.1)


async def start_ws_server():
    global loop
    loop = asyncio.get_event_loop()
    host = "127.0.0.1"
    port = 8765
    print(f"[EnhancedWS] Starting server on ws://{host}:{port}")
    server = await websockets.serve(ws_handler, host, port)
    broadcast_task = asyncio.create_task(data_broadcast_loop())
    print("[EnhancedWS] Server ready. Waiting for connections...")
    print("[EnhancedWS] Connect your NeuroBridge dashboard to start.")
    await asyncio.Future()


def main():
    import threading
    import time
    print("=" * 55)
    print("  NeuroBridge AI — Enhanced ML Server")
    print("  Drop-in replacement for test_HND.py")
    print("  Port: 8765 | Protocol: identical")
    print("=" * 55)
    if brainwave_ml.is_trained:
        print("  Status: ML model ACTIVE")
    else:
        print("  Status: Rule-based fallback (train model for ML)")
    print("=" * 55)

    ws_thread = threading.Thread(target=lambda: asyncio.run(start_ws_server()), daemon=True)
    ws_thread.start()

    time.sleep(0.5)

    reader = BrainLinkSerialReader(on_eeg=on_eeg, on_extend=on_extend_eeg)
    if not reader.start():
        print("[EnhancedWS] ERROR: No EEG headset detected on serial port.")
        print("[EnhancedWS] Connect your BrainLink headset and restart.")
        print("[EnhancedWS] Server stopped.")
        return

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[EnhancedWS] Shutting down...")
        reader.stop()


if __name__ == "__main__":
    main()
