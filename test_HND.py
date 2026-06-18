import asyncio
import json
import threading
import queue
import websockets
from cushy_serial import CushySerial
from BrainLinkParser import BrainLinkParser

# WebSocket clients management
connected_clients = set()
ws_loop = None  # Will hold the running asyncio event loop
data_queue = queue.Queue()  # Thread-safe queue for broadcasting data

async def broadcast_data(data: dict):
    """Send data to all connected WebSocket clients."""
    if connected_clients:
        message = json.dumps(data)
        await asyncio.gather(
            *[client.send(message) for client in connected_clients],
            return_exceptions=True
        )

def compute_emotion(data: dict) -> dict:
    """Compute emotional state from EEG brainwave data."""
    attention = data.get('attention', 50)
    meditation = data.get('meditation', 50)
    
    # EEG band power ratios for emotion detection
    delta = data.get('delta', 0)
    theta = data.get('theta', 0)
    low_alpha = data.get('lowAlpha', 0)
    high_alpha = data.get('highAlpha', 0)
    low_beta = data.get('lowBeta', 0)
    high_beta = data.get('highBeta', 0)
    low_gamma = data.get('lowGamma', 0)
    high_gamma = data.get('highGamma', 0)
    
    # Calculate aggregate metrics
    alpha_power = low_alpha + high_alpha
    beta_power = low_beta + high_beta
    theta_power = theta
    gamma_power = low_gamma + high_gamma
    
    # Stress level: high beta/alpha ratio indicates stress
    total_alpha_beta = alpha_power + beta_power
    if total_alpha_beta > 0:
        stress_ratio = beta_power / total_alpha_beta
        stress_level = min(100, int(stress_ratio * 150))
    else:
        stress_level = 50
    
    # Engagement: combination of attention and gamma activity
    engagement = min(100, int((attention * 0.6 + (gamma_power / max(gamma_power + delta, 1)) * 100) * 0.7))
    
    # Relaxation: meditation and alpha waves
    relaxation = min(100, int((meditation * 0.5 + alpha_power / max(alpha_power + beta_power, 1) * 100) * 0.8))
    
    # Emotional valence: positive vs negative affect
    valence_score = (alpha_power + low_beta) - (high_beta + theta_power)
    if valence_score > 2000:
        valence = 'positive'
    elif valence_score < -2000:
        valence = 'negative'
    else:
        valence = 'neutral'
    
    # Dominant emotional state
    if stress_level > 65 and attention > 60:
        dominant_state = 'stressed'
    elif meditation > 65 and stress_level < 40:
        dominant_state = 'relaxed'
    elif attention > 70 and stress_level < 50:
        dominant_state = 'focused'
    elif theta_power > alpha_power and meditation < 40:
        dominant_state = 'drowsy'
    elif attention > 50 and stress_level < 60:
        dominant_state = 'alert'
    else:
        dominant_state = 'neutral'
    
    return {
        'dominant_state': dominant_state,
        'emotional_valence': valence,
        'stress_level': stress_level,
        'engagement': engagement,
        'relaxation': relaxation,
        'arousal': min(100, int((attention + (beta_power / max(beta_power + alpha_power, 1)) * 100) / 2))
    }

def onRaw(raw):
    # print("raw = " + str(raw))
    return

def onEEG(data):
    eeg_payload = {
        'type': 'eeg',
        'attention': data.attention,
        'meditation': data.meditation,
        'delta': data.delta,
        'theta': data.theta,
        'lowAlpha': data.lowAlpha,
        'highAlpha': data.highAlpha,
        'lowBeta': data.lowBeta,
        'highBeta': data.highBeta,
        'lowGamma': data.lowGamma,
        'highGamma': data.highGamma
    }
    
    # Compute emotion from EEG data
    emotion = compute_emotion(eeg_payload)
    eeg_payload['emotion'] = emotion
    
    # Queue data for WebSocket broadcast (thread-safe)
    data_queue.put(eeg_payload)
    
    print("attention = " + str(data.attention) +
          " meditation = " + str(data.meditation) +
          " delta = " + str(data.delta) +
          " theta = " + str(data.theta) +
          " lowAlpha = " + str(data.lowAlpha) +
          " highAlpha = " + str(data.highAlpha) +
          " lowBeta = " + str(data.lowBeta) +
          " highBeta = " + str(data.highBeta) +
          " lowGamma = " + str(data.lowGamma) +
          " highGamma = " + str(data.highGamma))
    return

def onExtendEEG(data):
    extend_payload = {
        'type': 'extend_eeg',
        'ap': data.ap,
        'battery': data.battery,
        'version': data.version,
        'gnaw': data.gnaw,
        'temperature': data.temperature,
        'heart': data.heart
    }
    
    # Queue extended EEG data (vitals)
    data_queue.put(extend_payload)
    
    print("ap = " + str(data.ap) +
          " battery = " + str(data.battery) +
          " version = " + str(data.version) +
          " gnaw = " + str(data.gnaw) +
          " temperature = " + str(data.temperature) +
          " heart = " + str(data.heart))
    return

def onGyro(x, y, z):
    gyro_payload = {
        'type': 'gyro',
        'x': x,
        'y': y,
        'z': z
    }
    
    # Queue gyro data
    data_queue.put(gyro_payload)
    
    print("x = " + str(x) + " y = " + str(y) + " z = " + str(z))
    return

def onRR(rr1, rr2, rr3):
    rr_payload = {
        'type': 'rr',
        'rr1': rr1,
        'rr2': rr2,
        'rr3': rr3
    }
    
    # Queue RR data
    data_queue.put(rr_payload)
    
    print("rr1 = " + str(rr1) + " rr2 = " + str(rr2) + " rr3 = " + str(rr3))
    return

parser = BrainLinkParser(onEEG, onExtendEEG, onGyro, onRR, onRaw)

serial = CushySerial('COM4', 56200)

@serial.on_message()
def handle_serial_message(msg: bytes):
    parser.parse(msg)
    # print(f"[serial] rec msg: {msg}")

# WebSocket server handler
async def ws_handler(websocket):
    """Handle incoming WebSocket connections."""
    connected_clients.add(websocket)
    print(f"[WS] Client connected. Total clients: {len(connected_clients)}")
    try:
        # Keep connection alive
        await websocket.wait_closed()
    finally:
        connected_clients.discard(websocket)
        print(f"[WS] Client disconnected. Total clients: {len(connected_clients)}")

async def data_broadcast_loop():
    """Continuously check the queue and broadcast data to all clients."""
    while True:
        try:
            # Non-blocking check for data
            while not data_queue.empty():
                data = data_queue.get_nowait()
                await broadcast_data(data)
            # Small delay to prevent busy waiting
            await asyncio.sleep(0.01)
        except queue.Empty:
            await asyncio.sleep(0.01)
        except Exception as e:
            print(f"[WS] Broadcast error: {e}")
            await asyncio.sleep(0.1)

# Start WebSocket server
async def start_ws_server():
    """Start the WebSocket server on port 8765."""
    global ws_loop
    ws_loop = asyncio.get_event_loop()
    
    print("[WS] Starting NeuroBridge EEG WebSocket server on ws://127.0.0.1:8765")
    
    # Start both the server and the broadcast loop
    server = await websockets.serve(ws_handler, "127.0.0.1", 8765)
    broadcast_task = asyncio.create_task(data_broadcast_loop())
    
    print("[WS] Server ready. Waiting for connections...")
    await asyncio.Future()  # run forever

if __name__ == "__main__":
    # Run WebSocket server in background thread
    def run_ws_server():
        asyncio.run(start_ws_server())
    
    ws_thread = threading.Thread(target=run_ws_server, daemon=True)
    ws_thread.start()
    
    # Give the WS server a moment to start
    import time
    time.sleep(0.5)
    
    print("[NeuroBridge] Brainwave sensor active. Streaming to dashboard via WebSocket.")
    print("[NeuroBridge] Waiting for serial data from COM4...")
    
    # Main thread continues with serial reading
    # The serial library should have its own event loop
    # If it blocks, the WebSocket thread will still serve clients
