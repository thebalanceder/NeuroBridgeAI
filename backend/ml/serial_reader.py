"""
Serial reader for BrainLink EEG headset.
Feeds real hardware data into the enhanced WS server (ML pipeline).
Same logic as test_HND.py but importable without modifying it.
"""
import threading
import time
import sys

try:
    from cushy_serial import CushySerial
    from BrainLinkParser import BrainLinkParser
    HAS_HARDWARE = True
except ImportError:
    HAS_HARDWARE = False


class BrainLinkSerialReader:
    def __init__(self, port="COM4", baud=56200, on_eeg=None, on_extend=None, on_gyro=None, on_rr=None):
        self.port = port
        self.baud = baud
        self.on_eeg = on_eeg
        self.on_extend = on_extend
        self.on_gyro = on_gyro
        self.on_rr = on_rr
        self.serial = None
        self.parser = None
        self.running = False
        self.thread = None

    def start(self):
        if not HAS_HARDWARE:
            print("[SerialReader] WARNING: cushy_serial/BrainLinkParser not installed.")
            print("[SerialReader] Run: pip install cushy-serial brainlink-parser")
            print("[SerialReader] Cannot read from EEG headset without these libraries.")
            return False

        self.parser = BrainLinkParser(
            self._wrap_on_eeg,
            self._wrap_on_extend,
            self._wrap_on_gyro,
            self._wrap_on_rr,
            lambda raw: None
        )

        try:
            self.serial = CushySerial(self.port, self.baud)

            @self.serial.on_message()
            def handle_serial_message(msg: bytes):
                if self.parser:
                    self.parser.parse(msg)

            self.running = True
            print(f"[SerialReader] Connected to {self.port} at {self.baud} baud")
            return True
        except Exception as e:
            print(f"[SerialReader] Failed to open {self.port}: {e}")
            print("[SerialReader] Cannot open serial port — no EEG headset detected.")
            return False

    def _wrap_on_eeg(self, data):
        if self.on_eeg:
            self.on_eeg({
                "attention": data.attention,
                "meditation": data.meditation,
                "delta": data.delta,
                "theta": data.theta,
                "lowAlpha": data.lowAlpha,
                "highAlpha": data.highAlpha,
                "lowBeta": data.lowBeta,
                "highBeta": data.highBeta,
                "lowGamma": data.lowGamma,
                "highGamma": data.highGamma
            })

    def _wrap_on_extend(self, data):
        if self.on_extend:
            self.on_extend({
                "ap": data.ap,
                "battery": data.battery,
                "version": data.version,
                "gnaw": data.gnaw,
                "temperature": data.temperature,
                "heart": data.heart
            })

    def _wrap_on_gyro(self, data):
        if self.on_gyro:
            self.on_gyro({"type": "gyro", "x": data[0], "y": data[1], "z": data[2]})

    def _wrap_on_rr(self, data):
        if self.on_rr:
            self.on_rr({"type": "rr", "rr1": data[0], "rr2": data[1], "rr3": data[2]})

    def stop(self):
        self.running = False
        if self.serial:
            try:
                self.serial.close()
            except Exception:
                pass


def simulation_loop(on_eeg=None, interval_range=(0.8, 1.2)):
    """Generate synthetic EEG data when hardware is unavailable."""
    import random
    print("[Simulator] Generating synthetic EEG data...")
    while True:
        if on_eeg:
            on_eeg({
                "attention": random.randint(30, 90),
                "meditation": random.randint(30, 90),
                "delta": random.randint(10000, 500000),
                "theta": random.randint(10000, 200000),
                "lowAlpha": random.randint(5000, 100000),
                "highAlpha": random.randint(5000, 80000),
                "lowBeta": random.randint(5000, 80000),
                "highBeta": random.randint(5000, 60000),
                "lowGamma": random.randint(2000, 50000),
                "highGamma": random.randint(1000, 30000)
            })
        time.sleep(random.uniform(*interval_range))
