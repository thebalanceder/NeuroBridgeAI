"""
Server-side pose analysis module.

Optimizes and enhances MediaPipe pose data with:
- Kalman filtering for landmark smoothing
- Repetitive motion detection (stimming)
- Body symmetry analysis
- Tension/posture assessment
- Movement velocity and acceleration tracking

Works alongside the client-side MediaPipe pose estimation.
"""
import numpy as np
from collections import deque

KEYPOINT_NAMES = [
    "nose", "leftEyeInner", "leftEye", "leftEyeOuter",
    "rightEyeInner", "rightEye", "rightEyeOuter",
    "leftEar", "rightEar", "mouthLeft", "mouthRight",
    "leftShoulder", "rightShoulder", "leftElbow", "rightElbow",
    "leftWrist", "rightWrist", "leftPinky", "rightPinky",
    "leftIndex", "rightIndex", "leftThumb", "rightThumb",
    "leftHip", "rightHip", "leftKnee", "rightKnee",
    "leftAnkle", "rightAnkle", "leftHeel", "rightHeel",
    "leftFootIndex", "rightFootIndex"
]

UPPER_BODY = [0, 11, 12, 13, 14, 15, 16]
LOWER_BODY = [23, 24, 25, 26, 27, 28]
LEFT_SIDE = [1, 2, 3, 7, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]
RIGHT_SIDE = [4, 5, 6, 8, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32]


class KalmanFilter1D:
    def __init__(self, process_noise=0.01, measurement_noise=0.1):
        self.x = 0.0
        self.p = 1.0
        self.q = process_noise
        self.r = measurement_noise
        self.initialized = False

    def update(self, measurement):
        if not self.initialized:
            self.x = measurement
            self.initialized = True
            return measurement
        p_pred = self.p + self.q
        k = p_pred / (p_pred + self.r)
        self.x = self.x + k * (measurement - self.x)
        self.p = (1 - k) * p_pred
        return self.x


class LandmarkSmoother:
    def __init__(self, num_keypoints=33, process_noise=0.005, measurement_noise=0.08):
        self.filters_x = [KalmanFilter1D(process_noise, measurement_noise) for _ in range(num_keypoints)]
        self.filters_y = [KalmanFilter1D(process_noise, measurement_noise) for _ in range(num_keypoints)]
        self.filters_z = [KalmanFilter1D(process_noise, measurement_noise) for _ in range(num_keypoints)]
        self.filters_v = [KalmanFilter1D(process_noise * 2, measurement_noise) for _ in range(num_keypoints)]

    def smooth(self, landmarks):
        smoothed = []
        for i, lm in enumerate(landmarks):
            x = self.filters_x[i].update(lm.x)
            y = self.filters_y[i].update(lm.y)
            z = self.filters_z[i].update(lm.z)
            v = self.filters_v[i].update(lm.visibility)
            smoothed.append(type("LM", (), {"x": x, "y": y, "z": z, "visibility": v})())
        return smoothed


class PoseAnalyzer:
    def __init__(self, buffer_size=90, smoothing_strength=0.15):
        self.smoother = LandmarkSmoother()
        self.motion_buffer = deque(maxlen=buffer_size)
        self.velocity_buffer = deque(maxlen=buffer_size)
        self.symmetry_buffer = deque(maxlen=30)
        self.tension_buffer = deque(maxlen=30)
        self.last_positions = None
        self.s_symmetry = 0.5
        self.s_tension = 0.3
        self.s_motion = 0.0

    def analyze(self, landmarks):
        if not landmarks or len(landmarks) < 33:
            return self._empty_result()

        smoothed = self.smoother.smooth(landmarks)

        left_shoulder = smoothed[11]
        right_shoulder = smoothed[12]
        left_hip = smoothed[23]
        right_hip = smoothed[24]
        left_wrist = smoothed[15]
        right_wrist = smoothed[16]
        left_elbow = smoothed[13]
        right_elbow = smoothed[14]
        left_knee = smoothed[25]
        right_knee = smoothed[26]
        left_ankle = smoothed[27]
        right_ankle = smoothed[28]
        nose = smoothed[0]

        current_pos = {
            "lw": (left_wrist.x, left_wrist.y),
            "rw": (right_wrist.x, right_wrist.y),
            "le": (left_elbow.x, left_elbow.y),
            "re": (right_elbow.x, right_elbow.y),
            "ls": (left_shoulder.x, left_shoulder.y),
            "rs": (right_shoulder.x, right_shoulder.y),
            "lh": (left_hip.x, left_hip.y),
            "rh": (right_hip.x, right_hip.y),
            "lk": (left_knee.x, left_knee.y),
            "rk": (right_knee.x, right_knee.y),
            "la": (left_ankle.x, left_ankle.y),
            "ra": (right_ankle.x, right_ankle.y),
            "n": (nose.x, nose.y)
        }

        velocity = 0.0
        motion = 0.0
        if self.last_positions:
            vel_sum = 0.0
            count = 0
            for key in current_pos:
                if key in self.last_positions:
                    dx = current_pos[key][0] - self.last_positions[key][0]
                    dy = current_pos[key][1] - self.last_positions[key][1]
                    vel_sum += np.sqrt(dx ** 2 + dy ** 2)
                    count += 1
            if count > 0:
                velocity = vel_sum / count
            motion = min(100, velocity * 5000)
        self.last_positions = current_pos

        self.velocity_buffer.append(velocity)
        self.motion_buffer.append(motion)

        avg_velocity = np.mean(self.velocity_buffer) if self.velocity_buffer else 0
        avg_motion = np.mean(self.motion_buffer) if self.motion_buffer else 0

        variance = np.var(self.velocity_buffer) if len(self.velocity_buffer) > 5 else 0
        is_repetitive = bool(variance < 0.00002 and avg_velocity > 0.004)

        shoulder_width = abs(right_shoulder.x - left_shoulder.x)
        hip_width = abs(right_hip.x - left_hip.x)
        shoulder_hip_ratio = shoulder_width / max(hip_width, 0.01)
        spine_angle = np.arctan2(
            (left_hip.y + right_hip.y) / 2 - (left_shoulder.y + right_shoulder.y) / 2,
            (left_hip.x + right_hip.x) / 2 - (left_shoulder.x + right_shoulder.x) / 2
        )

        left_wrist_shoulder_dist = np.sqrt((left_wrist.x - left_shoulder.x) ** 2 +
                                           (left_wrist.y - left_shoulder.y) ** 2)
        right_wrist_shoulder_dist = np.sqrt((right_wrist.x - right_shoulder.x) ** 2 +
                                            (right_wrist.y - right_shoulder.y) ** 2)
        symmetry = 1.0 - min(1.0, abs(left_wrist_shoulder_dist - right_wrist_shoulder_dist) /
                             max(left_wrist_shoulder_dist + right_wrist_shoulder_dist, 0.01))

        self.symmetry_buffer.append(symmetry)
        avg_symmetry = np.mean(self.symmetry_buffer) if self.symmetry_buffer else 0.5

        shoulder_y_diff = abs(left_shoulder.y - right_shoulder.y)
        elbow_flex_left = self._angle_between(
            (left_shoulder.x, left_shoulder.y),
            (left_elbow.x, left_elbow.y),
            (left_wrist.x, left_wrist.y)
        )
        elbow_flex_right = self._angle_between(
            (right_shoulder.x, right_shoulder.y),
            (right_elbow.x, right_elbow.y),
            (right_wrist.x, right_wrist.y)
        )
        tension_score = min(1.0, (shoulder_y_diff * 3) +
                            (1.0 - min(elbow_flex_left, elbow_flex_right) / 180) * 0.5)

        self.tension_buffer.append(tension_score)
        avg_tension = np.mean(self.tension_buffer) if self.tension_buffer else 0.3

        alpha = 0.15
        self.s_symmetry = self.s_symmetry * (1 - alpha) + avg_symmetry * alpha
        self.s_tension = self.s_tension * (1 - alpha) + avg_tension * alpha
        self.s_motion = self.s_motion * (1 - alpha) + (avg_motion / 100) * alpha

        posture = "upright"
        if abs(spine_angle) > 0.3:
            posture = "leaning"
        if shoulder_hip_ratio < 0.7:
            posture = "slouching"

        return {
            "motion_level": int(round(avg_motion)),
            "velocity": round(float(avg_velocity), 5),
            "is_repetitive_motion": is_repetitive,
            "symmetry": round(float(self.s_symmetry), 3),
            "tension": round(float(self.s_tension), 3),
            "posture": posture,
            "spine_angle": round(float(spine_angle), 3),
            "shoulder_hip_ratio": round(float(shoulder_hip_ratio), 2),
            "upper_body_stable": bool(avg_motion < 20),
            "lower_body_stable": bool(avg_motion < 15)
        }

    def _angle_between(self, a, b, c):
        v1 = np.array([a[0] - b[0], a[1] - b[1]])
        v2 = np.array([c[0] - b[0], c[1] - b[1]])
        dot = np.dot(v1, v2)
        norm = np.linalg.norm(v1) * np.linalg.norm(v2)
        if norm == 0:
            return 0
        return np.degrees(np.arccos(np.clip(dot / norm, -1.0, 1.0)))

    def _empty_result(self):
        return {
            "motion_level": 0, "velocity": 0.0, "is_repetitive_motion": False,
            "symmetry": 0.5, "tension": 0.3, "posture": "unknown",
            "spine_angle": 0.0, "shoulder_hip_ratio": 1.0,
            "upper_body_stable": True, "lower_body_stable": True
        }

    def reset(self):
        self.smoother = LandmarkSmoother()
        self.motion_buffer.clear()
        self.velocity_buffer.clear()
        self.symmetry_buffer.clear()
        self.tension_buffer.clear()
        self.last_positions = None
