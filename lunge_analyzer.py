import cv2
import numpy as np

from base_analyzer import BaseAnalyzer


class LungeAnalyzer(BaseAnalyzer):

    def __init__(self):

        self.counter = 0
        self.stage = "UP"

    def process(self, frame, features, fps=None):

        h, w, _ = frame.shape

        # ==========================
        # ANGLES (SAFE ACCESS)
        # ==========================

        left_angle = features.get("left_knee_angle")
        right_angle = features.get("right_knee_angle")

        if left_angle is None or right_angle is None:
            return frame

        min_angle = min(left_angle, right_angle)

        # ==========================
        # LANDMARKS (SAFE)
        # ==========================

        left_hip = features.get("left_hip")
        left_knee = features.get("left_knee")
        left_ankle = features.get("left_ankle")

        right_hip = features.get("right_hip")
        right_knee = features.get("right_knee")
        right_ankle = features.get("right_ankle")

        # 🚨 HARD STOP if missing
        if None in [
            left_hip, left_knee, left_ankle,
            right_hip, right_knee, right_ankle
        ]:
            return frame

        # ==========================
        # REP COUNTING
        # ==========================

        if min_angle < 100:
            self.stage = "DOWN"

        if (
            left_angle > 150 and
            right_angle > 150 and
            self.stage == "DOWN"
        ):
            self.stage = "UP"
            self.counter += 1

        # ==========================
        # STATUS
        # ==========================

        if min_angle < 100:
            status = "GOOD LUNGE"
            color = (0, 255, 0)

        elif min_angle < 130:
            status = "PARTIAL LUNGE"
            color = (0, 165, 255)

        elif min_angle < 160:
            status = "BAD LUNGE"
            color = (0, 0, 255)

        else:
            status = "STANDING"
            color = (255, 255, 255)

        # ==========================
        # PIXELS
        # ==========================

        def to_px(pt):
            return (int(pt[0] * w), int(pt[1] * h))

        left_hip_px = to_px(left_hip)
        left_knee_px = to_px(left_knee)
        left_ankle_px = to_px(left_ankle)

        right_hip_px = to_px(right_hip)
        right_knee_px = to_px(right_knee)
        right_ankle_px = to_px(right_ankle)

        # ==========================
        # DRAW
        # ==========================

        cv2.line(frame, left_hip_px, left_knee_px, color, 3)
        cv2.line(frame, left_knee_px, left_ankle_px, color, 3)

        cv2.line(frame, right_hip_px, right_knee_px, color, 3)
        cv2.line(frame, right_knee_px, right_ankle_px, color, 3)

        for p in [
            left_hip_px, left_knee_px, left_ankle_px,
            right_hip_px, right_knee_px, right_ankle_px
        ]:
            cv2.circle(frame, p, 5, color, -1)

        # ==========================
        # PANEL
        # ==========================

        panel = self.create_panel(
            frame.shape[0],
            self.counter,
            self.stage,
            status,
            color,
            min_angle,
            exercise_name="lunge"
        )

        combined = np.hstack((frame, panel))

        return combined
