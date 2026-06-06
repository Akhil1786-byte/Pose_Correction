import cv2
import numpy as np

from base_analyzer import BaseAnalyzer


class SquatAnalyzer(BaseAnalyzer):

    def __init__(self):

        self.counter = 0
        self.stage = "UP"

    def process(
        self,
        frame,
        features,
        fps=None
    ):

        self.frame_height = frame.shape[0]

        h, w, _ = frame.shape

        angle = features["knee_angle"]

        hip = features["hip"]
        knee = features["knee"]
        ankle = features["ankle"]
        shoulder = features["shoulder"]

        if angle < 90:
            self.stage = "DOWN"

        if angle > 145 and self.stage == "DOWN":
            self.stage = "UP"
            self.counter += 1

        if angle > 140:

            status = "STANDING"
            color = (255,255,255)

        elif angle < 80:

            status = "GOOD SQUAT"
            color = (0,255,0)

        elif angle < 100:

            status = "PARTIAL SQUAT"
            color = (0,165,255)

        else:

            status = "BAD SQUAT"
            color = (0,0,255)

        shoulder_px = (
            int(shoulder[0] * w),
            int(shoulder[1] * h)
        )

        hip_px = (
            int(hip[0] * w),
            int(hip[1] * h)
        )

        knee_px = (
            int(knee[0] * w),
            int(knee[1] * h)
        )

        ankle_px = (
            int(ankle[0] * w),
            int(ankle[1] * h)
        )

        cv2.line(
            frame,
            shoulder_px,
            hip_px,
            color,
            3
        )

        cv2.line(
            frame,
            hip_px,
            knee_px,
            color,
            3
        )

        cv2.line(
            frame,
            knee_px,
            ankle_px,
            color,
            3
        )

        cv2.circle(frame, shoulder_px, 5, color, -1)
        cv2.circle(frame, hip_px, 5, color, -1)
        cv2.circle(frame, knee_px, 5, color, -1)
        cv2.circle(frame, ankle_px, 5, color, -1)

        panel = self.create_panel(
            frame.shape[0],            
            self.counter,
            self.stage,
            status,
            color,
            angle,
            exercise_name="squat"
        )

        combined = np.hstack(
            (frame, panel)
        )

        return combined
