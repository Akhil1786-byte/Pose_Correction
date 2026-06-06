import cv2
import numpy as np
import time
from base_analyzer import BaseAnalyzer


class PlankAnalyzer(BaseAnalyzer):

    def __init__(self):
        super().__init__()
        
        self.timer = 0
        self.stage = "HOLD"
        self.hold_frames = 0
        
    def process(
        self,
        frame,
        features,
        fps
    ):

        h, w, _ = frame.shape

        # ==========================
        # FEATURES
        # ==========================

        plank_angle = features["plank_angle"]
        elbow_angle = features["elbow_angle"]
        shoulder_angle = features["shoulder_angle"]
        knee_angle = features["knee_angle"]
        wrist = features["wrist"]
        shoulder = features["shoulder"]
        hip = features["hip"]
        ankle = features["ankle"]
        elbow = features["elbow"]
        knee = features["knee"]
        

        # ==========================
        # FORM CHECK
        # ==========================

        feedback = "GOOD PLANK"

        if plank_angle < 160:

            feedback = "RAISE HIPS"
            color = (0, 0, 255)

        elif plank_angle > 190:

            feedback = "LOWER HIPS"
            color = (0, 0, 255)

        elif knee_angle < 160:

            feedback = "STRAIGHTEN LEGS"
            color = (0, 165, 255)

        elif elbow_angle < 70:

            feedback = "ELBOW POSITION"
            color = (0, 165, 255)

        else:

            feedback = "GOOD PLANK"
            color = (0, 255, 0)

            self.hold_frames += 1
            self.timer = self.hold_frames / fps
        status = feedback

        # ==========================
        # PIXEL CONVERSION
        # ==========================

        shoulder_px = (
            int(shoulder[0] * w),
            int(shoulder[1] * h)
        )

        hip_px = (
            int(hip[0] * w),
            int(hip[1] * h)
        )

        ankle_px = (
            int(ankle[0] * w),
            int(ankle[1] * h)
        )
        wrist_px = (
            int(wrist[0] * w),
            int(wrist[1] * h)
        )

        elbow_px = (
            int(elbow[0] * w),
            int(elbow[1] * h)
        )

        knee_px = (
            int(knee[0] * w),
            int(knee[1] * h)
        )

        # ==========================
        # BODY LINES
        # ==========================

        cv2.line(frame, wrist_px, elbow_px, color, 3)
        cv2.line(frame, elbow_px, shoulder_px, color, 3)
        cv2.line(frame, shoulder_px, hip_px, color, 3)
        cv2.line(frame, hip_px, knee_px, color, 3)
        cv2.line(frame, knee_px, ankle_px, color, 3)

        # ==========================
        # JOINTS
        # ==========================

        cv2.circle(frame, wrist_px, 5, color, -1)
        cv2.circle(frame, elbow_px, 5, color, -1)
        cv2.circle(frame, shoulder_px, 5, color, -1)
        cv2.circle(frame, hip_px, 5, color, -1)
        cv2.circle(frame, knee_px, 5, color, -1)
        cv2.circle(frame, ankle_px, 5, color, -1)

        # ==========================
        # PANEL
        # ==========================

        panel = self.create_panel(
            frame.shape[0],
            0,
            "HOLD",
            status,
            color,
            plank_angle,
            exercise_name="plank",
            timer=self.timer
        )
        combined = np.hstack(
            (frame, panel)
        )

        return combined
