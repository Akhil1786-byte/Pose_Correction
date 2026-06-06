import cv2
import numpy as np
from base_analyzer import BaseAnalyzer


class PushupAnalyzer(BaseAnalyzer):

    def __init__(self):
        self.counter = 0
        self.stage = "UP"

    # =====================================
    # LINE DEVIATION FUNCTION
    # =====================================

    def line_deviation(self, p1, p2, p3):

        p1 = np.array(p1)
        p2 = np.array(p2)
        p3 = np.array(p3)

        return np.abs(np.cross(p3 - p1, p1 - p2)) / np.linalg.norm(p3 - p1)

    # =====================================
    # MAIN PROCESS
    # =====================================

    def process(self, frame, features, fps=None):

        h, w, _ = frame.shape

        elbow_angle = features["elbow_angle"]
        back_angle = features["back_angle"]

        shoulder = features["shoulder"]
        elbow = features["elbow"]
        wrist = features["wrist"]
        hip = features["hip"]
        knee = features["knee"]
        ankle = features["ankle"]

        # =====================================
        # REP COUNTING
        # =====================================

        if elbow_angle < 90:
            self.stage = "DOWN"

        if elbow_angle > 150 and self.stage == "DOWN":
            self.stage = "UP"
            self.counter += 1

        # =====================================
        # BODY ALIGNMENT 
        # =====================================

        alignment_error = self.line_deviation(shoulder, hip, ankle)

        if alignment_error < 0.02:
            form_status = "GOOD BODY ALIGNMENT"
            form_color = (0, 255, 0)

        elif alignment_error < 0.05:
            form_status = "SLIGHT HIP DEVIATION"
            form_color = (0, 165, 255)

        else:
            form_status = "BAD FORM - BODY NOT STRAIGHT"
            form_color = (0, 0, 255)

        # =====================================
        # PUSHUP STATUS
        # =====================================

        if back_angle < 160:
            status = "KEEP BACK STRAIGHT"
            color = (0, 0, 255)

        else:
            if elbow_angle < 90:
                status = "GOOD PUSHUP"
                color = (0, 255, 0)

            elif elbow_angle < 120:
                status = "PARTIAL PUSHUP"
                color = (0, 165, 255)

            else:
                status = "UP POSITION"
                color = (255, 255, 255)

        # =====================================
        #  STATUS 
        # =====================================

        main_status = status
        alignment_status = form_status
        # =====================================
        # PIXEL CONVERSION
        # =====================================

        shoulder_px = (int(shoulder[0] * w), int(shoulder[1] * h))
        elbow_px = (int(elbow[0] * w), int(elbow[1] * h))
        wrist_px = (int(wrist[0] * w), int(wrist[1] * h))
        hip_px = (int(hip[0] * w), int(hip[1] * h))
        knee_px = (int(knee[0] * w), int(knee[1] * h))
        ankle_px = (int(ankle[0] * w), int(ankle[1] * h))
        

        # =====================================
        # DRAW LINES
        # =====================================

        cv2.line(frame, shoulder_px, elbow_px, color, 3)
        cv2.line(frame, elbow_px, wrist_px, color, 3)
        cv2.line(frame, shoulder_px, hip_px, color, 4)
        cv2.line(frame, hip_px, knee_px, color, 4)
        cv2.line(frame, knee_px, ankle_px, color, 4)
        # =====================================
        # DRAW JOINTS
        # =====================================

        cv2.circle(frame, shoulder_px, 5, color, -1)
        cv2.circle(frame, elbow_px, 5, color, -1)
        cv2.circle(frame, wrist_px, 5, color, -1)
        cv2.circle(frame, hip_px, 6, color, -1)
        cv2.circle(frame, knee_px, 6, color, -1)
        cv2.circle(frame, ankle_px, 6, color, -1)
        # =====================================
        # INFO PANEL
        # =====================================

        panel = self.create_panel(
            frame.shape[0],
            self.counter,
            self.stage,
            main_status,
            
            color,
            elbow_angle,
            exercise_name="pushup",
            extra_status=alignment_status
        )

        combined = np.hstack((frame, panel))

        return combined
