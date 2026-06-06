import cv2
import numpy as np
import time


class BaseAnalyzer:

    PANEL_WIDTH = 350

    def create_panel(
        self,
        frame_height,
        reps,
        stage,
        status,
        color,
        angle,
        exercise_name="UNKNOWN",
        timer=None,
        extra_status=None
    ):

        panel = np.zeros(
            (frame_height, self.PANEL_WIDTH, 3),
            dtype=np.uint8
        )

        panel[:] = (30, 30, 30)

        # TITLE
        cv2.putText(
            panel,
            "EXERCISE ANALYSIS",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            panel,
            f"EXERCISE : {exercise_name.upper()}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.line(panel, (20, 105), (320, 105), (255, 255, 255), 1)

        # REPS or TIME 
        if exercise_name.lower() == "plank":

            cv2.putText(
                panel,
                f"TIME : {timer:.1f}s" if timer else "TIME : 0s",
                (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )
        else:

            cv2.putText(
                panel,
                f"REPS : {reps}",
                (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

        # STAGE
        cv2.putText(
            panel,
            f"STAGE : {stage}",
            (20, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # ANGLE
        cv2.putText(
            panel,
            f"ANGLE : {int(angle)}",
            (20, 270),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # STATUS
        cv2.circle(panel, (40, 340), 15, color, -1)

        cv2.putText(
            panel,
            status,
            (70, 348),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )
        if extra_status is not None:
            cv2.putText(
                panel,
                f"Body: {extra_status}",
                (40, 310),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )
        

        return panel
