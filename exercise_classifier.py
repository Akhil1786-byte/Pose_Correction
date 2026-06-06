import numpy as np


class ExerciseClassifier:

    def classify(
        self,
        left_knee_angles,
        right_knee_angles,
        elbow_angles,
        plank_angles,
        hip_positions,
        shoulder_positions,
        knee_positions,
        elbow_positions,
        wrist_positions,
        hip_x_positions,
        shoulder_x_positions,
        knee_x_positions
    ):

        if len(left_knee_angles) == 0:
            return "unknown"

        left_range = (
            max(left_knee_angles)
            - min(left_knee_angles)
        )

        right_range = (
            max(right_knee_angles)
            - min(right_knee_angles)
        )

        elbow_range = (
            max(elbow_angles)
            - min(elbow_angles)
        )

        plank_mean = np.mean(
            plank_angles
        )
       
        plank_std = np.std(
            plank_angles
        )
        elbow_mean = np.mean(
            elbow_angles
        )

        min_len = min(
            len(left_knee_angles),
            len(right_knee_angles)
        )

        knee_diff = np.mean(
            np.abs(
                np.array(
                    left_knee_angles[:min_len]
                )
                -
                np.array(
                    right_knee_angles[:min_len]
                )
            )
        )

        hip_motion = (
            max(hip_positions)
            - min(hip_positions)
        )

        shoulder_motion = (
            max(shoulder_positions)
            - min(shoulder_positions)
        )

        knee_motion = (
            max(knee_positions)
            - min(knee_positions)
        )

        elbow_motion = (
            max(elbow_positions)
            - min(elbow_positions)
        )

        wrist_motion = (
            max(wrist_positions)
            - min(wrist_positions)
        )

        hip_x_motion = (
            max(hip_x_positions)
            - min(hip_x_positions)
        )

        shoulder_x_motion = (
            max(shoulder_x_positions)
            - min(shoulder_x_positions)
        )

        knee_x_motion = (
            max(knee_x_positions)
            - min(knee_x_positions)
        )

        movement_scores = {
            "hip": hip_motion,
            "shoulder": shoulder_motion,
            "knee": knee_motion,
            "elbow": elbow_motion,
            "wrist": wrist_motion
        }
        leg_score = (
            hip_motion +
            knee_motion
        )
        arm_score = (
            elbow_motion +
            wrist_motion
        )

        most_active = max(
            movement_scores,
            key=movement_scores.get
        )

        print("\n--------------------")
        print("LEFT RANGE :", left_range)
        print("RIGHT RANGE:", right_range)
        print("ELBOW RANGE:", elbow_range)
        print("KNEE DIFF  :", knee_diff)
        print("HIP MOTION :", hip_motion)
        print("SHOULDER   :", shoulder_motion)
        print("KNEE MOVE  :", knee_motion)
        print("ELBOW MOVE :", elbow_motion)
        print("WRIST MOVE :", wrist_motion)

        print("MOST ACTIVE:", most_active)
        print("ELBOW MEAN :", elbow_mean)

        print("LEG SCORE  :", leg_score)
        print("ARM SCORE  :", arm_score)
        print("--------------------")

        # PLANK

        if (
            plank_mean > 150
            and plank_std < 5
            and hip_motion < 0.03
            and shoulder_motion < 0.03
            and elbow_range < 30
        ):
            return "plank"
        # PUSHUP
        if (
            elbow_range > 80
            and  70 < elbow_mean < 140
            and hip_motion < 0.15
            and shoulder_motion < 0.25
        ):
            return "pushup"
        

        # LUNGE

        if (
            knee_diff > 20
            and (
                left_range > 60
                or right_range > 60
            )
            
        ):
            return "lunge"

        # SQUAT

        if (
            knee_diff < 30
            and left_range > 70
            and right_range > 70
            
        ):
            return "squat"
        
        
        

        return "unknown"
