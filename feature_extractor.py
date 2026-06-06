import mediapipe as mp
from utils import calculate_angle


class FeatureExtractor:

    # =====================================
    # SQUAT + LUNGE FEATURES
    # =====================================

    def extract(self, landmarks):

        mp_pose = mp.solutions.pose

        left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]

        left_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
                     landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]

        left_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                      landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]

        right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                     landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]

        right_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
                      landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]

        right_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                       landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]

        shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]

        left_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
        right_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)

        return {
            "knee_angle": left_knee_angle,

            "hip": left_hip,
            "knee": left_knee,
            "ankle": left_ankle,
            "shoulder": shoulder,

            "left_knee_angle": left_knee_angle,
            "right_knee_angle": right_knee_angle,

            # REQUIRED FOR LUNGE
            "left_hip": left_hip,
            "left_knee": left_knee,
            "left_ankle": left_ankle,

            "right_hip": right_hip,
            "right_knee": right_knee,
            "right_ankle": right_ankle
        }

    # =====================================
    # PUSHUP FEATURES
    # =====================================

    def extract_pushup(self, landmarks):

        mp_pose = mp.solutions.pose

        shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]

        elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                 landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]

        wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                 landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]

        hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
               landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]

        knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
                landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]

        ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                 landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]

        elbow_angle = calculate_angle(shoulder, elbow, wrist)
        back_angle = calculate_angle(shoulder, hip, knee)

        return {
            "shoulder": shoulder,
            "elbow": elbow,
            "wrist": wrist,
            "hip": hip,
            "knee": knee,
            "ankle": ankle,
            "elbow_angle": elbow_angle,
            "back_angle": back_angle
        }

    # =====================================
    # PLANK FEATURES
    # =====================================
    def extract_plank(self, landmarks):

        mp_pose = mp.solutions.pose

        shoulder = [
            landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
            landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y
        ]

        elbow = [
            landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
            landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y
        ]

        wrist = [
            landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
            landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y
        ]

        hip = [
            landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
            landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y
        ]

        knee = [
            landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
            landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y
        ]

        ankle = [
            landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
            landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y
        ]

        elbow_angle = calculate_angle(
            shoulder,
            elbow,
            wrist
        )

        shoulder_angle = calculate_angle(
            elbow,
            shoulder,
            hip
        )

        plank_angle = calculate_angle(
            shoulder,
            hip,
            ankle
        )

        knee_angle = calculate_angle(
            hip,
            knee,
            ankle
        )

        return {
            "wrist": wrist,
            "elbow": elbow,
            "shoulder": shoulder,
            "hip": hip,
            "knee": knee,
            "ankle": ankle,

            "elbow_angle": elbow_angle,
            "shoulder_angle": shoulder_angle,
            "plank_angle": plank_angle,
            "knee_angle": knee_angle
        }

    # =====================================
    # CLASSIFIER FEATURES (FIXED)
    # =====================================

    def extract_classifier_features(self, landmarks):

        mp_pose = mp.solutions.pose

        left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                         landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]

        left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]

        left_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
                     landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]

        left_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                      landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]

        right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                     landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]

        right_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
                      landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]

        right_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                       landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]

        elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                 landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]

        wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                 landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]

        left_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
        right_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)

        elbow_angle = calculate_angle(left_shoulder, elbow, wrist)

        plank_angle = calculate_angle(left_shoulder, left_hip, left_ankle)

        return {
            # =====================================
            # ANGLES
            # =====================================
            "left_knee_angle": left_knee_angle,
            "right_knee_angle": right_knee_angle,
            "elbow_angle": elbow_angle,
            "plank_angle": plank_angle,

            # =====================================
            # FULL JOINTS (IMPORTANT FOR ANALYZERS)
            # =====================================
            "left_hip": left_hip,
            "right_hip": right_hip,
            "left_knee": left_knee,
            "right_knee": right_knee,
            "left_ankle": left_ankle,
            "right_ankle": right_ankle,
            "shoulder": left_shoulder,
            "elbow": elbow,
            "wrist": wrist,

            # =====================================
            # SPLIT COORDINATES (FOR UI / PANEL)
            # =====================================
            "hip_y": left_hip[1],
            "shoulder_y": left_shoulder[1],
            "knee_y": left_knee[1],
            "wrist_y": wrist[1],
            "elbow_y": elbow[1],

            "hip_x": left_hip[0],
            "shoulder_x": left_shoulder[0],
            "knee_x": left_knee[0],
            "elbow_x": elbow[0]
        }
