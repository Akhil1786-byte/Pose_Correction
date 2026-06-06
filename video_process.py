import cv2
import os
import subprocess
from datetime import datetime

from pose_estimator import PoseEstimator
from feature_extractor import FeatureExtractor
from exercise_classifier import ExerciseClassifier

from squat_analyzer import SquatAnalyzer
from pushup_analyzer import PushupAnalyzer
from lunge_analyzer import LungeAnalyzer
from plank_analyzer import PlankAnalyzer


def process_video(input_video, output_video):

    CLASSIFICATION_FRAMES = 180

    pose_estimator = PoseEstimator()
    feature_extractor = FeatureExtractor()
    classifier = ExerciseClassifier()

    cap = cv2.VideoCapture(input_video)

    if not cap.isOpened():
        raise Exception("Could not open video")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    panel_width = 350

    writer = cv2.VideoWriter(
        output_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width + panel_width, height)
    )

    # =====================================
    # CLASSIFICATION STORAGE
    # =====================================

    left_knee_angles = []
    right_knee_angles = []
    elbow_angles = []
    plank_angles = []

    hip_positions = []
    shoulder_positions = []
    knee_positions = []

    elbow_positions = []
    wrist_positions = []

    hip_x_positions = []
    shoulder_x_positions = []
    knee_x_positions = []

    frame_count = 0

    exercise_detected = False
    exercise_type = "unknown"

    analyzer = None

    # =====================================
    # BUFFER
    # =====================================

    buffer_frames = []
    buffer_landmarks = []

    # =====================================
    # MAIN LOOP
    # =====================================

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        display_frame = frame.copy()

        landmarks = pose_estimator.get_landmarks(
            display_frame
        )

        if not landmarks:
            continue

        # =====================================
        # PHASE 1 : DETECT EXERCISE
        # =====================================

        if not exercise_detected:

            buffer_frames.append(
                display_frame.copy()
            )

            buffer_landmarks.append(
                landmarks
            )

            classifier_features = (
                feature_extractor
                .extract_classifier_features(
                    landmarks
                )
            )

            left_knee_angles.append(
                classifier_features["left_knee_angle"]
            )

            right_knee_angles.append(
                classifier_features["right_knee_angle"]
            )

            elbow_angles.append(
                classifier_features["elbow_angle"]
            )

            plank_angles.append(
                classifier_features["plank_angle"]
            )

            hip_positions.append(
                classifier_features["hip_y"]
            )

            shoulder_positions.append(
                classifier_features["shoulder_y"]
            )

            knee_positions.append(
                classifier_features["knee_y"]
            )

            elbow_positions.append(
                classifier_features["elbow_y"]
            )

            wrist_positions.append(
                classifier_features["wrist_y"]
            )

            hip_x_positions.append(
                classifier_features["hip_x"]
            )

            shoulder_x_positions.append(
                classifier_features["shoulder_x"]
            )

            knee_x_positions.append(
                classifier_features["knee_x"]
            )

            frame_count += 1

            if frame_count >= CLASSIFICATION_FRAMES:

                exercise_type = classifier.classify(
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
                )

                print(
                    f"\nDetected Exercise : {exercise_type}"
                )

                exercise_detected = True

                # =====================================
                # CREATE ANALYZER
                # =====================================

                if exercise_type == "squat":

                    analyzer = SquatAnalyzer()

                elif exercise_type == "pushup":

                    analyzer = PushupAnalyzer()

                elif exercise_type == "lunge":

                    analyzer = LungeAnalyzer()

                elif exercise_type == "plank":

                    analyzer = PlankAnalyzer()

                else:

                    print(
                        "Could not detect exercise"
                    )

                    break

                # =====================================
                # PROCESS BUFFER
                # =====================================

                print(
                    "Analyzing buffered frames..."
                )

                for saved_frame, saved_landmarks in zip(
                    buffer_frames,
                    buffer_landmarks
                ):

                    if exercise_type == "squat":

                        features = (
                            feature_extractor.extract(
                                saved_landmarks
                            )
                        )

                    elif exercise_type == "pushup":

                        features = (
                            feature_extractor.extract_pushup(
                                saved_landmarks
                            )
                        )

                    elif exercise_type == "lunge":

                        features = (
                            feature_extractor.extract(
                                saved_landmarks
                            )
                        )

                    elif exercise_type == "plank":

                        features = (
                            feature_extractor.extract_plank(
                                saved_landmarks
                            )
                        )

                    analyzed_frame = (
                        analyzer.process(
                            saved_frame,
                            features,
                            fps
                        )
                    )

                    writer.write(
                        analyzed_frame
                    )

                print(
                    "Buffered frames complete."
                )

        # =====================================
        # PHASE 2 : ANALYZE EXERCISE
        # =====================================

        else:

            if exercise_type == "squat":

                features = (
                    feature_extractor.extract(
                        landmarks
                    )
                )

            elif exercise_type == "pushup":

                features = (
                    feature_extractor.extract_pushup(
                        landmarks
                    )
                )

            elif exercise_type == "lunge":

                features = (
                    feature_extractor.extract(
                        landmarks
                    )
                )

            elif exercise_type == "plank":

                features = (
                    feature_extractor.extract_plank(
                        landmarks
                    )
                )

            else:
                continue

            display_frame = analyzer.process(
                display_frame,
                features,
                fps
            )

            writer.write(
                display_frame
            )

    # =====================================
    # CLEANUP
    # =====================================

    cap.release()
    writer.release()

    # =====================================
    # CONVERT TO WEB-FRIENDLY H264
    # =====================================

    web_video = output_video.replace(
        ".mp4",
        "_web.mp4",
        
    )

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            output_video,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            web_video
        ],  
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    if os.path.exists(web_video):
        os.remove(output_video)
        output_video = web_video

    print("\nProcessing Complete")

    print(
        f"Detected Exercise : {exercise_type}"
    )

    print(
        f"Output Saved : {output_video}"
    )

    return {
        "exercise": exercise_type,
        "output_video": output_video
    }


if __name__ == "__main__":

    result = process_video(
        "input_videos/test.mp4",
        "output_videos/test_output.mp4"
    )

    print(result)
