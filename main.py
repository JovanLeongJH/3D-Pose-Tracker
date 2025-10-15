import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from mediapipe.framework.formats import landmark_pb2

# Drawing helpers
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Open video (replace with 0 for webcam)
cap = cv2.VideoCapture(0)

# Create a PoseLandmarker object.
base_options = mp.tasks.BaseOptions(model_asset_path='pose_landmarker_lite.task')
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=True
)
detector = vision.PoseLandmarker.create_from_options(options)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to mediapipe image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

    # Detect pose landmarks from the input image
    detection_result = detector.detect(mp_image)

    # Draw landmarks + connections
    if detection_result.pose_landmarks:
        for pose_landmarks in detection_result.pose_landmarks:
            # Convert to NormalizedLandmarkList for drawing
            landmark_list = landmark_pb2.NormalizedLandmarkList()
            landmark_list.landmark.extend([
                landmark_pb2.NormalizedLandmark(
                    x=lm.x, y=lm.y, z=lm.z, visibility=lm.visibility
                ) for lm in pose_landmarks
            ])

            mp_drawing.draw_landmarks(
                frame, 
                landmark_list, 
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(0,0,255), thickness=2, circle_radius=2)
            )

    # Show annotated frame
    cv2.imshow("Pose Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
