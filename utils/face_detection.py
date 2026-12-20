import numpy as np
import mediapipe as mp
import cv2
from PIL import Image, ImageOps

_mp_face_detection = mp.solutions.face_detection


def detect_faces(image):
    """image: PIL Image. Returns (annotated PIL image, cropped face PIL image or None)."""
    # Normalise: fix phone rotation, force 3-channel RGB (mediapipe needs RGB)
    image = ImageOps.exif_transpose(image).convert("RGB")
    image_np = np.array(image, dtype=np.uint8)
    h, w, _ = image_np.shape

    face = None

    with _mp_face_detection.FaceDetection(
        model_selection=0, min_detection_confidence=0.5
    ) as face_detector:
        results = face_detector.process(image_np)

    if results.detections:
        # use the most confident detection only
        detection = max(results.detections, key=lambda d: d.score[0])
        bbox = detection.location_data.relative_bounding_box

        x1 = int(bbox.xmin * w)
        y1 = int(bbox.ymin * h)
        x2 = x1 + int(bbox.width * w)
        y2 = y1 + int(bbox.height * h)

        # clamp inside the image so crop is never empty or negative
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 > x1 and y2 > y1:
            # crop BEFORE drawing, so the rectangle is not inside the face crop
            face = np.ascontiguousarray(image_np[y1:y2, x1:x2])
            cv2.rectangle(image_np, (x1, y1), (x2, y2), (0, 255, 0), 2)

    processed = Image.fromarray(image_np)
    cropped = Image.fromarray(face) if face is not None else None
    return processed, cropped