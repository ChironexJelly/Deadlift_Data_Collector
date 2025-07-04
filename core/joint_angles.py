import math
from typing import Dict, Tuple, List
import cv2

def calculate_angle(a: Tuple[float, float],
                    b: Tuple[float, float],
                    c: Tuple[float, float]) -> float:
    """Calculates angle at point b formed by points a-b-c"""
    try:
        ba = (a[0] - b[0], a[1] - b[1])
        bc = (c[0] - b[0], c[1] - b[1])

        cosine_angle = (ba[0] * bc[0] + ba[1] * bc[1]) / (
            math.sqrt(ba[0]**2 + ba[1]**2) * math.sqrt(bc[0]**2 + bc[1]**2)
        )
        angle = math.acos(max(-1, min(1, cosine_angle)))
        return math.degrees(angle)
    except:
        return None

def get_joint_angles(landmarks: List, frame_shape: Tuple[int, int, int], frame=None) -> Dict[str, float]:
    """
    Calculates joint angles from MediaPipe landmarks.
    Returns a dictionary of joint_name: angle.
    """
    h, w, _ = frame_shape
    lm = landmarks

    def get_point(i):
        return int(lm[i].x * w), int(lm[i].y * h)

    angles = {}

    # Right knee (hip-knee-ankle)
    if all(lm[i].visibility > 0.3 for i in [24, 26, 28]):
        angles["right_knee"] = calculate_angle(get_point(24), get_point(26), get_point(28))

    # Left knee
    if all(lm[i].visibility > 0.3 for i in [23, 25, 27]):
        angles["left_knee"] = calculate_angle(get_point(23), get_point(25), get_point(27))

    # Right hip (shoulder-hip-knee)
    if all(lm[i].visibility > 0.3 for i in [12, 24, 26]):
        angles["right_hip"] = calculate_angle(get_point(12), get_point(24), get_point(26))

    # Left hip
    if all(lm[i].visibility > 0.3 for i in [11, 23, 25]):
        angles["left_hip"] = calculate_angle(get_point(11), get_point(23), get_point(25))

    # Spine / Torso lean (shoulder-hip-ankle)
    if all(lm[i].visibility > 0.3 for i in [12, 24, 28]):
        angles["torso_right"] = calculate_angle(get_point(12), get_point(24), get_point(28))

    # Optional: overlay debug
    if frame is not None:
        y = 30
        for joint, val in angles.items():
            if val is not None:
                cv2.putText(frame, f"{joint}: {val:.1f}", (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                y += 20

    return angles
