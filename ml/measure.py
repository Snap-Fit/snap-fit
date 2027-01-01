"""
Snap-Fit measurement engine (POC).

Input : a front photo, a side photo and the person's height in cm.
Output: estimated chest, waist, hip and shoulder in cm.

How it works
1. MediaPipe Pose finds 33 body points and a body outline (segmentation mask)
   in each photo.
2. The person's height in pixels (top of head to feet, from the mask) is
   compared with the real height to get "cm per pixel".
3. At the chest, waist and hip lines, the body WIDTH is read from the front
   photo and the body DEPTH from the side photo.
4. Each circumference is estimated as an ellipse with that width and depth.

Photo rules for good results: fitted clothes, plain background, full body
visible, arms slightly away from the body in the front photo.
"""
import math
import os
import urllib.request

import cv2
import numpy as np

MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_landmarker_full.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")

# MediaPipe landmark numbers we use
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24
L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 13, 14, 15, 16
ARMS = [(L_SHOULDER, L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW, R_WRIST)]

# Where each measurement line sits, as a fraction of the way from the
# shoulder line (0.0) down to the hip-joint line (1.0)
LINE_POSITION = {"shoulder": 0.05, "chest": 0.28, "waist": 0.68, "hip": 1.08}

_detector = None


class MeasurementError(Exception):
    """Raised when a photo cannot be measured (no person, bad pose...)."""


def _get_detector():
    """Load the MediaPipe model once (downloads it on first use)."""
    global _detector
    if _detector is None:
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision
        if not os.path.exists(MODEL_FILE):
            print("Downloading pose model (one time only)...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
        options = vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_FILE),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            output_segmentation_masks=True,
        )
        _detector = vision.PoseLandmarker.create_from_options(options)
    return _detector


def detect(image_bgr):
    """Return (landmarks in pixels as an array of shape (33, 3) with x, y, visibility,
    body mask as a True/False array the size of the image)."""
    import mediapipe as mp
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    result = _get_detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.pose_landmarks or not result.segmentation_masks:
        raise MeasurementError("No person found in the photo.")
    pts = np.array([[lm.x * w, lm.y * h, lm.visibility] for lm in result.pose_landmarks[0]])
    mask = np.squeeze(result.segmentation_masks[0].numpy_view()) > 0.5
    return pts, mask


def _largest_person(mask):
    """Keep only the biggest connected blob of the mask (removes noise)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        raise MeasurementError("Body outline not found.")
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == biggest


def body_height_px(mask):
    rows = np.where(mask.any(axis=1))[0]
    if len(rows) == 0:
        raise MeasurementError("Body outline not found.")
    if rows[0] <= 1 or rows[-1] >= mask.shape[0] - 2:
        raise MeasurementError("Head or feet are cut off. The full body must be in the photo.")
    return rows[-1] - rows[0] + 1


def segment_at(mask, y, x_center):
    """(left, right) pixel columns of the continuous body segment on row y
    that contains x_center. Stops at gaps, so arms held away are not counted."""
    y = int(round(min(max(y, 0), mask.shape[0] - 1)))
    row = mask[y]
    x = int(round(min(max(x_center, 0), len(row) - 1)))
    if not row[x]:
        on = np.where(row)[0]
        if len(on) == 0:
            raise MeasurementError("Body not found on a measurement line.")
        x = int(on[np.argmin(np.abs(on - x))])
    left = x
    while left > 0 and row[left - 1]:
        left -= 1
    right = x
    while right < len(row) - 1 and row[right + 1]:
        right += 1
    return left, right


def width_at(mask, y, x_center):
    left, right = segment_at(mask, y, x_center)
    return right - left + 1


def arm_x_at(pts, arm, y):
    """x of the arm centre line (shoulder-elbow-wrist) at row y, or None."""
    chain = [pts[i] for i in arm]
    for a, b in zip(chain, chain[1:]):
        lo, hi = sorted((a[1], b[1]))
        if lo <= y <= hi and hi > lo:
            t = (y - a[1]) / (b[1] - a[1])
            return a[0] + t * (b[0] - a[0])
    return None


def ellipse_circumference(width, depth):
    """Ramanujan's formula for the perimeter of an ellipse."""
    a, b = width / 2.0, depth / 2.0
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def _lines(pts):
    """y position of each measurement line, and the body's centre x."""
    shoulder_y = (pts[L_SHOULDER, 1] + pts[R_SHOULDER, 1]) / 2
    hip_y = (pts[L_HIP, 1] + pts[R_HIP, 1]) / 2
    torso = hip_y - shoulder_y
    if torso <= 0:
        raise MeasurementError("Pose not recognised. Stand straight facing the camera.")
    centre_x = (pts[L_SHOULDER, 0] + pts[R_SHOULDER, 0] + pts[L_HIP, 0] + pts[R_HIP, 0]) / 4
    return {k: shoulder_y + f * torso for k, f in LINE_POSITION.items()}, centre_x


def measure_view(pts, mask, height_cm, view="front"):
    """Widths in cm at each line for one photo, plus warnings and drawing info."""
    mask = _largest_person(mask)
    cm_per_px = height_cm / body_height_px(mask)
    lines, cx = _lines(pts)
    widths, segments, warnings = {}, {}, []
    for k, y in lines.items():
        left, right = segment_at(mask, y, cx)
        if view == "front" and k != "shoulder":
            # If an arm touches the body, the segment runs over it: cut at the arm.
            for arm in ARMS:
                ax = arm_x_at(pts, arm, y)
                if ax is None:
                    continue
                if ax < cx and left < ax:
                    left = int(ax)
                    warnings.append(f"Arm touching the body at the {k} line")
                elif ax > cx and ax < right:
                    right = int(ax)
                    warnings.append(f"Arm touching the body at the {k} line")
        segments[k] = (int(round(y)), left, right)
        widths[k] = (right - left + 1) * cm_per_px
    return widths, {"segments": segments, "mask": mask, "warnings": warnings}


def draw_debug(image_bgr, info, path):
    """Save a picture showing the body outline and each measurement line."""
    img = image_bgr.copy()
    overlay = img.copy()
    overlay[info["mask"]] = (0, 200, 0)
    img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
    for name, (y, left, right) in info["segments"].items():
        cv2.line(img, (left, y), (right, y), (0, 0, 255), 3)
        cv2.putText(img, name, (right + 8, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imwrite(path, img)


def estimate_from_detections(front, side, height_cm, return_info=False):
    """front / side = (points, mask) from detect(). Returns measurements in cm
    (and a list of warnings in "warnings")."""
    f, f_info = measure_view(*front, height_cm, view="front")
    s, s_info = measure_view(*side, height_cm, view="side")
    out = {"shoulder_cm": round(f["shoulder"], 1)}
    for part in ("chest", "waist", "hip"):
        out[f"{part}_cm"] = round(ellipse_circumference(f[part], s[part]), 1)
    warnings = sorted(set(f_info["warnings"]))
    if warnings:
        warnings.append("Tip: hold your arms slightly away from your body in the front photo")
    if out["waist_cm"] > 1.15 * out["chest_cm"]:
        warnings.append("Waist came out much bigger than chest: check for loose clothes or arms near the waist")
    for part in ("chest", "waist", "hip"):
        if s[part] > 1.1 * f[part]:
            warnings.append(f"Side photo looks deeper than wide at the {part}: stand fully sideways")
            break
    out["warnings"] = warnings
    if return_info:
        return out, f_info, s_info
    return out


def estimate(front_bgr, side_bgr, height_cm, debug_prefix=None):
    """Main entry point: two photos (OpenCV images) + height -> measurements in cm.
    With debug_prefix, also saves <prefix>_front.jpg and <prefix>_side.jpg."""
    if not 100 <= height_cm <= 220:
        raise MeasurementError("Height must be between 100 and 220 cm.")
    out, f_info, s_info = estimate_from_detections(detect(front_bgr), detect(side_bgr),
                                                   height_cm, return_info=True)
    if debug_prefix:
        draw_debug(front_bgr, f_info, f"{debug_prefix}_front.jpg")
        draw_debug(side_bgr, s_info, f"{debug_prefix}_side.jpg")
    return out


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if a != "--debug"]
    if len(args) != 3:
        print("Usage: python -m ml.measure front.jpg side.jpg HEIGHT_CM [--debug]")
        sys.exit(1)
    front_img, side_img = cv2.imread(args[0]), cv2.imread(args[1])
    if front_img is None or side_img is None:
        print("Could not read one of the photos.")
        sys.exit(1)
    try:
        result = estimate(front_img, side_img, float(args[2]),
                          debug_prefix="debug" if "--debug" in sys.argv else None)
    except MeasurementError as e:
        print("Error:", e)
        sys.exit(1)
    for k, v in result.items():
        if k != "warnings":
            print(f"{k:12s} {v:6.1f}")
    for w in result["warnings"]:
        print("Warning:", w)
    if "--debug" in sys.argv:
        print("Saved debug_front.jpg and debug_side.jpg")
