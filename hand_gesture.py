import collections
import math
import time

import cv2
import mediapipe as mp
import numpy as np

# -----------------------------
# MediaPipe setup
# -----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# For smoother labels
PredBuffer = collections.deque(maxlen=7)  # majority vote over last 7 frames


# -----------------------------
# Geometry helpers
# -----------------------------
def angle_deg(a, b, c):
    """
    Return the angle ABC (in degrees) where a, b, c are (x, y) points.
    Angle at vertex b between vectors BA and BC.
    """
    ab = (a[0] - b[0], a[1] - b[1])
    cb = (c[0] - b[0], c[1] - b[1])
    dot = ab[0] * cb[0] + ab[1] * cb[1]
    norm_ab = math.hypot(ab[0], ab[1]) + 1e-6
    norm_cb = math.hypot(cb[0], cb[1]) + 1e-6
    cosang = dot / (norm_ab * norm_cb)
    cosang = max(-1.0, min(1.0, cosang))
    ang = math.degrees(math.acos(cosang))
    return ang


def lm_to_xy(landmark, w, h):
    """Convert a normalized landmark to pixel coords."""
    return int(landmark.x * w), int(landmark.y * h)


# -----------------------------
# Finger state estimation
# -----------------------------
def finger_extended(landmarks, w, h):
    """
    Determine which fingers are extended using joint angles.
    Returns dict: {'thumb': bool, 'index': bool, 'middle': bool, 'ring': bool, 'pinky': bool}
    Uses angles at key joints; if straight (angle > threshold), mark extended.
    """
    pts = [(int(p.x * w), int(p.y * h)) for p in landmarks]

    # MediaPipe indices:
    # thumb: 1(cmc), 2(mcp), 3(ip), 4(tip)
    # index: 5(mcp), 6(pip), 7(dip), 8(tip)
    # middle: 9,10,11,12
    # ring: 13,14,15,16
    # pinky: 17,18,19,20

    # Thresholds: if the joint (at PIP for fingers, MCP for thumb) is "straight"
    STRAIGHT = 160  # degrees

    # Thumb: angle at MCP (2-3-4)
    thumb_ang = angle_deg(pts[3], pts[2], pts[4])
    thumb = thumb_ang > STRAIGHT

    # Others: angle at PIP (6: index, 10: middle, 14: ring, 18: pinky)
    idx_ang = angle_deg(pts[7], pts[6], pts[8])
    mid_ang = angle_deg(pts[11], pts[10], pts[12])
    rng_ang = angle_deg(pts[15], pts[14], pts[16])
    pky_ang = angle_deg(pts[19], pts[18], pts[20])

    index = idx_ang > STRAIGHT
    middle = mid_ang > STRAIGHT
    ring = rng_ang > STRAIGHT
    pinky = pky_ang > STRAIGHT

    return {
        "thumb": thumb,
        "index": index,
        "middle": middle,
        "ring": ring,
        "pinky": pinky,
    }


# -----------------------------
# Gesture classification
# -----------------------------
def classify_gesture(landmarks, handedness_label, w, h):
    """
    Rule-based gestures:
      - FIST:       all fingers folded
      - OPEN_PALM:  4+ fingers extended
      - PEACE:      index + middle extended, ring + pinky folded (thumb any)
      - THUMBS_UP:  thumb extended, others folded
    Returns a string label.
    """
    states = finger_extended(landmarks, w, h)

    num_ext = sum(states.values())

    # Fist
    if num_ext == 0:
        return "FIST"

    # Open palm (at least 4 fingers extended)
    if num_ext >= 4:
        return "OPEN_PALM"

    # Peace / V sign: index + middle extended, ring + pinky folded (thumb don't care)
    if states["index"] and states["middle"] and (not states["ring"]) and (not states["pinky"]):
        return "PEACE"

    # Thumbs up: thumb extended, others folded
    if states["thumb"] and (not states["index"]) and (not states["middle"]) and (not states["ring"]) and (not states["pinky"]):
        return "THUMBS_UP"

    return "UNKNOWN"


# -----------------------------
# Main app
# -----------------------------
def main():
    # Try default camera index 0; change to 1/2 if needed.
    cap = cv2.VideoCapture(0)
    # Increase resolution if desired
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    # MediaPipe Hands
    # static_image_mode=False: better for real-time stream
    # max_num_hands=1 (increase to 2 if needed)
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:

        last_save_time = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed. Try a different index or check permissions.")
                break

            h, w = frame.shape[:2]

            # MediaPipe expects RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            label_to_draw = None

            if results.multi_hand_landmarks:
                for hand_lms, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
                    # Draw landmarks
                    mp_draw.draw_landmarks(
                        frame,
                        hand_lms,
                        mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )

                    # Classify gesture
                    handedness_label = handed.classification[0].label  # 'Left' or 'Right'
                    gesture = classify_gesture(hand_lms.landmark, handedness_label, w, h)

                    PredBuffer.append(gesture)
                    # Majority vote
                    label_to_draw = collections.Counter(PredBuffer).most_common(1)[0][0]

            # HUD
            cv2.rectangle(frame, (0, 0), (w, 40), (0, 0, 0), -1)
            text = f"Gesture: {label_to_draw or '---'}   (Q: quit, S: save)"
            cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow("Hand Gesture Recognition", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('s'):
                now = time.time()
                if now - last_save_time > 0.5:  # avoid spamming
                    fname = f"frame_{int(now)}.png"
                    cv2.imwrite(fname, frame)
                    print(f"Saved {fname}")
                    last_save_time = now

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()