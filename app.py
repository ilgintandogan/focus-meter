import cv2
import mediapipe as mp
import time
import math

mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE = [33, 160, 158, 133, 153, 144]
NOSE_TIP = 1

def eye_aspect_ratio(landmarks, eye_indices, w, h):
    p = []
    for idx in eye_indices:
        lm = landmarks[idx]
        p.append((int(lm.x * w), int(lm.y * h)))

    vertical1 = math.dist(p[1], p[5])
    vertical2 = math.dist(p[2], p[4])
    horizontal = math.dist(p[0], p[3])

    return (vertical1 + vertical2) / (2.0 * horizontal)

def draw_focus_bar(frame, focus, x=20, y=200, w=300, h=20):
    pct = focus / 100.0
    filled = int(w * pct)

    if focus > 70:
        color = (0, 255, 0)
    elif focus > 40:
        color = (0, 255, 255)
    else:
        color = (0, 0, 255)

    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)
    cv2.rectangle(frame, (x, y), (x + filled, y + h), color, -1)

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
    	cap = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        raise RuntimeError("Kamera açılamadı")

    focus_score = 100.0
    last_update = time.time()
    low_focus_time = 0

    EYE_THRESHOLD = 0.23
    CENTER_TOLERANCE = 0.08

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        while True:
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            h, w, _ = frame.shape
            now = time.time()
            dt = now - last_update
            last_update = now

            face_detected = False
            eyes_open = False
            looking_center = False

            if results.multi_face_landmarks:
                face_detected = True
                face_landmarks = results.multi_face_landmarks[0]

                ear = eye_aspect_ratio(face_landmarks.landmark, LEFT_EYE, w, h)
                eyes_open = ear >= EYE_THRESHOLD

                nose = face_landmarks.landmark[NOSE_TIP]
                looking_center = abs(nose.x - 0.5) < CENTER_TOLERANCE

            if not face_detected:
                focus_score -= 2.0 * dt
            elif not eyes_open:
                focus_score -= 1.0 * dt
            elif not looking_center:
                focus_score -= 1.5 * dt
            else:
                focus_score += 0.5 * dt

            focus_score = max(0, min(100, focus_score))

            if focus_score < 35:
                low_focus_time += dt
            else:
                low_focus_time = 0

            if focus_score > 70:
                status = "FOCUSED"
                color = (0, 255, 0)
            elif focus_score > 40:
                status = "DISTRACTED"
                color = (0, 255, 255)
            else:
                status = "UNFOCUSED"
                color = (0, 0, 255)

            cv2.putText(frame, f"Focus: {int(focus_score)}%", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(frame, f"Status: {status}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

            if face_detected:
                eye_text = "EYES OPEN" if eyes_open else "EYES CLOSED"
                look_text = "LOOKING CENTER" if looking_center else "LOOKING AWAY"
            else:
                eye_text = "NO FACE"
                look_text = "NO FACE"

            cv2.putText(frame, eye_text, (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, look_text, (20, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0) if looking_center else (0, 0, 255), 2)

            draw_focus_bar(frame, focus_score)

            if low_focus_time > 5:
                cv2.putText(frame, "⚠️ FOCUS LOST - TAKE A BREAK",
                            (40, h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                            (0, 0, 255), 3)

            cv2.putText(frame, "Press Q to quit", (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("Focus Meter - FINAL", frame)

            if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

