import cv2
import time

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera using MSMF")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Camera opened with MSMF")
print("Press Q to quit")

cv2.namedWindow("KAGE - MSMF Camera", cv2.WINDOW_NORMAL)

frames = 0
start = time.perf_counter()

try:
    while True:
        ok, frame = cap.read()

        if not ok or frame is None:
            print("Frame read failed")
            continue

        frames += 1

        cv2.putText(
            frame,
            "MSMF CAMERA TEST",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("KAGE - MSMF Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        if time.perf_counter() - start >= 5:
            print("Frames:", frames)
            print("FPS:", round(frames / (time.perf_counter() - start), 2))
            start = time.perf_counter()
            frames = 0

finally:
    cap.release()
    cv2.destroyAllWindows()
