import cv2
import time

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

if not cap.isOpened():
    raise RuntimeError("MSMF camera opening failed")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

print("Requested: 1280x720 @ 30 FPS")
print("Actual:", cap.get(cv2.CAP_PROP_FRAME_WIDTH),
      "x", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("Reported FPS:", cap.get(cv2.CAP_PROP_FPS))

cv2.namedWindow("KAGE - MSMF 720p", cv2.WINDOW_NORMAL)

start = time.perf_counter()
frames = 0

try:
    while True:
        ok, frame = cap.read()

        if not ok or frame is None:
            print("Frame read failed")
            continue

        frames += 1
        cv2.imshow("KAGE - MSMF 720p", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        if time.perf_counter() - start >= 5:
            elapsed = time.perf_counter() - start
            print("FPS:", round(frames / elapsed, 2))
            frames = 0
            start = time.perf_counter()
finally:
    cap.release()
    cv2.destroyAllWindows()
