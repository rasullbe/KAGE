import cv2
import time

print("OpenCV:", cv2.__version__)
print("MSMF backend:", cv2.videoio_registry.getBackendName(cv2.CAP_MSMF))

cap = cv2.VideoCapture()
print("Opening MSMF...")

opened = cap.open(0, cv2.CAP_MSMF)

print("Opened:", opened)

if opened:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    start = time.perf_counter()
    count = 0

    while time.perf_counter() - start < 5:
        ok, frame = cap.read()
        if ok and frame is not None:
            count += 1

    elapsed = time.perf_counter() - start
    print("Frames:", count)
    print("FPS:", round(count / elapsed, 2))

cap.release()
print("Finished")
