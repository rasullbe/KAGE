import cv2
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEBUG_DIR = ROOT / "debug"
DEBUG_DIR.mkdir(exist_ok=True)

BACKENDS = [
    ("DSHOW", cv2.CAP_DSHOW),
    ("MSMF", cv2.CAP_MSMF),
    ("ANY", cv2.CAP_ANY),
]

for name, backend in BACKENDS:
    print(f"\n{'=' * 45}")
    print(f"TESTING: {name}")
    print(f"{'=' * 45}")

    cap = cv2.VideoCapture(0, backend)

    if not cap.isOpened():
        print(f"{name}: FAILED TO OPEN")
        cap.release()
        continue

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("Backend:", name)
    print("Width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    print("Height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print("FPS:", cap.get(cv2.CAP_PROP_FPS))
    print("FOURCC:", int(cap.get(cv2.CAP_PROP_FOURCC)))

    window = f"KAGE CAMERA TEST - {name}"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    start = time.perf_counter()
    frames = 0
    saved = False

    while time.perf_counter() - start < 8:
        success, frame = cap.read()

        if not success or frame is None:
            print("FRAME READ FAILED")
            continue

        frames += 1

        if not saved and frames >= 30:
            path = DEBUG_DIR / f"camera_{name.lower()}.png"
            cv2.imwrite(str(path), frame)
            print("Saved:", path)
            saved = True

        cv2.putText(
            frame,
            f"{name} | Frame: {frames}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        cv2.imshow(window, frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    elapsed = time.perf_counter() - start
    print(f"Frames: {frames}")
    print(f"Average FPS: {frames / elapsed:.1f}")

    cap.release()
    cv2.destroyWindow(window)

cv2.destroyAllWindows()
print("\nCAMERA BACKEND TEST COMPLETE")
