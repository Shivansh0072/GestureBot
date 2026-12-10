
import cv2
import mediapipe as mp
import csv
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parents[1]
IMAGE_DIR = BASE_DIR / "data" / "images"
LANDMARK_DIR = BASE_DIR / "data" / "landmarks"

GESTURES = {
    "1": "open_palm",
    "2": "fist",
    "3": "peace",
    "4": "thumbs_up",
    "5": "point"
}

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not access webcam")

selected_gesture = None
session_samples = []

def get_next_id(gesture):
    folder = IMAGE_DIR / gesture
    folder.mkdir(parents=True, exist_ok=True)

    existing = list(folder.glob("sample_*.jpg"))
    numbers = []

    for file in existing:
        try:
            numbers.append(int(file.stem.split("_")[1]))
        except (IndexError, ValueError):
            pass

    return max(numbers, default=0) + 1


def save_sample(frame, landmarks, gesture):
    sample_id = get_next_id(gesture)

    image_folder = IMAGE_DIR / gesture
    image_folder.mkdir(parents=True, exist_ok=True)

    csv_folder = LANDMARK_DIR
    csv_folder.mkdir(parents=True, exist_ok=True)

    image_path = image_folder / f"sample_{sample_id:04d}.jpg"
    csv_path = csv_folder / f"{gesture}.csv"

    # Get hand bounding box
    height, width, _ = frame.shape

    xs = [int(point.x * width) for point in landmarks.landmark]
    ys = [int(point.y * height) for point in landmarks.landmark]

    padding = 30

    x1 = max(0, min(xs) - padding)
    y1 = max(0, min(ys) - padding)
    x2 = min(width, max(xs) + padding)
    y2 = min(height, max(ys) + padding)

    hand_crop = frame[y1:y2, x1:x2]

    if hand_crop.size == 0:
        print("Could not crop hand. Try again.")
        return

    cv2.imwrite(str(image_path), hand_crop)

    # Store all 21 landmark coordinates
    coordinates = []

    for point in landmarks.landmark:
        coordinates.extend([point.x, point.y, point.z])

    file_exists = csv_path.exists() and csv_path.stat().st_size > 0

    with open(csv_path, "a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            header = ["sample_id"]
            for i in range(21):
                header.extend([f"x{i}", f"y{i}", f"z{i}"])
            writer.writerow(header)

        writer.writerow([sample_id] + coordinates)

    session_samples.append((image_path, csv_path, sample_id))

    print(f"Saved {gesture} sample #{sample_id}")


def undo_last_sample():
    if not session_samples:
        print("No sample to undo in this session.")
        return

    image_path, csv_path, sample_id = session_samples.pop()

    if image_path.exists():
        image_path.unlink()

    if csv_path.exists():
        with open(csv_path, "r", newline="") as file:
            rows = list(csv.reader(file))

        rows = [
            row for row in rows
            if not (row and row[0] == str(sample_id))
        ]

        with open(csv_path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerows(rows)

    print(f"Removed sample #{sample_id}")


print("\nGESTUREBOT DATA COLLECTOR")
print("-------------------------")
print("1 - Open Palm")
print("2 - Fist")
print("3 - Peace")
print("4 - Thumbs Up")
print("5 - Point")
print("C - Capture sample")
print("U - Undo last capture")
print("Q - Quit")

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("Could not read webcam frame.")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)
        hand_landmarks = None

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

        status = selected_gesture or "Select a gesture (1-5)"

        cv2.putText(
            frame,
            f"Gesture: {status}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "C: Capture | U: Undo | Q: Quit",
            (15, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        cv2.imshow("GestureBot Dataset Collector", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key in [ord(str(i)) for i in range(1, 6)]:
            selected_gesture = GESTURES[chr(key)]
            print("Selected:", selected_gesture)

        elif key == ord("c"):
            if selected_gesture is None:
                print("Select a gesture first!")
            elif hand_landmarks is None:
                print("No hand detected!")
            else:
                save_sample(frame, hand_landmarks, selected_gesture)

        elif key == ord("u"):
            undo_last_sample()

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
    print("Dataset collection closed.")
