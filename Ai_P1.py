import cv2
import time
import os
from datetime import datetime
from ultralytics import YOLO

class VisionAssistant:
    def __init__(self):
        print("Initializing Vision Assistant...")

        os.makedirs("screenshots", exist_ok=True)

        # Load YOLOv8 Nano model
        self.model = YOLO("yolov8n.pt")

        # Webcam
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not self.cap.isOpened():
            raise Exception("Could not open webcam")

        self.fps = 0
        self.prev_time = time.time()

        self.object_counts = {}

    def run(self):
        while True:
            ret, frame = self.cap.read()

            if not ret:
                break

            # YOLO Inference
            results = self.model(
                frame,
                imgsz=640,
                conf=0.5,
                verbose=False
            )

            annotated_frame = frame.copy()
            self.object_counts.clear()

            for result in results:
                boxes = result.boxes

                for box in boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])

                    class_name = self.model.names[cls_id]
                    self.object_counts[class_name] = (
                        self.object_counts.get(class_name, 0) + 1
                    )

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    cv2.rectangle(
                        annotated_frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2,
                    )

                    label = f"{class_name} {conf:.2f}"

                    cv2.putText(
                        annotated_frame,
                        label,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2,
                    )

            # FPS Calculation
            current_time = time.time()
            self.fps = 1 / (current_time - self.prev_time)
            self.prev_time = current_time

            # HUD
            cv2.putText(
                annotated_frame,
                f"FPS: {int(self.fps)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )

            cv2.putText(
                annotated_frame,
                f"Objects: {sum(self.object_counts.values())}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            y_pos = 90
            for name, count in self.object_counts.items():
                cv2.putText(
                    annotated_frame,
                    f"{name}: {count}",
                    (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )
                y_pos += 25

            cv2.imshow("AI Vision Assistant", annotated_frame)

            key = cv2.waitKey(1) & 0xFF

            # Quit
            if key == ord("q"):
                break

            # Screenshot
            elif key == ord("s"):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"screenshots/{timestamp}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"Saved {filename}")

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    assistant = VisionAssistant()
    assistant.run()

