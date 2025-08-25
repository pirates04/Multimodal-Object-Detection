from ultralytics import YOLO
import cv2
import numpy as np

class ObjectDetector:
    def __init__(self, model_name: str = "yolov8n.pt", device: str = "cpu"):
        self.model = YOLO(model_name)
        self.device = device

    def detect_objects(self, image: np.ndarray, conf: float = 0.5):
        results = self.model.predict(source=image, conf=conf, device=self.device, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf_score = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                label = self.model.names[cls_id]
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": conf_score,
                    "label": label
                })
        return detections

    def draw_detections(self, image: np.ndarray, detections: list):
        annotated_img = image.copy()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = f"{det['label']} ({det['confidence']:.2f})"
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return annotated_img


if __name__ == "__main__":
    detector = ObjectDetector(model_name="yolov8n.pt", device="cpu")
    img = cv2.imread("sample.jpg")
    detections = detector.detect_objects(img)
    print("Detections:", detections)
    annotated = detector.draw_detections(img, detections)
    cv2.imshow("YOLOv8 Detections", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
