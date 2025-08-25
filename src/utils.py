import os
import cv2
from typing import List, Tuple

def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path)

def save_image(image, path: str):
    cv2.imwrite(path, image)

def draw_boxes(image, boxes: List[Tuple[int, int, int, int]], labels: List[str]):
    for (x1, y1, x2, y2), label in zip(boxes, labels):
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return image
