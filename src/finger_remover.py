import cv2
import numpy as np


LOWER_SKIN_HSV = np.array([0, 45, 70], dtype=np.uint8)
UPPER_SKIN_HSV = np.array([25, 255, 255], dtype=np.uint8)
LOWER_SKIN_YCRCB = np.array([0, 133, 77], dtype=np.uint8)
UPPER_SKIN_YCRCB = np.array([255, 173, 127], dtype=np.uint8)
MORPH_KERNEL_SIZE = (5, 5)
MIN_SKIN_BLOB_AREA = 100
INPAINT_RADIUS = 3


class FingerRemover:
    def _filter_small_components(self, mask: np.ndarray) -> np.ndarray:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        filtered = np.zeros_like(mask)
        for label_idx in range(1, num_labels):
            if stats[label_idx, cv2.CC_STAT_AREA] >= MIN_SKIN_BLOB_AREA:
                filtered[labels == label_idx] = 255
        return filtered

    def detect_skin_mask(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) != 3:
            return np.zeros(image.shape[:2], dtype=np.uint8)

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

        hsv_mask = cv2.inRange(hsv, LOWER_SKIN_HSV, UPPER_SKIN_HSV)
        ycrcb_mask = cv2.inRange(ycrcb, LOWER_SKIN_YCRCB, UPPER_SKIN_YCRCB)
        mask = cv2.bitwise_and(hsv_mask, ycrcb_mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_KERNEL_SIZE)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = self._filter_small_components(mask)
        if cv2.countNonZero(mask) == 0:
            return mask
        mask = cv2.dilate(mask, kernel, iterations=2)
        return mask

    def remove_fingers(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) != 3:
            return image.copy()

        mask = self.detect_skin_mask(image)
        if cv2.countNonZero(mask) == 0:
            return image.copy()

        cleaned = cv2.inpaint(image, mask, INPAINT_RADIUS, cv2.INPAINT_TELEA)
        return cleaned
