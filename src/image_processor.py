import cv2
import numpy as np
from document_detector import DocumentDetector, WARP_PERSPECTIVE
from finger_remover import FingerRemover


GAUSSIAN_KERNEL_SIZE = (5, 5)
GAUSSIAN_SIGMA = 0
ADAPTIVE_BLOCK_SIZE = 11
ADAPTIVE_C_CONSTANT = 2
MORPH_KERNEL_SIZE = (3, 3)
MORPH_ITERATIONS = 1
BINARIZE_ADAPTIVE = "adaptive"
BINARIZE_OTSU = "otsu"


class ImageProcessor:
    def __init__(self):
        self._detector = DocumentDetector()
        self._finger_remover = FingerRemover()

    def crop_document(
        self,
        image: np.ndarray,
        pts: np.ndarray | None = None,
        warp_mode: str = WARP_PERSPECTIVE
    ) -> np.ndarray:
        target_pts = pts if pts is not None else self._detector.find_document_contour(image)
        if target_pts is None:
            return image.copy()
        return self._detector.warp(image, target_pts, mode=warp_mode)

    def remove_fingers(self, image: np.ndarray) -> np.ndarray:
        return self._finger_remover.remove_fingers(image)

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            return image.copy()
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def denoise(self, gray: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(gray, GAUSSIAN_KERNEL_SIZE, GAUSSIAN_SIGMA)

    def binarize_adaptive(self, blurred: np.ndarray) -> np.ndarray:
        return cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            ADAPTIVE_BLOCK_SIZE,
            ADAPTIVE_C_CONSTANT
        )

    def binarize_otsu(self, blurred: np.ndarray) -> np.ndarray:
        _, bw = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return bw

    def binarize(self, blurred: np.ndarray, mode: str = BINARIZE_ADAPTIVE) -> np.ndarray:
        if mode == BINARIZE_OTSU:
            return self.binarize_otsu(blurred)
        return self.binarize_adaptive(blurred)

    def clean_noise(self, binary: np.ndarray) -> np.ndarray:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, MORPH_KERNEL_SIZE
        )
        opened = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, kernel, iterations=MORPH_ITERATIONS
        )
        return opened

    def process(
        self,
        image: np.ndarray,
        pts: np.ndarray | None = None,
        warp_mode: str = WARP_PERSPECTIVE,
        binarize_mode: str = BINARIZE_ADAPTIVE
    ) -> np.ndarray:
        cropped = self.crop_document(image, pts=pts, warp_mode=warp_mode)
        finger_cleaned = self.remove_fingers(cropped)
        gray = self.to_grayscale(finger_cleaned)
        blurred = self.denoise(gray)
        binary = self.binarize(blurred, mode=binarize_mode)
        result = self.clean_noise(binary)
        return result
