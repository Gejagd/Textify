import cv2
import numpy as np
from document_detector import DocumentDetector, WARP_PERSPECTIVE
from finger_remover import FingerRemover


GAUSSIAN_KERNEL_SIZE = (3, 3)
GAUSSIAN_SIGMA = 0
BG_DILATE_KERNEL_SIZE = (21, 21)
BG_BLUR_KERNEL_SIZE = (31, 31)
SHARPEN_SIGMA = 1.2
SHARPEN_ALPHA = 1.5
SHARPEN_BETA = -0.5
ADAPTIVE_BLOCK_SIZE = 31
ADAPTIVE_C_CONSTANT = 12
MEDIAN_BLUR_SIZE = 3
UPSCALE_MIN_DIM = 180
UPSCALE_MAX_DIM = 1200
UPSCALE_FACTOR = 2.0
MAGIC_WHITE_CLIP = 220.0
MAGIC_MAX_BLACK_CLIP = 110.0
MAGIC_BLACK_OFFSET = 20.0
MAGIC_GAMMA = 1.4
BINARIZE_ADAPTIVE = "adaptive"
BINARIZE_OTSU = "otsu"
BINARIZE_MAGIC = "magic"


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

    def upscale_if_small(self, gray: np.ndarray) -> np.ndarray:
        height, width = gray.shape[:2]
        if min(height, width) >= UPSCALE_MIN_DIM and max(height, width) < UPSCALE_MAX_DIM:
            return cv2.resize(
                gray,
                None,
                fx=UPSCALE_FACTOR,
                fy=UPSCALE_FACTOR,
                interpolation=cv2.INTER_LANCZOS4
            )
        return gray

    def normalize_illumination(self, gray: np.ndarray) -> np.ndarray:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, BG_DILATE_KERNEL_SIZE)
        bg = cv2.dilate(gray, kernel)
        bg = cv2.GaussianBlur(bg, BG_BLUR_KERNEL_SIZE, 0)
        bg = np.maximum(bg, 1).astype(np.uint8)
        return cv2.divide(gray, bg, scale=255)

    def enhance_sharpen(self, gray: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(gray, (0, 0), SHARPEN_SIGMA)
        return cv2.addWeighted(gray, SHARPEN_ALPHA, blurred, SHARPEN_BETA, 0)

    def denoise(self, gray: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(gray, GAUSSIAN_KERNEL_SIZE, GAUSSIAN_SIGMA)

    def binarize_adaptive(self, gray: np.ndarray) -> np.ndarray:
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            ADAPTIVE_BLOCK_SIZE,
            ADAPTIVE_C_CONSTANT
        )

    def binarize_otsu(self, gray: np.ndarray) -> np.ndarray:
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return bw

    def binarize_magic(self, gray: np.ndarray) -> np.ndarray:
        low_pct = float(np.percentile(gray, 5))
        black_clip = min(MAGIC_MAX_BLACK_CLIP, low_pct + MAGIC_BLACK_OFFSET)
        span = max(MAGIC_WHITE_CLIP - black_clip, 1.0)
        scaled = (gray.astype(np.float32) - black_clip) / span
        clipped = np.clip(scaled, 0.0, 1.0)
        curved = np.power(clipped, MAGIC_GAMMA)
        return (curved * 255.0).astype(np.uint8)

    def binarize(self, gray: np.ndarray, mode: str = BINARIZE_ADAPTIVE) -> np.ndarray:
        if mode == BINARIZE_OTSU:
            return self.binarize_otsu(gray)
        if mode == BINARIZE_MAGIC:
            return self.binarize_magic(gray)
        return self.binarize_adaptive(gray)

    def clean_noise(self, binary: np.ndarray) -> np.ndarray:
        return cv2.medianBlur(binary, MEDIAN_BLUR_SIZE)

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
        upscaled = self.upscale_if_small(gray)
        normalized = self.normalize_illumination(upscaled)
        sharpened = self.enhance_sharpen(normalized)
        return self.binarize(sharpened, mode=binarize_mode)
