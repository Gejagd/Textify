import cv2
import numpy as np
from document_detector import DocumentDetector, WARP_PERSPECTIVE, WARP_AFFINE
from image_processor import ImageProcessor, BINARIZE_ADAPTIVE, BINARIZE_OTSU, BINARIZE_MAGIC


WINDOW_SOURCE = "Textify Adjuster - Drag Corners"
WINDOW_WARPED = "Hasil Scan"
WINDOW_BINARY = "Hasil Hitam-Putih"
MAX_DISPLAY_DIM = 850.0
DRAG_RADIUS = 20.0
POINT_RADIUS = 8
POINT_COLOR_ACTIVE = (0, 0, 255)
POINT_COLOR_INACTIVE = (128, 128, 128)
LINE_COLOR = (0, 255, 0)
TEXT_COLOR = (0, 255, 0)
KEY_ENTER = 13
KEY_ESC = 27
KEY_SAVE_LOWER = ord("s")
KEY_SAVE_UPPER = ord("S")
KEY_MODE_LOWER = ord("m")
KEY_MODE_UPPER = ord("M")
KEY_THRESH_LOWER = ord("t")
KEY_THRESH_UPPER = ord("T")
AFFINE_POINT_LIMIT = 3
PERSPECTIVE_POINT_LIMIT = 4
BINARIZE_CYCLE = (BINARIZE_MAGIC, BINARIZE_ADAPTIVE, BINARIZE_OTSU)


class CornerAdjuster:
    def __init__(self, detector: DocumentDetector | None = None, processor: ImageProcessor | None = None):
        self._detector = detector if detector is not None else DocumentDetector()
        self._processor = processor if processor is not None else ImageProcessor()

    def init_points(self, image: np.ndarray, initial_pts: np.ndarray | None = None) -> np.ndarray:
        if initial_pts is not None:
            return self._detector.order_points(initial_pts.astype(np.float32))
        detected = self._detector.find_document_contour(image)
        if detected is not None:
            return detected
        return self._detector.default_corners(image)

    def compute_display_scale(self, image: np.ndarray) -> float:
        height, width = image.shape[:2]
        largest = float(max(height, width))
        if largest <= MAX_DISPLAY_DIM:
            return 1.0
        return MAX_DISPLAY_DIM / largest

    def resize_for_display(self, image: np.ndarray, scale: float | None = None) -> np.ndarray:
        factor = scale if scale is not None else self.compute_display_scale(image)
        if factor >= 1.0:
            return image
        return cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)

    def find_nearest_point(self, pts: np.ndarray, x: int, y: int, n_points: int) -> int | None:
        distances = np.linalg.norm(pts - np.array([x, y], dtype=np.float32), axis=1)
        idx = int(np.argmin(distances))
        if distances[idx] < DRAG_RADIUS and idx < n_points:
            return idx
        return None

    def clamp_point(self, image: np.ndarray, x: float, y: float) -> tuple[float, float]:
        height, width = image.shape[:2]
        clamped_x = float(max(0.0, min(x, float(width - 1))))
        clamped_y = float(max(0.0, min(y, float(height - 1))))
        return clamped_x, clamped_y

    def toggle_warp_mode(self, current: str) -> str:
        if current == WARP_PERSPECTIVE:
            return WARP_AFFINE
        return WARP_PERSPECTIVE

    def toggle_binarize_mode(self, current: str) -> str:
        if current in BINARIZE_CYCLE:
            idx = BINARIZE_CYCLE.index(current)
            return BINARIZE_CYCLE[(idx + 1) % len(BINARIZE_CYCLE)]
        return BINARIZE_CYCLE[0]

    def draw_overlay(
        self,
        image: np.ndarray,
        pts: np.ndarray,
        warp_mode: str,
        binarize_mode: str
    ) -> np.ndarray:
        canvas = image.copy()
        active_limit = AFFINE_POINT_LIMIT if warp_mode == WARP_AFFINE else PERSPECTIVE_POINT_LIMIT
        pts_int = np.int32(pts[:active_limit]).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts_int], True, LINE_COLOR, 2)

        for i in range(len(pts)):
            px, py = int(pts[i][0]), int(pts[i][1])
            color = POINT_COLOR_ACTIVE if i < active_limit else POINT_COLOR_INACTIVE
            cv2.circle(canvas, (px, py), POINT_RADIUS, color, -1)
            cv2.putText(
                canvas,
                str(i + 1),
                (px + 10, py),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        status = f"Warp: {warp_mode} [M] | Mode: {binarize_mode} [T] | S/ENTER: Save | ESC: Cancel"
        cv2.putText(canvas, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)
        return canvas

    def _render_previews(
        self,
        image: np.ndarray,
        pts: np.ndarray,
        warp_mode: str,
        binarize_mode: str,
        display_scale: float
    ) -> None:
        display_img = self.resize_for_display(image, display_scale)
        overlay = self.draw_overlay(display_img, pts * display_scale, warp_mode, binarize_mode)
        warped = self._detector.warp(image, pts, mode=warp_mode)
        processed = self._processor.process(
            image,
            pts=pts,
            warp_mode=warp_mode,
            binarize_mode=binarize_mode
        )
        cv2.imshow(WINDOW_SOURCE, overlay)
        cv2.imshow(WINDOW_WARPED, self.resize_for_display(warped))
        cv2.imshow(WINDOW_BINARY, self.resize_for_display(processed))

    def adjust(
        self,
        image: np.ndarray,
        initial_pts: np.ndarray | None = None
    ) -> tuple[np.ndarray, str, str] | None:
        pts = self.init_points(image, initial_pts)
        display_scale = self.compute_display_scale(image)
        state = {
            "drag_idx": None,
            "warp_mode": WARP_PERSPECTIVE,
            "binarize_mode": BINARIZE_MAGIC
        }

        def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
            limit = AFFINE_POINT_LIMIT if state["warp_mode"] == WARP_AFFINE else PERSPECTIVE_POINT_LIMIT
            if event == cv2.EVENT_LBUTTONDOWN:
                state["drag_idx"] = self.find_nearest_point(pts * display_scale, x, y, limit)
            elif event == cv2.EVENT_MOUSEMOVE and state["drag_idx"] is not None:
                orig_x = float(x) / display_scale
                orig_y = float(y) / display_scale
                pts[state["drag_idx"]] = self.clamp_point(image, orig_x, orig_y)
                self._render_previews(image, pts, state["warp_mode"], state["binarize_mode"], display_scale)
            elif event == cv2.EVENT_LBUTTONUP:
                state["drag_idx"] = None

        cv2.namedWindow(WINDOW_SOURCE)
        cv2.setMouseCallback(WINDOW_SOURCE, on_mouse)
        self._render_previews(image, pts, state["warp_mode"], state["binarize_mode"], display_scale)

        result = None
        while True:
            key = cv2.waitKey(20) & 0xFF
            if key in (KEY_ENTER, KEY_SAVE_LOWER, KEY_SAVE_UPPER):
                result = (pts.copy(), state["warp_mode"], state["binarize_mode"])
                break
            if key == KEY_ESC:
                break
            if key in (KEY_MODE_LOWER, KEY_MODE_UPPER):
                state["warp_mode"] = self.toggle_warp_mode(state["warp_mode"])
                self._render_previews(image, pts, state["warp_mode"], state["binarize_mode"], display_scale)
            elif key in (KEY_THRESH_LOWER, KEY_THRESH_UPPER):
                state["binarize_mode"] = self.toggle_binarize_mode(state["binarize_mode"])
                self._render_previews(image, pts, state["warp_mode"], state["binarize_mode"], display_scale)
            elif cv2.getWindowProperty(WINDOW_SOURCE, cv2.WND_PROP_VISIBLE) < 1:
                break

        cv2.destroyAllWindows()
        return result
