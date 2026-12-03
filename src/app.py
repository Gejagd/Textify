import numpy as np
from image_source import ImageSourceFactory
from image_processor import ImageProcessor, BINARIZE_ADAPTIVE
from image_exporter import ImageExporter
from document_detector import WARP_PERSPECTIVE
from corner_adjuster import CornerAdjuster


MENU_PROMPT = "\nTextify - CamScanner\n[1] Choose Picture\n[2] Take Picture\nSelect: "
MENU_CHOICE_FILE = "1"
MENU_CHOICE_CAMERA = "2"
ERROR_NO_IMAGE = "[ERROR] No image acquired."
ERROR_INVALID_CHOICE = "[ERROR] Invalid choice. Please enter 1 or 2."
INFO_CANCELLED = "[INFO] Scan cancelled by user."
SUCCESS_SAVED = "[OK] Scan saved to: "


class TextifyApp:
    def __init__(self, interactive: bool = True):
        self._processor = ImageProcessor()
        self._exporter = ImageExporter()
        self._adjuster = CornerAdjuster(processor=self._processor)
        self._interactive = interactive

    def _prompt_mode(self) -> str:
        return input(MENU_PROMPT).strip()

    def _acquire_image(self, mode: str) -> np.ndarray | None:
        source = ImageSourceFactory.create(mode)
        return source.acquire()

    def _process_image(
        self,
        image: np.ndarray,
        pts: np.ndarray | None = None,
        warp_mode: str = WARP_PERSPECTIVE,
        binarize_mode: str = BINARIZE_ADAPTIVE
    ) -> np.ndarray:
        return self._processor.process(
            image,
            pts=pts,
            warp_mode=warp_mode,
            binarize_mode=binarize_mode
        )

    def _export_result(self, result: np.ndarray) -> str:
        path = self._exporter.export(result)
        return str(path)

    def run(self) -> int:
        choice = self._prompt_mode()
        if choice == MENU_CHOICE_FILE:
            mode = ImageSourceFactory.MODE_FILE
        elif choice == MENU_CHOICE_CAMERA:
            mode = ImageSourceFactory.MODE_CAMERA
        else:
            print(ERROR_INVALID_CHOICE)
            return 1

        image = self._acquire_image(mode)
        if image is None:
            print(ERROR_NO_IMAGE)
            return 1

        if self._interactive:
            adjusted = self._adjuster.adjust(image)
            if adjusted is None:
                print(INFO_CANCELLED)
                return 1
            pts, warp_mode, binarize_mode = adjusted
            result = self._process_image(
                image,
                pts=pts,
                warp_mode=warp_mode,
                binarize_mode=binarize_mode
            )
        else:
            result = self._process_image(image)

        path = self._export_result(result)
        print(SUCCESS_SAVED + path)
        return 0
