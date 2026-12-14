#!/usr/bin/env python3
"""AiVision: базовая программа умных очков для Raspberry Pi.

Поток данных:
    Pi Camera / USB camera -> коррекция цветов -> подсказки -> micro-OLED.

Поддерживаются:
    * Raspberry Pi Camera через Picamera2;
    * обычная USB-камера через OpenCV;
    * полноэкранный вывод на micro-OLED, подключённый как HDMI/DSI-дисплей;
    * режимы protan, deutan и tritan;
    * необязательная YOLO-модель светофоров из документации проекта.

Важно: программа является исследовательским прототипом ассистивного
устройства, а не лечением дальтонизма и не сертифицированным медицинским
прибором. Алгоритм повышает различимость некоторых цветов, но не может
буквально восстановить нормальное цветовое зрение.

Примеры запуска:
    python3 aivision.py --self-test
    python3 aivision.py --camera picamera2 --mode deutan --display fullscreen
    python3 aivision.py --camera usb --camera-index 0 --display window
    python3 aivision.py --model /home/pi/aivision/models/best.pt

Клавиши в окне:
    1 = исходная картинка       2 = protan
    3 = deutan                  4 = tritan
    [ / ] = уменьшить/увеличить силу коррекции
    i = включить/выключить информацию о цвете в центре
    y = включить/выключить YOLO
    q или Esc = выход
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

try:
    import cv2
except ModuleNotFoundError:  # Позволяет запустить --self-test без OpenCV.
    cv2 = None


# Матрицы полной протанопии, дейтеранопии и тританопии из модели
# Machado, Oliveira & Fernandes (2009), DOI: 10.1109/TVCG.2009.113.
# Они применяются в линейном RGB. Промежуточная степень получается
# интерполяцией между единичной матрицей и матрицей полной дихроматии.
CVD_SIMULATION_MATRICES: dict[str, np.ndarray] = {
    "protan": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        dtype=np.float32,
    ),
    "deutan": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ],
        dtype=np.float32,
    ),
    "tritan": np.array(
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ],
        dtype=np.float32,
    ),
}

# Переносим потерянную цветовую информацию в каналы, которые пользователь
# различает лучше. Это базовая daltonization-схема; коэффициенты нужно
# откалибровать вместе с реальными пользователями.
ERROR_REDISTRIBUTION: dict[str, np.ndarray] = {
    "protan": np.array(
        [[0.0, 0.0, 0.0], [0.70, 1.0, 0.0], [0.70, 0.0, 1.0]],
        dtype=np.float32,
    ),
    "deutan": np.array(
        [[1.0, 0.70, 0.0], [0.0, 0.0, 0.0], [0.0, 0.70, 1.0]],
        dtype=np.float32,
    ),
    "tritan": np.array(
        [[1.0, 0.0, 0.70], [0.0, 1.0, 0.70], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    ),
}

IDENTITY_3 = np.eye(3, dtype=np.float32)


def _make_srgb_to_linear_lut() -> np.ndarray:
    values = np.arange(256, dtype=np.float32) / 255.0
    return np.where(
        values <= 0.04045,
        values / 12.92,
        ((values + 0.055) / 1.055) ** 2.4,
    ).astype(np.float32)


def _make_linear_to_srgb_lut(size: int = 4096) -> np.ndarray:
    values = np.linspace(0.0, 1.0, size, dtype=np.float32)
    srgb = np.where(
        values <= 0.0031308,
        12.92 * values,
        1.055 * np.power(values, 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


SRGB_TO_LINEAR_LUT = _make_srgb_to_linear_lut()
LINEAR_TO_SRGB_LUT = _make_linear_to_srgb_lut()


def _transform_rgb(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Применяет матрицу 3x3 к последней RGB-оси изображения."""
    if cv2 is not None:
        return cv2.transform(image, matrix)
    return np.matmul(image, matrix.T)


def daltonize_bgr(
    frame_bgr: np.ndarray,
    mode: str,
    strength: float = 0.80,
    severity: float = 1.0,
) -> np.ndarray:
    """Корректирует BGR-кадр, повышая различимость проблемных цветов.

    Args:
        frame_bgr: uint8-изображение OpenCV формы HxWx3.
        mode: original, protan, deutan или tritan.
        strength: сила переноса потерянной информации, 0..1.5.
        severity: предполагаемая степень нарушения, 0..1.
    """
    if frame_bgr.dtype != np.uint8 or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("frame_bgr должен иметь dtype=uint8 и форму HxWx3")
    if mode == "original":
        return frame_bgr.copy()
    if mode not in CVD_SIMULATION_MATRICES:
        raise ValueError(f"Неизвестный режим: {mode}")

    strength = float(np.clip(strength, 0.0, 1.5))
    severity = float(np.clip(severity, 0.0, 1.0))

    # OpenCV хранит пиксели как BGR; цветовые матрицы ожидают RGB.
    rgb_u8 = frame_bgr[..., ::-1]
    linear_rgb = SRGB_TO_LINEAR_LUT[rgb_u8]

    full_matrix = CVD_SIMULATION_MATRICES[mode]
    simulation_matrix = (1.0 - severity) * IDENTITY_3 + severity * full_matrix
    simulated = _transform_rgb(linear_rgb, simulation_matrix)

    lost_information = linear_rgb - simulated
    correction = _transform_rgb(lost_information, ERROR_REDISTRIBUTION[mode])
    corrected = np.clip(linear_rgb + strength * correction, 0.0, 1.0)

    lut_index = np.rint(corrected * (len(LINEAR_TO_SRGB_LUT) - 1)).astype(np.uint16)
    corrected_rgb = LINEAR_TO_SRGB_LUT[lut_index]
    return np.ascontiguousarray(corrected_rgb[..., ::-1])


def parse_size(value: str) -> tuple[int, int]:
    try:
        width_text, height_text = value.lower().split("x", maxsplit=1)
        width, height = int(width_text), int(height_text)
    except (ValueError, AttributeError) as exc:
        raise argparse.ArgumentTypeError("Размер нужно указать как WIDTHxHEIGHT") from exc
    if width < 1 or height < 1:
        raise argparse.ArgumentTypeError("Ширина и высота должны быть положительными")
    return width, height


def require_opencv() -> None:
    if cv2 is None:
        raise RuntimeError(
            "OpenCV не установлен. На Raspberry Pi OS выполните: "
            "sudo apt install -y python3-opencv"
        )


class CameraSource:
    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class Picamera2Source(CameraSource):
    def __init__(self, width: int, height: int, fps: int) -> None:
        require_opencv()
        from picamera2 import Picamera2

        self.camera = Picamera2()
        config = self.camera.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"},
            controls={"FrameRate": float(fps)},
            buffer_count=4,
        )
        self.camera.configure(config)
        self.camera.start()
        # Даём автоэкспозиции и балансу белого немного стабилизироваться.
        time.sleep(1.0)

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        frame = self.camera.capture_array("main")
        # Для Picamera2 формат RGB888 в массиве расположен как B,G,R и уже
        # совместим с OpenCV (см. официальное руководство Picamera2).
        return frame is not None, frame

    def close(self) -> None:
        self.camera.stop()
        self.camera.close()


class USBCameraSource(CameraSource):
    def __init__(self, index: int, width: int, height: int, fps: int) -> None:
        require_opencv()
        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        self.camera = cv2.VideoCapture(index, backend)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.camera.set(cv2.CAP_PROP_FPS, fps)
        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.camera.isOpened():
            self.camera.release()
            raise RuntimeError(f"Не удалось открыть USB-камеру с индексом {index}")

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        ok, frame = self.camera.read()
        return bool(ok), frame if ok else None

    def close(self) -> None:
        self.camera.release()


def open_camera(kind: str, index: int, width: int, height: int, fps: int) -> CameraSource:
    if kind == "picamera2":
        return Picamera2Source(width, height, fps)
    if kind == "usb":
        return USBCameraSource(index, width, height, fps)

    errors: list[str] = []
    try:
        camera = Picamera2Source(width, height, fps)
        print("Камера: Picamera2")
        return camera
    except Exception as exc:  # Нужен автоматический переход к USB-камере.
        errors.append(f"Picamera2: {exc}")

    try:
        camera = USBCameraSource(index, width, height, fps)
        print(f"Камера: USB /dev/video{index}")
        return camera
    except Exception as exc:
        errors.append(f"USB: {exc}")

    raise RuntimeError("Не удалось открыть камеру. " + " | ".join(errors))


@dataclass
class Detection:
    xyxy: tuple[int, int, int, int]
    class_name: str
    confidence: float


class TrafficLightDetector:
    """Необязательная часть на основе фрагмента YOLO из документации."""

    ALLOWED_CLASSES = {
        "car_red",
        "car_green",
        "car_yellow",
        "ped_red",
        "ped_green",
    }

    HUMAN_LABELS = {
        "car_red": "CAR: STOP",
        "car_yellow": "CAR: WAIT",
        "car_green": "CAR: GO",
        "ped_red": "PED: STOP",
        "ped_green": "PED: WALK",
    }

    def __init__(
        self,
        model_path: Path,
        confidence: float,
        image_size: int,
        every_n_frames: int,
        history_size: int = 5,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Для YOLO установите ultralytics или запускайте без --model"
            ) from exc

        if not model_path.is_file():
            raise FileNotFoundError(f"YOLO-модель не найдена: {model_path}")

        self.model = YOLO(str(model_path))
        try:
            self.model.fuse()
        except Exception:
            pass

        names = self.model.names
        if isinstance(names, dict):
            self.names = {int(key): str(value) for key, value in names.items()}
        else:
            self.names = {index: str(value) for index, value in enumerate(names)}

        missing = self.ALLOWED_CLASSES.difference(self.names.values())
        if missing:
            print(
                "Предупреждение: в YOLO-модели нет классов: " + ", ".join(sorted(missing)),
                file=sys.stderr,
            )

        self.confidence = float(confidence)
        self.image_size = int(image_size)
        self.every_n_frames = max(1, int(every_n_frames))
        self.frame_number = 0
        self.cached: list[Detection] = []
        self.history_car: collections.deque[str] = collections.deque(maxlen=history_size)
        self.history_ped: collections.deque[str] = collections.deque(maxlen=history_size)

    def infer(self, frame_bgr: np.ndarray) -> list[Detection]:
        self.frame_number += 1
        if self.frame_number % self.every_n_frames != 0:
            return self.cached

        result = self.model.predict(
            frame_bgr,
            imgsz=self.image_size,
            conf=self.confidence,
            iou=0.5,
            device="cpu",
            verbose=False,
        )[0]

        detections: list[Detection] = []
        boxes = getattr(result, "boxes", None)
        if boxes is not None:
            for coordinates, class_id, score in zip(
                boxes.xyxy.cpu().numpy(),
                boxes.cls.cpu().numpy(),
                boxes.conf.cpu().numpy(),
            ):
                class_name = self.names.get(int(class_id), str(int(class_id)))
                if class_name not in self.ALLOWED_CLASSES:
                    continue
                x1, y1, x2, y2 = (int(value) for value in coordinates)
                detections.append(
                    Detection((x1, y1, x2, y2), class_name, float(score))
                )

        self.cached = detections
        self._update_history(detections)
        return detections

    def _update_history(self, detections: Iterable[Detection]) -> None:
        best_car: Optional[Detection] = None
        best_ped: Optional[Detection] = None
        for detection in detections:
            if detection.class_name.startswith("car_"):
                if best_car is None or detection.confidence > best_car.confidence:
                    best_car = detection
            elif detection.class_name.startswith("ped_"):
                if best_ped is None or detection.confidence > best_ped.confidence:
                    best_ped = detection
        if best_car is not None:
            self.history_car.append(best_car.class_name)
        if best_ped is not None:
            self.history_ped.append(best_ped.class_name)

    @staticmethod
    def _stable_state(history: collections.deque[str]) -> Optional[str]:
        if not history:
            return None
        return collections.Counter(history).most_common(1)[0][0]

    def draw(self, frame_bgr: np.ndarray, detections: Iterable[Detection]) -> None:
        require_opencv()
        for detection in detections:
            x1, y1, x2, y2 = detection.xyxy
            label = f"{self.HUMAN_LABELS[detection.class_name]} {detection.confidence:.0%}"
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (255, 255, 255), 2)
            draw_text_box(frame_bgr, label, (x1, max(24, y1 - 5)))

        stable_labels = []
        for state in (
            self._stable_state(self.history_car),
            self._stable_state(self.history_ped),
        ):
            if state is not None:
                stable_labels.append(self.HUMAN_LABELS[state])
        if stable_labels:
            draw_text_box(frame_bgr, " | ".join(stable_labels), (12, 64))


BASIC_COLORS: dict[str, tuple[int, int, int]] = {
    "BLACK": (0, 0, 0),
    "WHITE": (255, 255, 255),
    "GRAY": (128, 128, 128),
    "RED": (220, 30, 30),
    "ORANGE": (255, 140, 0),
    "YELLOW": (245, 220, 20),
    "GREEN": (35, 170, 65),
    "CYAN": (30, 200, 200),
    "BLUE": (35, 90, 220),
    "PURPLE": (145, 65, 190),
    "PINK": (245, 120, 175),
    "BROWN": (125, 80, 45),
}


def nearest_color_name(rgb: np.ndarray) -> str:
    sample = np.asarray(rgb, dtype=np.float32)
    best_name = "UNKNOWN"
    best_distance = float("inf")
    for name, reference in BASIC_COLORS.items():
        distance = float(np.sum((sample - np.asarray(reference, dtype=np.float32)) ** 2))
        if distance < best_distance:
            best_name = name
            best_distance = distance
    return best_name


def center_color(frame_bgr: np.ndarray, radius: int = 10) -> tuple[str, tuple[int, int, int]]:
    height, width = frame_bgr.shape[:2]
    center_x, center_y = width // 2, height // 2
    patch = frame_bgr[
        max(0, center_y - radius) : min(height, center_y + radius + 1),
        max(0, center_x - radius) : min(width, center_x + radius + 1),
    ]
    mean_bgr = patch.reshape(-1, 3).mean(axis=0)
    rgb = tuple(int(round(value)) for value in mean_bgr[::-1])
    return nearest_color_name(np.asarray(rgb)), rgb


def draw_text_box(
    frame_bgr: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float = 0.58,
) -> None:
    require_opencv()
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    cv2.rectangle(
        frame_bgr,
        (x - 5, y - text_height - 7),
        (x + text_width + 5, y + baseline + 5),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        frame_bgr,
        text,
        (x, y),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def draw_interface(
    displayed_bgr: np.ndarray,
    original_bgr: np.ndarray,
    mode: str,
    strength: float,
    fps: float,
    show_color_info: bool,
) -> None:
    require_opencv()
    height, width = displayed_bgr.shape[:2]
    draw_text_box(
        displayed_bgr,
        f"AiVision  {mode.upper()}  strength={strength:.2f}  {fps:.1f} FPS",
        (12, 26),
    )

    if show_color_info:
        color_name, rgb = center_color(original_bgr)
        center = (width // 2, height // 2)
        cv2.drawMarker(
            displayed_bgr,
            center,
            (255, 255, 255),
            markerType=cv2.MARKER_CROSS,
            markerSize=18,
            thickness=1,
        )
        draw_text_box(
            displayed_bgr,
            f"CENTER: {color_name}  RGB={rgb}",
            (12, height - 14),
        )


def transform_orientation(frame_bgr: np.ndarray, rotate: int, mirror: bool) -> np.ndarray:
    require_opencv()
    if rotate == 90:
        frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_90_CLOCKWISE)
    elif rotate == 180:
        frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_180)
    elif rotate == 270:
        frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if mirror:
        frame_bgr = cv2.flip(frame_bgr, 1)
    return frame_bgr


def fit_to_canvas(frame_bgr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Масштабирует кадр без искажения пропорций, добавляя чёрные поля."""
    require_opencv()
    target_width, target_height = size
    height, width = frame_bgr.shape[:2]
    scale = min(target_width / width, target_height / height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame_bgr, (new_width, new_height), interpolation=interpolation)
    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    x = (target_width - new_width) // 2
    y = (target_height - new_height) // 2
    canvas[y : y + new_height, x : x + new_width] = resized
    return canvas


class DisplaySink:
    def __init__(self, kind: str, size: tuple[int, int]) -> None:
        require_opencv()
        self.kind = kind
        self.size = size
        self.window_name = "AiVision micro-OLED"
        if kind != "none":
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, size[0], size[1])
            if kind == "fullscreen":
                cv2.setWindowProperty(
                    self.window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN,
                )

    def show(self, frame_bgr: np.ndarray) -> int:
        if self.kind == "none":
            return -1
        canvas = fit_to_canvas(frame_bgr, self.size)
        cv2.imshow(self.window_name, canvas)
        return cv2.waitKey(1) & 0xFF

    def close(self) -> None:
        if self.kind != "none":
            cv2.destroyAllWindows()


def make_test_frame(width: int = 320, height: int = 180) -> np.ndarray:
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    blue = np.broadcast_to(x, (height, width))
    green = np.broadcast_to(y, (height, width))
    red = ((blue.astype(np.uint16) + green.astype(np.uint16)) // 2).astype(np.uint8)
    return np.dstack((blue, green, red))


def run_self_test() -> int:
    frame = make_test_frame()
    for mode in ("original", "protan", "deutan", "tritan"):
        result = daltonize_bgr(frame, mode, strength=0.8, severity=1.0)
        assert result.shape == frame.shape, mode
        assert result.dtype == np.uint8, mode
        assert np.isfinite(result).all(), mode
        if mode == "original":
            assert np.array_equal(result, frame)
        else:
            assert not np.array_equal(result, frame)
    print("AiVision self-test: OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AiVision: коррекция цветов с камеры для micro-OLED"
    )
    parser.add_argument("--camera", choices=("auto", "picamera2", "usb"), default="auto")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--size", type=parse_size, default=(640, 360), metavar="WIDTHxHEIGHT")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--mode",
        choices=("original", "protan", "deutan", "tritan"),
        default="deutan",
    )
    parser.add_argument("--strength", type=float, default=0.80)
    parser.add_argument("--severity", type=float, default=1.0)
    parser.add_argument(
        "--display",
        choices=("fullscreen", "window", "none"),
        default="fullscreen",
        help="fullscreen подходит для HDMI/DSI micro-OLED",
    )
    parser.add_argument(
        "--display-size",
        type=parse_size,
        default=None,
        metavar="WIDTHxHEIGHT",
        help="физическое разрешение micro-OLED; по умолчанию равно --size",
    )
    parser.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--no-color-info", action="store_true")
    parser.add_argument("--model", type=Path, default=None, help="необязательный best.pt")
    parser.add_argument("--confidence", type=float, default=0.45)
    parser.add_argument("--yolo-size", type=int, default=416)
    parser.add_argument("--yolo-every", type=int, default=3)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.self_test:
        return run_self_test()

    require_opencv()
    width, height = args.size
    display_size = args.display_size or args.size
    strength = float(np.clip(args.strength, 0.0, 1.5))
    severity = float(np.clip(args.severity, 0.0, 1.0))
    mode = args.mode
    show_color_info = not args.no_color_info
    yolo_enabled = args.model is not None

    detector: Optional[TrafficLightDetector] = None
    if args.model is not None:
        detector = TrafficLightDetector(
            model_path=args.model,
            confidence=args.confidence,
            image_size=args.yolo_size,
            every_n_frames=args.yolo_every,
        )

    camera: Optional[CameraSource] = None
    display: Optional[DisplaySink] = None
    try:
        camera = open_camera(args.camera, args.camera_index, width, height, args.fps)
        display = DisplaySink(args.display, display_size)
        print("AiVision запущен. Для выхода нажмите q, Esc или Ctrl+C.")

        previous_time = time.perf_counter()
        smoothed_fps = 0.0

        while True:
            ok, original = camera.read()
            if not ok or original is None:
                raise RuntimeError("Камера перестала передавать кадры")

            original = transform_orientation(original, args.rotate, args.mirror)
            displayed = daltonize_bgr(original, mode, strength, severity)

            if detector is not None and yolo_enabled:
                detections = detector.infer(original)
                detector.draw(displayed, detections)

            now = time.perf_counter()
            instantaneous_fps = 1.0 / max(now - previous_time, 1e-6)
            previous_time = now
            smoothed_fps = (
                instantaneous_fps
                if smoothed_fps == 0.0
                else 0.90 * smoothed_fps + 0.10 * instantaneous_fps
            )

            draw_interface(
                displayed,
                original,
                mode,
                strength,
                smoothed_fps,
                show_color_info,
            )
            key = display.show(displayed)

            if key in (27, ord("q")):
                break
            if key == ord("1"):
                mode = "original"
            elif key == ord("2"):
                mode = "protan"
            elif key == ord("3"):
                mode = "deutan"
            elif key == ord("4"):
                mode = "tritan"
            elif key == ord("["):
                strength = max(0.0, strength - 0.05)
            elif key == ord("]"):
                strength = min(1.5, strength + 0.05)
            elif key == ord("i"):
                show_color_info = not show_color_info
            elif key == ord("y") and detector is not None:
                yolo_enabled = not yolo_enabled

    except KeyboardInterrupt:
        print("\nAiVision остановлен пользователем.")
    finally:
        if camera is not None:
            camera.close()
        if display is not None:
            display.close()

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Ошибка AiVision: {error}", file=sys.stderr)
        raise SystemExit(1)
