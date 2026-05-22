# camera_widget.py - optimized
import sys
import time
import os
import logging
import threading
from datetime import datetime

try:
    from ultralytics import YOLO
    _YOLO_IMPORT_ERROR = None
except Exception as _e:
    YOLO = None
    _YOLO_IMPORT_ERROR = _e

import cv2
import numpy as np
from PyQt5.QtWidgets import QLabel, QWidget, QVBoxLayout
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap, QFont

try:
    import pyzbar.pyzbar as pyzbar
except Exception:
    pyzbar = None

from config import MODEL_PATH, DEFAULT_CONF, QR_COOLDOWN, CAPTURES_DIR
from database import get_user_by_qr


LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "incidentes.log")

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    encoding="utf-8",
)


class _YoloWorker(threading.Thread):
    """Background worker that keeps only the latest frame for inference."""

    def __init__(self, model, imgsz=416, conf=0.4):
        super().__init__(daemon=True)
        self.model = model
        self.imgsz = imgsz
        self.conf = conf
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._running = True
        self._pending = None
        self._latest_result = None

    def submit(self, seq, frame):
        with self._cond:
            self._pending = (seq, frame)
            self._cond.notify()

    def get_latest_result(self):
        with self._lock:
            return self._latest_result

    def stop(self):
        with self._cond:
            self._running = False
            self._cond.notify()

    def run(self):
        while True:
            with self._cond:
                while self._running and self._pending is None:
                    self._cond.wait()
                if not self._running:
                    return
                seq, frame = self._pending
                self._pending = None

            try:
                results = self.model.predict(
                    source=frame, imgsz=self.imgsz, conf=self.conf, verbose=False
                )
                annotated_frame, persons, classes = CameraWidget.process_yolo_result(
                    results, frame
                )
                output = {
                    "seq": seq,
                    "annotated_frame": annotated_frame,
                    "persons": persons,
                    "classes_detected": classes,
                }
            except Exception as e:
                logging.error(f"YOLO worker inference error: {e}")
                output = {
                    "seq": seq,
                    "annotated_frame": frame,
                    "persons": {},
                    "classes_detected": [],
                }

            with self._lock:
                self._latest_result = output


class CameraWidget(QWidget):
    _available_indices = None
    _next_index_idx = 0
    _shared_model = None
    _shared_model_lock = threading.Lock()
    _shared_model_path = None
    _shared_model_error = None
    _warned_no_yolo = False

    def __init__(
        self,
        title,
        camera_index=None,
        subject=None,
        log_widget=None,
        ranking_counter=None,
    ):
        super().__init__()
        self.title = title
        self.camera_index = camera_index
        self.subject = subject
        self.log_widget = log_widget
        self.ranking_counter = ranking_counter

        self.ultima_alerta = 0.0
        self.cap = None
        self.backend = None
        self.has_camera = False

        self.model = None
        self.worker = None
        self._frame_seq = 0
        self._last_result_seq = -1
        self._last_yolo_result = None

        # Tuning knobs
        self.infer_every_n_frames = 4
        self.qr_every_n_frames = 4
        self._latest_qr_detections = []

        self.last_qr_detection = {}
        self._qr_user_cache = {}
        self._qr_cache_ttl_seconds = 15
        self._qr_cache_max_size = 512
        try:
            self.qr_cooldown = int(QR_COOLDOWN)
        except Exception:
            self.qr_cooldown = 5

        self.setup_ui()
        self.model = self._load_shared_model()
        if self.model is not None:
            self.worker = _YoloWorker(self.model, imgsz=416, conf=DEFAULT_CONF)
            self.worker.start()
        else:
            self._report_detection_disabled()

        if self.camera_index is not None:
            self.initialize_camera()
            if self.cap and self.cap.isOpened():
                self.has_camera = True
                self.timer = QTimer()
                self.timer.timeout.connect(self.update_frame)
                self.timer.start(30)
            else:
                self.show_no_signal()
        else:
            self.has_camera = False
            self.show_no_signal()

        if self.camera_index is not None:
            self.recheck_timer = QTimer()
            self.recheck_timer.timeout.connect(self.recheck_camera)
            self.recheck_timer.start(5000)

    @classmethod
    def _load_shared_model(cls):
        with cls._shared_model_lock:
            if cls._shared_model is not None:
                return cls._shared_model

            if YOLO is None:
                cls._shared_model_error = (
                    "Ultralytics/YOLO import failed. "
                    f"Original error: {_YOLO_IMPORT_ERROR}"
                )
                if not cls._warned_no_yolo:
                    logging.error(
                        f"Ultralytics/YOLO import failed. Running without detection. "
                        f"Original error: {_YOLO_IMPORT_ERROR}"
                    )
                    cls._warned_no_yolo = True
                return None

            candidate_path = None
            if MODEL_PATH and os.path.exists(MODEL_PATH):
                candidate_path = MODEL_PATH
            else:
                candidate_path = "yolov8n.pt"

            try:
                cls._shared_model = YOLO(candidate_path)
                cls._shared_model_path = candidate_path
                cls._shared_model_error = None
                logging.info(f"Shared YOLO loaded from: {candidate_path}")
                return cls._shared_model
            except Exception as e:
                cls._shared_model_error = f"Could not load YOLO model ({candidate_path}): {e}"
                logging.error(cls._shared_model_error)
                cls._shared_model = None
                cls._shared_model_path = None
                return None

    def _report_detection_disabled(self):
        message = self._shared_model_error or "YOLO model is not available."
        if self.log_widget:
            self.log_widget.append(
                f"<span style='color: red;'>[ERROR] Deteccion desactivada: {message}</span>"
            )

    def setup_ui(self):
        self.label = QLabel()
        self.label.setStyleSheet("background-color: black; color: white;")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setScaledContents(True)
        self.label.setMinimumSize(320, 240)

        self.titleLabel = QLabel(self.title)
        self.titleLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.titleLabel.setFont(QFont("Arial", 14, QFont.Bold))
        self.titleLabel.setStyleSheet("color: white; background-color: #444; padding: 5px;")

        self.alertaTimerLabel = QLabel()
        self.alertaTimerLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.alertaTimerLabel.setStyleSheet("color: #FFA500; font-size: 10pt;")

        layout = QVBoxLayout()
        layout.addWidget(self.titleLabel)
        layout.addWidget(self.label)
        layout.addWidget(self.alertaTimerLabel)
        self.setLayout(layout)

    @classmethod
    def detect_available_cameras(cls, prefer_external=True, max_index=4, force_refresh=False):
        if cls._available_indices is not None and not force_refresh:
            return list(cls._available_indices)

        available = []
        backends = [None, cv2.CAP_DSHOW] if sys.platform.startswith("win") else [None, cv2.CAP_V4L2]
        misses_after_found = 0

        for idx in range(max_index):
            for backend in backends:
                cap = None
                try:
                    cap = cv2.VideoCapture(idx) if backend is None else cv2.VideoCapture(idx, backend)
                    if cap.isOpened():
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            available.append(idx)
                        cap.release()
                        break
                except Exception as e:
                    logging.error(f"Error detecting camera {idx}: {e}")
                    if cap:
                        cap.release()
            if idx in available:
                misses_after_found = 0
            elif available:
                misses_after_found += 1
                if misses_after_found >= 2:
                    break

        cls._available_indices = available
        cls._next_index_idx = 0
        return available

    def initialize_camera(self):
        if self.camera_index is None:
            self.show_no_signal()
            return

        backends = [None, cv2.CAP_DSHOW] if sys.platform.startswith("win") else [None, cv2.CAP_V4L2]
        for backend in backends:
            try:
                self.cap = (
                    cv2.VideoCapture(self.camera_index)
                    if backend is None
                    else cv2.VideoCapture(self.camera_index, backend)
                )
                if self.cap.isOpened():
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    self.backend = backend
                    logging.info(
                        f"Camera initialized - title={self.title} index={self.camera_index}"
                    )
                    return
                if self.cap:
                    self.cap.release()
            except Exception as e:
                logging.error(f"Error opening camera {self.camera_index}: {e}")
                if self.cap:
                    self.cap.release()

        self.cap = None
        self.show_no_signal()

    @staticmethod
    def process_yolo_result(results, frame):
        annotated_frame = frame
        persons = {}
        classes_detected = []

        if not results:
            return annotated_frame, persons, classes_detected

        res0 = results[0]
        if hasattr(res0, "plot"):
            try:
                annotated_frame = res0.plot()
            except Exception:
                annotated_frame = frame

        boxes = getattr(res0, "boxes", None)
        if boxes is None or not hasattr(boxes, "xyxy") or not hasattr(boxes, "cls"):
            return annotated_frame, persons, classes_detected

        xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy.numpy()
        class_ids = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else boxes.cls.numpy()

        flat = []
        for i, box in enumerate(xyxy):
            x1, y1, x2, y2 = [int(v) for v in box]
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            cname = res0.names[int(class_ids[i])]
            flat.append({"class": cname, "cx": cx, "cy": cy, "bbox": (x1, y1, x2, y2)})

        next_pid = 1
        for det in flat:
            assigned = None
            for pid, info in persons.items():
                avgx = int(sum(c[0] for c in info["centers"]) / len(info["centers"]))
                avgy = int(sum(c[1] for c in info["centers"]) / len(info["centers"]))
                dist = ((avgx - det["cx"]) ** 2 + (avgy - det["cy"]) ** 2) ** 0.5
                if dist < 120:
                    assigned = pid
                    break

            if assigned is None:
                assigned = next_pid
                persons[assigned] = {"classes": set(), "centers": [], "bboxes": []}
                next_pid += 1

            persons[assigned]["classes"].add(det["class"])
            persons[assigned]["centers"].append((det["cx"], det["cy"]))
            persons[assigned]["bboxes"].append(det["bbox"])

        for pid, info in persons.items():
            for c in info["classes"]:
                classes_detected.append(f"{c}_{pid}")

        if not classes_detected:
            try:
                classes_detected = [res0.names[int(c)] for c in boxes.cls]
            except Exception:
                classes_detected = []

        return annotated_frame, persons, classes_detected

    def _get_user_by_qr_cached(self, qr_data):
        now = time.time()
        entry = self._qr_user_cache.get(qr_data)
        if entry and entry["expires_at"] > now:
            return entry["user"]

        user = get_user_by_qr(qr_data)
        self._qr_user_cache[qr_data] = {"user": user, "expires_at": now + self._qr_cache_ttl_seconds}

        if len(self._qr_user_cache) > self._qr_cache_max_size:
            # cheap cleanup of oldest inserted key
            first_key = next(iter(self._qr_user_cache.keys()))
            self._qr_user_cache.pop(first_key, None)

        return user

    def detect_qr_codes(self, frame):
        detected_users = []
        try:
            detected_objects = []
            if pyzbar is not None:
                try:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    detected_objects = pyzbar.decode(gray)
                except Exception:
                    detected_objects = []

            for obj in detected_objects:
                qr_data = obj.data.decode("utf-8")
                current_time = time.time()
                if qr_data in self.last_qr_detection:
                    if current_time - self.last_qr_detection[qr_data] < self.qr_cooldown:
                        continue
                self.last_qr_detection[qr_data] = current_time

                user = self._get_user_by_qr_cached(qr_data)
                user_info = f"{user[1]} ({user[2]})" if user else qr_data

                rect = getattr(obj, "rect", None)
                cx = cy = None
                x = y = w = h = None
                if rect:
                    try:
                        x, y, w, h = rect
                        cx = int(x + w / 2)
                        cy = int(y + h / 2)
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    except Exception:
                        x = y = w = h = None

                if (cx is None or cy is None) and hasattr(obj, "polygon"):
                    try:
                        pts = np.array([[p.x, p.y] for p in obj.polygon], dtype=np.int32)
                        m = cv2.moments(pts)
                        if m["m00"] != 0:
                            cx = int(m["m10"] / m["m00"])
                            cy = int(m["m01"] / m["m00"])
                    except Exception:
                        pass

                detected_users.append((user_info, cx, cy, (x, y, w, h) if rect else None))
                try:
                    if cx is not None and cy is not None:
                        cv2.putText(
                            frame,
                            user_info,
                            (max(5, cx - 50), max(20, cy - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2,
                        )
                except Exception:
                    pass

                try:
                    if self.subject:
                        self.subject.notify(
                            {
                                "alert_type": "",
                                "camera": self.title,
                                "severity": 0,
                                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "user_identified": user_info,
                                "description": f"QR detected - {user_info}",
                                "evidence_path": None,
                                "classes_detected": [],
                            }
                        )
                except Exception:
                    if self.log_widget:
                        self.log_widget.append(
                            f"<span style='color: cyan;'>[QR] {self.title}: {user_info}</span>"
                        )
        except Exception as e:
            logging.error(f"QR detection error in {self.title}: {e}")

        return detected_users, frame

    def _build_qr_mapping(self, persons, qr_map_by_pos):
        qr_mapping = {}
        if not persons:
            if qr_map_by_pos:
                qr_mapping["any"] = qr_map_by_pos[0][0]
            return qr_mapping

        for user_info, qx, qy, _ in qr_map_by_pos:
            if qx is None or qy is None:
                continue
            best_pid = None
            best_dist = float("inf")
            for pid, info in persons.items():
                avgx = int(sum(c[0] for c in info["centers"]) / len(info["centers"]))
                avgy = int(sum(c[1] for c in info["centers"]) / len(info["centers"]))
                dist = ((avgx - qx) ** 2 + (avgy - qy) ** 2) ** 0.5
                if dist < best_dist and dist < 200:
                    best_dist = dist
                    best_pid = pid
            if best_pid is not None:
                qr_mapping[f"qr_{best_pid}"] = user_info

        if qr_map_by_pos:
            qr_mapping["any"] = qr_map_by_pos[0][0]
            for pid in persons.keys():
                key = f"qr_{pid}"
                if key not in qr_mapping:
                    qr_mapping[key] = qr_map_by_pos[0][0]

        return qr_mapping

    @staticmethod
    def _has_missing_ppe(persons):
        for _, info in persons.items():
            classes = set(info.get("classes", set()))
            if "not_helmet" in classes or "not_reflective" in classes:
                return True
            has_helmet = "helmet" in classes
            has_vest = ("reflective" in classes) or ("vest" in classes)
            if not has_helmet or not has_vest:
                return True
        return False

    def _handle_alerts_for_result(self, yolo_result, qr_map_by_pos):
        persons = yolo_result.get("persons", {})
        classes_detected = yolo_result.get("classes_detected", [])
        annotated_frame = yolo_result.get("annotated_frame")
        if not classes_detected or self.subject is None:
            return annotated_frame

        missing_any = (
            self._has_missing_ppe(persons)
            if persons
            else any(
                str(c).startswith(("not_helmet", "not_reflective", "not_vest"))
                for c in classes_detected
            )
        )
        if not missing_any:
            return annotated_frame

        nowt = time.time()
        if nowt - self.ultima_alerta < 2.0:
            return annotated_frame

        evidence_path = None
        try:
            os.makedirs(CAPTURES_DIR, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.title.replace(' ', '_')}_{timestamp}.jpg"
            evidence_path = os.path.join(CAPTURES_DIR, filename)
            cv2.imwrite(evidence_path, annotated_frame)

            qr_mapping = self._build_qr_mapping(persons, qr_map_by_pos)
            self.subject.detect_event(classes_detected, self.title, qr_mapping, evidence_path)
            self.ultima_alerta = nowt
        except Exception as e:
            logging.error(f"Could not save evidence in {self.title}: {e}")

        return annotated_frame

    def update_frame(self):
        if not self.has_camera or not self.cap or not self.cap.isOpened():
            self.show_no_signal()
            return

        ret, frame = self.cap.read()
        if not ret:
            self.show_no_signal()
            return

        self._frame_seq += 1
        frame_to_show = frame

        # QR throttling: scan only every N frames and reuse latest detections.
        if self._frame_seq % self.qr_every_n_frames == 0:
            qr_map_by_pos, qr_frame = self.detect_qr_codes(frame.copy())
            self._latest_qr_detections = qr_map_by_pos
            frame_to_show = qr_frame
        else:
            qr_map_by_pos = self._latest_qr_detections

        # Inference throttling + background processing.
        if self.worker is not None and self._frame_seq % self.infer_every_n_frames == 0:
            self.worker.submit(self._frame_seq, frame.copy())

        latest = self.worker.get_latest_result() if self.worker is not None else None
        if latest is not None:
            self._last_yolo_result = latest
            frame_to_show = latest.get("annotated_frame", frame_to_show)
            seq = latest.get("seq", -1)
            if seq != self._last_result_seq:
                self._last_result_seq = seq
                handled_frame = self._handle_alerts_for_result(latest, qr_map_by_pos)
                if handled_frame is not None:
                    frame_to_show = handled_frame

        if self.worker is None:
            try:
                cv2.putText(
                    frame_to_show,
                    "DETECCION INACTIVA",
                    (10, 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )
            except Exception:
                pass

        # Timestamp overlay.
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            cv2.putText(
                frame_to_show,
                timestamp,
                (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
        except Exception:
            pass

        try:
            rgb_image = cv2.cvtColor(frame_to_show, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.label.setPixmap(QPixmap.fromImage(qt_image))
        except Exception as e:
            logging.error(f"Frame render error in {self.title}: {e}")
            self.show_no_signal()

    def show_no_signal(self):
        if hasattr(self, "label"):
            self.label.setText("SIN SENAL")
            self.label.setStyleSheet("background-color: #222; color: #FF4444; font-size: 22px;")
        if hasattr(self, "alertaTimerLabel"):
            self.alertaTimerLabel.setText("")

    def recheck_camera(self):
        if self.camera_index is not None and (not self.cap or not self.cap.isOpened()):
            self.initialize_camera()
            if self.cap and self.cap.isOpened():
                self.has_camera = True
                self.recheck_timer.stop()
                if hasattr(self, "label"):
                    self.label.setText("")
                    self.label.setStyleSheet("background-color: black; color: white;")

    def closeEvent(self, event):
        if self.cap and self.cap.isOpened():
            self.cap.release()
        if hasattr(self, "timer") and self.timer.isActive():
            self.timer.stop()
        if hasattr(self, "recheck_timer") and self.recheck_timer.isActive():
            self.recheck_timer.stop()
        if self.worker is not None:
            self.worker.stop()
            self.worker.join(timeout=1.0)
        event.accept()
