import argparse
import os
import queue
import threading
import time
from collections import deque

import cv2
import numpy as np
import tensorflow as tf
import websocket

import detect

MODEL_PATH = "model.keras"
LABELS_PATH = "labels.txt"
IMG_SIZE = 224
CONF_THRESHOLD = 0.80
KEEP_THRESHOLD = 0.50
HOLD_SECONDS = 0.80
STABLE_FRAMES = 5
VOTE_WINDOW = 7
BOX_ALPHA_DET = 0.6
BOX_ALPHA_SHOW = 0.4 
IGNORE = {"unknown", "other"}

model = tf.keras.models.load_model(MODEL_PATH)
labels = open(LABELS_PATH).read().split()
if "other" not in labels:
    print("Note: this model has no 'other' class, so it cannot tell an arm/hand from an object.\n"
          "Add photos of your arm/hand/empty table to dataset/other/ and retrain.")


@tf.function(reduce_retracing=True)
def _infer(x):
    return model(x, training=False)


_infer(tf.zeros((1, IMG_SIZE, IMG_SIZE, 3)))   # warm-up so the first frame isn't slow


def letterbox(img, size=IMG_SIZE):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    resized = cv2.resize(img, (nw, nh),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), img.dtype)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def classify_batch(crops, apply_threshold=True):
    if not crops:
        return []
    batch = np.stack([cv2.cvtColor(letterbox(c), cv2.COLOR_BGR2RGB) for c in crops])
    probs = _infer(tf.constant(batch.astype("float32"))).numpy()
    out = []
    for p in probs:
        i = int(np.argmax(p))
        conf = float(p[i])
        if apply_threshold and conf < CONF_THRESHOLD:
            out.append(("unknown", conf))
        else:
            out.append((labels[i], conf))
    return out


def classify(image_bgr):
    return classify_batch([image_bgr])[0]


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def best_detection(frame, localizer, track_bbox=None):
    cands = localizer.candidates(frame)
    if not cands:
        return None
    results = classify_batch([detect.crop_square(frame, bbox) for _, bbox in cands],
                             apply_threshold=False)
    best = None
    for (contour, bbox), (label, conf) in zip(cands, results):
        if label in IGNORE:
            continue
        on_track = track_bbox is not None and iou(bbox, track_bbox) > 0.3
        if conf < (KEEP_THRESHOLD if on_track else CONF_THRESHOLD):
            continue
        score = conf + (0.15 if on_track else 0.0)
        if best is None or score > best[0]:
            best = (score, label, conf, contour, bbox)
    if best is None:
        return None
    _, label, conf, contour, bbox = best
    if contour is None:
        contour = localizer.outline(frame, bbox)
    return label, conf, contour, bbox


def _resample(poly, n=48):
    pts = poly.reshape(-1, 2).astype(np.float32)
    if len(pts) < 3:
        return None
    k = np.lexsort((pts[:, 0], pts[:, 1]))[0]
    pts = np.roll(pts, -k, axis=0)
    closed = np.vstack([pts, pts[:1]])
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    if cum[-1] < 1e-3:
        return None
    t = np.linspace(0, cum[-1], n, endpoint=False)
    return np.stack([np.interp(t, cum, closed[:, 0]), np.interp(t, cum, closed[:, 1])], axis=1)


def _relative_hull(contour, bbox):
    pts = _resample(cv2.convexHull(contour))
    if pts is None:
        return None
    x, y, w, h = bbox
    return (pts - np.array([x, y], np.float32)) / np.array([max(w, 1), max(h, 1)], np.float32)


class Tracker:
    def __init__(self, hold=HOLD_SECONDS):
        self.hold = hold
        self.dt = 0.3
        self.prev = None
        self.lock = threading.Lock()
        self._clear()

    def _hold(self):
        return max(self.hold, 3.0 * self.dt)

    def _clear(self):
        self.votes = deque(maxlen=VOTE_WINDOW)
        self.target = None
        self.shown = None
        self.rel = None
        self.shown_label = None
        self.last_seen = 0.0

    def reset(self):
        with self.lock:
            self._clear()

    def target_bbox(self):
        with self.lock:
            return None if self.target is None else tuple(float(v) for v in self.target)

    def update(self, found):
        now = time.time()
        with self.lock:
            if self.prev is not None:
                self.dt = 0.8 * self.dt + 0.2 * min(now - self.prev, 2.0)
            self.prev = now
            if found is None:
                if self.target is not None and now - self.last_seen > self._hold():
                    self._clear()
                return
            label, conf, contour, bbox = found
            new = np.array(bbox, np.float32)
            if self.target is not None and iou(self.target, new) < 0.2:
                self._clear()
            if self.target is None:
                self.target, self.shown = new.copy(), new.copy()
            else:
                self.target = BOX_ALPHA_DET * new + (1 - BOX_ALPHA_DET) * self.target
            self.votes.append((label, conf))
            self.last_seen = now
            if contour is not None:
                rel = _relative_hull(contour, bbox)
                if rel is not None:
                    self.rel = rel if self.rel is None else 0.6 * rel + 0.4 * self.rel

    def snapshot(self):
        now = time.time()
        with self.lock:
            if self.target is None:
                return None
            if now - self.last_seen > self._hold():
                self._clear()
                return None
            self.shown = self.shown + BOX_ALPHA_SHOW * (self.target - self.shown)
            sums = {}
            for lab, c in self.votes:
                sums[lab] = sums.get(lab, 0.0) + c
            top = max(sums, key=sums.get)
            cur = self.shown_label
            if cur is None or cur not in sums or (top != cur and sums[top] > 1.3 * sums[cur]):
                cur = top
            self.shown_label = label = cur
            conf = float(np.mean([c for lab, c in self.votes if lab == label]))
            recent = [lab for lab, _ in list(self.votes)[-STABLE_FRAMES:]]
            confirmed = len(recent) == STABLE_FRAMES and all(lab == label for lab in recent)
            x, y, w, h = [float(v) for v in self.shown]
            contour = None
            if self.rel is not None:
                pts = self.rel * np.array([w, h], np.float32) + np.array([x, y], np.float32)
                contour = pts.astype(np.int32).reshape(-1, 1, 2)
            return dict(label=label, conf=conf,
                        bbox=(int(x), int(y), max(1, int(w)), max(1, int(h))),
                        contour=contour, confirmed=confirmed)


class Worker(threading.Thread):
    def __init__(self, localizer, tracker):
        super().__init__(daemon=True)
        self.localizer = localizer
        self.tracker = tracker
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.frame = None
        self.fps = 0.0
        self.running = True

    def submit(self, frame):
        with self.lock:
            self.frame = frame
        self.wake.set()

    def run(self):
        last = time.time()
        while self.running:
            self.wake.wait(0.5)
            self.wake.clear()
            with self.lock:
                frame, self.frame = self.frame, None
            if frame is None:
                continue
            if self.localizer.needs_background and self.localizer.background is None:
                found = None
            else:
                found = best_detection(frame, self.localizer, self.tracker.target_bbox())
            self.tracker.update(found)
            now = time.time()
            self.fps = 0.8 * self.fps + 0.2 / max(now - last, 1e-6)
            last = now


class WirelessCamStream:
    """Reads the phone's IP Webcam MJPEG stream in a background thread to prevent lag."""
    def __init__(self, url):
        self.cap = cv2.VideoCapture(url)
        self.lock = threading.Lock()
        self.ok, self.frame = self.cap.read()
        self.running = True
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.ok, self.frame = ok, frame
            else:
                time.sleep(0.05)

    def read(self):
        with self.lock:
            return self.ok, (None if self.frame is None else self.frame.copy())

    def release(self):
        self.running = False
        self.cap.release()


class RobotController:
    """WebSocket controller with a background receiver for ESP32 acknowledgements.

    Expected ESP32 messages back to the PC:
      GRABBED, RELEASED, REVERSE_DONE
    """
    def __init__(self, ws_url):
        self.ws_url = ws_url
        self.ws = None
        self.last_cmd = None
        self.last_send_time = 0.0
        self.send_lock = threading.Lock()
        self.events = queue.Queue()
        self.running = threading.Event()
        self.receiver = None
        self.connect()

    def connect(self):
        try:
            self.ws = websocket.create_connection(self.ws_url, timeout=2)
            self.ws.settimeout(0.25)
            self.running.set()
            self.receiver = threading.Thread(target=self._receive_loop, daemon=True)
            self.receiver.start()
            print(f"Connected to ESP32 controller at {self.ws_url}")
        except Exception as e:
            print(f"ESP32 controller not connected ({e}) - vision only; robot will not move")
            self.ws = None

    def _receive_loop(self):
        while self.running.is_set() and self.ws:
            try:
                message = self.ws.recv()
                if message:
                    message = str(message).strip()
                    print(f"[ESP32 EVENT] <- {message}")
                    self.events.put(message)
            except websocket.WebSocketTimeoutException:
                continue
            except Exception as e:
                if self.running.is_set():
                    print(f"ESP32 connection lost while receiving: {e}")
                self.ws = None
                break

    def poll_events(self):
        result = []
        while True:
            try:
                result.append(self.events.get_nowait())
            except queue.Empty:
                return result

    def send(self, cmd, force=False):
        now = time.time()
        # Motor updates are limited to 10 per second. STOP and action commands
        # are never delayed by this limit.
        if cmd.startswith("DRIVE:") and now - self.last_send_time < 0.10:
            return
        if not force and cmd == self.last_cmd:
            return

        self.last_cmd = cmd
        self.last_send_time = now
        print(f"[ESP32 CMD] -> {cmd}")
        if self.ws:
            try:
                with self.send_lock:
                    self.ws.send(cmd)
            except Exception as e:
                print(f"Could not send command to ESP32: {e}")
                self.ws = None

    def close(self):
        self.send("STOP", force=True)
        self.running.clear()
        if self.ws:
            try:
                self.ws.close()
            except Exception:
                pass
        if self.receiver and self.receiver.is_alive():
            self.receiver.join(timeout=1)


def run_image(path, localizer):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Could not read {path}")
    found = best_detection(img, localizer)
    if found is None:
        print("No object found (nothing detected, or it was classed as other/unsure).")
        return
    label, conf, contour, bbox = found
    print(f"{label} ({conf:.0%})")
    detect.draw_detection(img, contour, bbox, f"{label} {conf:.0%}", label, True)
    out = os.path.splitext(path)[0] + "_labeled.jpg"
    cv2.imwrite(out, img)
    print(f"Saved {out}")


def open_camera(index):
    cap = None
    if os.name == "nt":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


# Autonomous cycle states
SEARCH_OBJECT = "SEARCH_OBJECT"
APPROACH_OBJECT = "APPROACH_OBJECT"
WAIT_GRAB = "WAIT_GRAB"
SEARCH_QR = "SEARCH_QR"
APPROACH_QR = "APPROACH_QR"
WAIT_RELEASE = "WAIT_RELEASE"
REVERSE = "REVERSE"


def box_area_ratio(bbox, frame_shape):
    """Return the object's bounding-box area divided by the full image area."""
    _, _, w, h = bbox
    frame_h, frame_w = frame_shape[:2]
    return (max(0, w) * max(0, h)) / float(max(1, frame_w * frame_h))


def decode_qr_codes(frame, qr_detector):
    """Decode visible QR codes without running two decoders on every miss.

    OpenCV's multi-code decoder is used when available. The single-code
    fallback is used only when the multi-code API is unavailable/raises,
    not whenever a frame contains no decodable QR code.
    """
    detections = []

    def add_detection(decoded_text, raw_polygon):
        text = str(decoded_text).strip()
        if not text or raw_polygon is None:
            return
        polygon = np.asarray(raw_polygon, dtype=np.float32).reshape(-1, 2)
        if len(polygon) < 4:
            return
        area = abs(cv2.contourArea(polygon))
        frame_h, frame_w = frame.shape[:2]
        area_ratio = area / float(max(1, frame_h * frame_w))
        center_x = float(np.mean(polygon[:, 0]))
        detections.append((text, center_x, area_ratio, polygon.astype(np.int32)))

    try:
        ok, decoded_info, points, _ = qr_detector.detectAndDecodeMulti(frame)
    except (AttributeError, cv2.error):
        # Compatibility fallback only if this OpenCV build cannot run the
        # multi-code API. Do not call this again on ordinary no-QR frames.
        try:
            decoded_text, points, _ = qr_detector.detectAndDecode(frame)
        except cv2.error:
            return detections
        if decoded_text and points is not None:
            add_detection(decoded_text, points)
        return detections

    if ok and points is not None:
        points_array = np.asarray(points)
        if points_array.ndim == 4 and points_array.shape[0] == 1:
            points_array = points_array[0]
        for decoded_text, raw_polygon in zip(decoded_info, points_array):
            add_detection(decoded_text, raw_polygon)

    return detections


class QRWorker(threading.Thread):
    """Decode QR codes in the background, keeping only the newest camera frame."""
    def __init__(self, qr_detector, scan_interval=0.12):
        super().__init__(daemon=True)
        self.qr_detector = qr_detector
        self.scan_interval = max(0.0, float(scan_interval))
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stop_event = threading.Event()
        self.latest_frame = None
        self.generation = 0
        self.detections = []
        self.result_id = 0
        self.result_time = 0.0
        self.fps = 0.0
        self.running = True
        self.last_scan_time = 0.0
        self.previous_scan_finished = 0.0

    def submit(self, frame):
        """Queue the newest frame; older unprocessed frames are overwritten."""
        with self.lock:
            if not self.running:
                return
            # Camera.read() supplies a fresh frame array each loop and the
            # main thread never mutates it, so keep the reference instead of
            # copying several megabytes on every displayed frame.
            self.latest_frame = frame
            self.wake.set()

    def snapshot(self):
        """Return the most recently completed scan and its sequence number."""
        with self.lock:
            return list(self.detections), self.result_id, self.result_time

    def reset(self):
        """Discard old results/frames when beginning a new QR destination search."""
        with self.lock:
            self.generation += 1
            self.latest_frame = None
            self.detections = []
            self.result_id += 1
            self.result_time = 0.0
            self.wake.clear()
            return self.result_id

    def stop(self):
        self.running = False
        self.stop_event.set()
        self.wake.set()

    def run(self):
        while self.running:
            self.wake.wait(timeout=0.25)
            if not self.running:
                break

            with self.lock:
                frame = self.latest_frame
                generation = self.generation
                self.latest_frame = None
                self.wake.clear()

            if frame is None:
                continue

            # Enforce the scan interval without blocking the camera/display
            # thread. Frames submitted during this wait overwrite older ones.
            elapsed = time.monotonic() - self.last_scan_time
            remaining = self.scan_interval - elapsed
            if remaining > 0 and self.stop_event.wait(remaining):
                break
            if not self.running:
                break

            with self.lock:
                # Prefer the newest frame accumulated while waiting. A reset
                # changes generation so an in-flight scan from the old target
                # can never become the result for the next destination.
                if generation != self.generation:
                    generation = self.generation
                    frame = self.latest_frame
                    self.latest_frame = None
                elif self.latest_frame is not None:
                    frame = self.latest_frame
                    self.latest_frame = None
                self.wake.clear()

            if frame is None:
                continue

            scan_started = time.monotonic()
            try:
                detections = decode_qr_codes(frame, self.qr_detector)
            except Exception as exc:
                print(f"QR worker error: {exc}")
                detections = []
            scan_finished = time.monotonic()
            self.last_scan_time = scan_finished
            if self.previous_scan_finished:
                scan_period = max(scan_finished - self.previous_scan_finished, 1e-6)
                self.fps = 0.8 * self.fps + 0.2 / scan_period
            else:
                self.fps = 1.0 / max(scan_finished - scan_started, 1e-6)
            self.previous_scan_finished = scan_finished

            with self.lock:
                if generation == self.generation:
                    self.detections = detections
                    self.result_id += 1
                    self.result_time = scan_finished


def target_qr_info(qr_detections, expected_text):
    """Return (center_x, area_ratio, polygon) for only the assigned QR code.

    QR text comparison ignores letter case and surrounding whitespace. All
    other QR codes are deliberately ignored for the currently carried object.
    """
    expected = str(expected_text).strip().casefold()
    for text, center_x, area_ratio, polygon in qr_detections:
        if text.strip().casefold() == expected:
            return center_x, area_ratio, polygon
    return None


# Fixed movement outputs requested for this robot. These are applied whenever
# a wheel is commanded to move; STOP still commands both motors to 0%.
LEFT_MOTOR_FIXED_SPEED = 100   # Motor A / left wheel
RIGHT_MOTOR_FIXED_SPEED = 95   # Motor B / right wheel


def drive_toward_target(cx, frame_width, center_tolerance):
    """Create a steering command using fixed wheel speeds.

    The robot uses 100% on the left motor and 95% on the right motor for every
    non-zero DRIVE command. Steering changes wheel direction, not magnitude.
    Both values are inverted because the physical motors are mounted/wired
    opposite to the Python controller's logical forward convention.
    """
    horizontal_error = (float(cx) - frame_width / 2.0) / max(1.0, frame_width / 2.0)

    if abs(horizontal_error) > center_tolerance:
        # Pivot toward the target while keeping the fixed motor magnitudes.
        direction = 1 if horizontal_error > 0 else -1
        left = direction * LEFT_MOTOR_FIXED_SPEED
        right = -direction * RIGHT_MOTOR_FIXED_SPEED
    else:
        # Target is centered: drive straight at the fixed motor magnitudes.
        left = LEFT_MOTOR_FIXED_SPEED
        right = RIGHT_MOTOR_FIXED_SPEED

    # Invert both directions to compensate for the physical motor orientation.
    left = -left
    right = -right

    return f"DRIVE:{left}:{right}"


def main():
    global CONF_THRESHOLD, KEEP_THRESHOLD
    ap = argparse.ArgumentParser(
        description="Vision-guided sorter: grab bottle/can/ball/box, find its assigned QR destination, release, and repeat."
    )
    ap.add_argument("image", nargs="?")
    ap.add_argument("--mode", default="yolo", choices=["yolo", "auto", "background", "none"])
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--cam-url", default="http://192.168.1",
                    help="Phone IP Webcam stream URL (pass '' to use local webcam)")
    ap.add_argument("--esp-ip", default="ws://192.168.1.51:81/",
                    help="Regular ESP32 WebSocket URL")
    # Exact text stored inside each destination QR code. The defaults assume
    # the QR payloads are simply BOTTLE, CAN, BALL, and BOX. Override these
    # options when your printed QR codes contain different text.
    ap.add_argument("--qr-bottle", default="BOTTLE",
                    help="QR payload assigned to bottle objects")
    ap.add_argument("--qr-can", default="CAN",
                    help="QR payload assigned to can objects")
    ap.add_argument("--qr-ball", default="BALL",
                    help="QR payload assigned to ball objects")
    ap.add_argument("--qr-box", default="BOX",
                    help="QR payload assigned to box objects")
    ap.add_argument("--conf", type=float, default=CONF_THRESHOLD,
                    help="classifier confidence needed to start tracking a new object (0-1)")
    ap.add_argument("--keep-conf", type=float, default=KEEP_THRESHOLD,
                    help="confidence needed to KEEP tracking an object (lower = steadier)")
    ap.add_argument("--hold", type=float, default=HOLD_SECONDS,
                    help="seconds to keep the outline after the object was last seen")
    ap.add_argument("--det-conf", type=float, default=detect.YOLO_CONF,
                    help="minimum detector confidence for candidate boxes (yolo mode)")
    ap.add_argument("--imgsz", type=int, default=detect.YOLO_IMGSZ,
                    help="detector input size; smaller is faster (e.g. 320)")
    ap.add_argument("--no-refine", action="store_true", help="box only, skip the GrabCut outline (faster)")

    # Camera-based approach calibration. These values must be tuned for the
    # camera mounting, object size, and desired stopping distance.
    ap.add_argument("--object-stop-area", type=float, default=0.18,
                    help="object bbox/frame area ratio at which the robot should stop and grab")
    ap.add_argument("--qr-stop-area", type=float, default=0.10,
                    help="QR polygon/frame area ratio at which the robot should stop and release")
    ap.add_argument("--center-tolerance", type=float, default=0.10,
                    help="allowed horizontal target offset, normalized from 0 to 1")
    ap.add_argument("--near-frames", type=int, default=5,
                    help="consecutive centered/near frames required before an action")
    # Drive magnitudes are fixed in drive_toward_target(): left 100%, right 95%.
    ap.add_argument("--action-timeout", type=float, default=12.0,
                    help="seconds to wait for an ESP32 action-complete acknowledgement")
    ap.add_argument("--qr-scan-interval", type=float, default=0.12,
                    help="minimum seconds between QR scans; 0.12 is about 8 scans/second")
    args = ap.parse_args()

    qr_codes = {
        "bottle": args.qr_bottle.strip(),
        "can": args.qr_can.strip(),
        "ball": args.qr_ball.strip(),
        "box": args.qr_box.strip(),
    }
    if any(not value for value in qr_codes.values()):
        raise SystemExit("All four QR payloads must be non-empty.")
    normalized_qr_values = [value.casefold() for value in qr_codes.values()]
    if len(set(normalized_qr_values)) != len(normalized_qr_values):
        raise SystemExit("Each object type must have a different QR payload.")
    if not (0 < args.object_stop_area <= 1 and 0 < args.qr_stop_area <= 1):
        raise SystemExit("Stop-area values must be greater than 0 and at most 1.")
    if args.qr_scan_interval < 0:
        raise SystemExit("QR scan interval cannot be negative.")

    CONF_THRESHOLD = args.conf
    KEEP_THRESHOLD = min(args.keep_conf, args.conf)

    mode = args.mode
    if args.image and mode in ("auto", "background"):
        mode = "auto"
    localizer = detect.Localizer(mode, refine=not args.no_refine,
                                 det_conf=args.det_conf, imgsz=args.imgsz)
    if args.image and localizer.mode == "background":
        localizer = detect.Localizer("none")
    if args.image:
        return run_image(args.image, localizer)

    cap = WirelessCamStream(args.cam_url) if args.cam_url else open_camera(args.camera)
    if cap is None:
        raise SystemExit("Could not open camera. Try --camera 1 or check --cam-url.")

    robot = RobotController(args.esp_ip)
    if robot.ws is None:
        cap.release()
        raise SystemExit("ESP32 is not connected. Check --esp-ip and the ESP32 WebSocket server.")

    if localizer.needs_background:
        print("Clear the sorting area and press 'b' to save the background. 'q' quits.")

    print("Autonomous cycle started. Press Q to stop.")
    print("During QR search, only the code assigned to the detected object is followed.")
    print("Object-to-destination QR mapping:")
    for object_name, qr_text in qr_codes.items():
        print(f"  {object_name} -> {qr_text}")
    print("ESP32 must support SEARCH_OBJECT, SEARCH_QR, DRIVE, STOP, GRAB, RELEASE, and REVERSE.")
    print("ESP32 must reply with GRABBED, RELEASED, and REVERSE_DONE when each action finishes.")

    tracker = Tracker(hold=args.hold)
    worker = Worker(localizer, tracker)
    worker.start()
    qr_detector = cv2.QRCodeDetector()
    qr_worker = QRWorker(qr_detector, scan_interval=args.qr_scan_interval)
    qr_worker.start()

    # QR results are published by qr_worker. The main thread only reads the
    # latest completed result and never waits for QR decoding to finish.
    cached_qr_detections = []
    last_qr_result_id = qr_worker.snapshot()[1]
    qr_scan_due = False

    state = SEARCH_OBJECT
    state_since = time.time()
    near_frames = 0
    selected_object_label = None
    destination_qr_text = None
    action_timeout_reported = False
    cam_fps, last = 0.0, time.time()

    def change_state(new_state, command=None):
        nonlocal state, state_since, near_frames, action_timeout_reported
        nonlocal cached_qr_detections, last_qr_result_id
        if new_state != state:
            print(f"[STATE] {state} -> {new_state}")
            state = new_state
            state_since = time.time()
            near_frames = 0
            action_timeout_reported = False
            if new_state == SEARCH_QR:
                # A new carried object gets a clean QR search. This also
                # invalidates any QR scan that was still running for the prior
                # destination.
                cached_qr_detections = []
                last_qr_result_id = qr_worker.reset()
        if command:
            robot.send(command, force=True)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            # Run the YOLO/localizer worker only while looking for or following
            # an object. It is intentionally idle during QR search, servo
            # actions, and reversing to avoid wasting CPU on irrelevant frames.
            object_tracking_active = state in (SEARCH_OBJECT, APPROACH_OBJECT)
            if object_tracking_active:
                worker.submit(frame)
                snap = tracker.snapshot()
            else:
                snap = None

            view = frame.copy()
            frame_h, frame_w = frame.shape[:2]
            status = state

            # Handle completion messages from the ESP32. The Python program
            # deliberately waits for these before starting the next movement.
            for event in robot.poll_events():
                if state == WAIT_GRAB and event == "GRABBED":
                    tracker.reset()
                    if selected_object_label in qr_codes:
                        destination_qr_text = qr_codes[selected_object_label]
                        change_state(SEARCH_QR, "SEARCH_QR")
                    else:
                        robot.send("STOP", force=True)
                        print("ERROR: grabbed object has no configured QR destination.")
                elif state == WAIT_RELEASE and event == "RELEASED":
                    change_state(REVERSE, "REVERSE")
                elif state == REVERSE and event == "REVERSE_DONE":
                    tracker.reset()
                    selected_object_label = None
                    destination_qr_text = None
                    change_state(SEARCH_OBJECT, "SEARCH_OBJECT")
                elif event.startswith("ERROR"):
                    robot.send("STOP", force=True)
                    print(f"ESP32 reported an error: {event}")

            # QR scans run asynchronously. Submitting a frame is non-blocking;
            # the QR worker keeps only the latest frame while scanning.
            if state in (SEARCH_QR, APPROACH_QR):
                qr_worker.submit(frame)
                qr_results, qr_result_id, _ = qr_worker.snapshot()
                qr_scan_due = qr_result_id != last_qr_result_id
                if qr_scan_due:
                    cached_qr_detections = qr_results
                    last_qr_result_id = qr_result_id
            else:
                qr_scan_due = False

            if localizer.needs_background and localizer.background is None:
                status = "SAVE BACKGROUND: press B"
                robot.send("STOP")
                cv2.putText(view, status, (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 200, 255), 2)

            elif state == SEARCH_OBJECT:
                if snap is None:
                    status = "SEARCHING FOR OBJECT"
                    robot.send("SEARCH_OBJECT")
                else:
                    detect.draw_detection(view, snap["contour"], snap["bbox"],
                                          f"{snap['label']} {snap['conf']:.0%}",
                                          snap["label"], snap["confirmed"])
                    status = f"OBJECT CANDIDATE: {snap['label']}"
                    if snap["confirmed"]:
                        object_key = str(snap["label"]).strip().casefold()
                        if object_key in qr_codes:
                            # Lock the category so the matching destination QR
                            # is selected after the grab has been confirmed.
                            selected_object_label = object_key
                            destination_qr_text = qr_codes[object_key]
                            change_state(APPROACH_OBJECT, "STOP")
                        else:
                            # Do not grab objects that have no destination bin.
                            status = f"IGNORING UNASSIGNED OBJECT: {snap['label']}"
                            robot.send("SEARCH_OBJECT")
                    else:
                        # Briefly stop the sweep while the model confirms the
                        # candidate over its stable-frame window.
                        robot.send("STOP")

            elif state == APPROACH_OBJECT:
                if snap is None:
                    # Target was lost. Clear its destination assignment and
                    # resume a full search sweep.
                    selected_object_label = None
                    destination_qr_text = None
                    change_state(SEARCH_OBJECT, "SEARCH_OBJECT")
                    status = "OBJECT LOST - SEARCHING"
                else:
                    detect.draw_detection(view, snap["contour"], snap["bbox"],
                                          f"{snap['label']} {snap['conf']:.0%}",
                                          snap["label"], snap["confirmed"])
                    if not snap["confirmed"]:
                        robot.send("STOP")
                        near_frames = 0
                        status = "REACQUIRING OBJECT"
                    else:
                        x, y, w, h = snap["bbox"]
                        cx = x + w / 2.0
                        area_ratio = box_area_ratio(snap["bbox"], frame.shape)
                        centered = abs((cx - frame_w / 2.0) / max(1.0, frame_w / 2.0)) <= args.center_tolerance
                        close = area_ratio >= args.object_stop_area

                        if centered and close:
                            near_frames += 1
                            robot.send("STOP")
                            status = f"OBJECT CLOSE - {near_frames}/{args.near_frames}"
                        else:
                            near_frames = 0
                            robot.send(drive_toward_target(
                                cx, frame_w, args.center_tolerance
                            ))
                            status = f"APPROACH OBJECT ({area_ratio:.3f})"

                        if near_frames >= args.near_frames:
                            change_state(WAIT_GRAB, "GRAB")
                            status = "GRABBING OBJECT"

            elif state == SEARCH_QR:
                # This branch consumes cached results only; QR decoding happens
                # on qr_worker and cannot stall video playback.
                visible_qrs = cached_qr_detections
                qr = target_qr_info(visible_qrs, destination_qr_text) if destination_qr_text else None
                for qr_text, _, _, qr_polygon in visible_qrs:
                    is_expected = (destination_qr_text is not None and
                                   qr_text.strip().casefold() == destination_qr_text.casefold())
                    cv2.polylines(view, [qr_polygon.reshape(-1, 1, 2)], True,
                                  (0, 255, 0) if is_expected else (0, 165, 255), 2)

                if qr is None:
                    status = (f"IGNORING OTHER QR - NEED {destination_qr_text}"
                              if visible_qrs else f"SEARCHING FOR QR: {destination_qr_text}")
                    robot.send("SEARCH_QR")
                else:
                    # Only act on a newly scanned result, not the cached result
                    # repeatedly while waiting for the next QR scan.
                    if qr_scan_due:
                        robot.send("STOP")
                        change_state(APPROACH_QR, "STOP")
                        status = f"FOUND {destination_qr_text} QR"
                    else:
                        status = f"FOUND {destination_qr_text} QR - TRACKING"

            elif state == APPROACH_QR:
                # Freshness is tracked by the QR worker's result sequence ID.
                visible_qrs = cached_qr_detections
                qr = target_qr_info(visible_qrs, destination_qr_text) if destination_qr_text else None
                for qr_text, _, _, qr_polygon in visible_qrs:
                    is_expected = (destination_qr_text is not None and
                                   qr_text.strip().casefold() == destination_qr_text.casefold())
                    cv2.polylines(view, [qr_polygon.reshape(-1, 1, 2)], True,
                                  (0, 255, 0) if is_expected else (0, 165, 255), 2)

                if qr is None:
                    # Do not abandon the target based on an old cached frame;
                    # only a fresh QR scan can confirm that it was lost.
                    if qr_scan_due:
                        robot.send("STOP")
                        change_state(SEARCH_QR, "SEARCH_QR")
                        status = f"ASSIGNED QR LOST - SEARCHING FOR {destination_qr_text}"
                    else:
                        status = f"WAITING FOR QR SCAN: {destination_qr_text}"
                elif qr_scan_due:
                    cx, area_ratio, polygon = qr
                    centered = abs((cx - frame_w / 2.0) / max(1.0, frame_w / 2.0)) <= args.center_tolerance
                    close = area_ratio >= args.qr_stop_area

                    if centered and close:
                        near_frames += 1
                        robot.send("STOP")
                        status = f"QR REACHED - {near_frames}/{args.near_frames}"
                    else:
                        near_frames = 0
                        robot.send(drive_toward_target(
                            cx, frame_w, args.center_tolerance
                        ))
                        status = f"APPROACH {destination_qr_text} QR ({area_ratio:.3f})"

                    if near_frames >= args.near_frames:
                        # Latch arrival: WAIT_RELEASE and REVERSE do not decode
                        # or react to QR codes, so the same marker cannot
                        # repeatedly trigger the release action.
                        change_state(WAIT_RELEASE, "RELEASE")
                        status = "DESTINATION REACHED - RELEASING ITEM"
                else:
                    status = f"APPROACHING {destination_qr_text} QR - TRACKING"

            elif state in (WAIT_GRAB, WAIT_RELEASE, REVERSE):
                robot.send("STOP") if state != REVERSE else None
                status = {
                    WAIT_GRAB: "WAITING FOR GRABBED ACK",
                    WAIT_RELEASE: "WAITING FOR RELEASED ACK",
                    REVERSE: "REVERSING - WAITING FOR REVERSE_DONE",
                }[state]
                if time.time() - state_since > args.action_timeout:
                    if not action_timeout_reported:
                        print(f"ERROR: timed out waiting in state {state}. Robot stopped; check ESP32 acknowledgement.")
                        action_timeout_reported = True
                    robot.send("STOP", force=True)

            now = time.time()
            cam_fps = 0.9 * cam_fps + 0.1 / max(now - last, 1e-6)
            last = now
            cv2.putText(view, status, (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255), 2)
            cv2.putText(view,
                        f"cam {cam_fps:.0f} fps | det {worker.fps:.1f}/s | qr {qr_worker.fps:.1f}/s",
                        (10, view.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1)
            cv2.imshow("autonomous_robot", view)
            # Keep GUI event handling on the main thread, immediately after
            # presenting the newest frame.
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("b") and localizer.needs_background:
                localizer.set_background(frame)
                tracker.reset()
                print("Background saved.")

    finally:
        robot.send("STOP", force=True)
        worker.running = False
        worker.wake.set()
        worker.join(timeout=2)
        qr_worker.stop()
        qr_worker.join(timeout=2)
        cap.release()
        robot.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()