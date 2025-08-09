import cv2
import numpy as np
import psutil
import time
from collections import deque
import os

# --- РЕЖИМ ОТЛАДКИ ПО ФОТО (оставьте '' чтобы работать с камерой) ---
TEST_IMAGE_PATH = r"/mnt/data/photo_2025-08-09_10-29-20 (2).jpg"  # '' для камеры

# --- Конфиг ---
CAM_INDEX = 0
FRAME_W, FRAME_H = 1280, 720
SHOW_FPS = True

GATE_KNOWN_WIDTH_M  = 0.70     # внешняя ширина рамки (м)
ARUCO_MARKER_SIZE_M = 0.10
FOCAL_LENGTH_PX     = 1000.0

HIST_LEN = 120

COL_GATE  = (0, 120, 255)
COL_ARUCO = (0, 255, 0)
COL_TEXT  = (255, 255, 255)
COL_PANEL_BG = (25, 25, 25)
COL_CPU = (0, 255, 255)
COL_RAM = (255, 255, 0)
COL_GPU = (255, 0, 255)
COL_GRID = (60, 60, 60)

# --- Калибровка (если есть calib.npz) ---
def try_load_calib(path='calib.npz'):
    try:
        d = np.load(path)
        return d['camera_matrix'], d['dist_coeffs']
    except Exception:
        return None, None

CAM_MTX, CAM_DIST = try_load_calib()

# --- UI ---
def put_label(img, text, org, bg_color=(0,0,0), fg_color=COL_TEXT, scale=0.6, thickness=1, pad=4):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = org
    cv2.rectangle(img, (x, y - th - pad*2), (x + tw + pad*2, y + pad), bg_color, -1)
    cv2.putText(img, text, (x + pad, y - pad), font, scale, fg_color, thickness, cv2.LINE_AA)

def estimate_distance_from_bbox_width(px_width, known_width_m, focal_px):
    if px_width <= 1:
        return None
    return (known_width_m * focal_px) / float(px_width)

# --- МАСКА КРАСНОГО (настроено под фото: тёплый дневной свет, глянцевый пластик) ---
def red_mask_hsv(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Две дуги красного (нижняя + верхняя), чуть расширены по S/V под зал с окнами
    lower1 = np.array([0,   90,  70], np.uint8)
    upper1 = np.array([12, 255, 255], np.uint8)
    lower2 = np.array([170, 90,  70], np.uint8)
    upper2 = np.array([180,255, 255], np.uint8)

    m = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)

    # Убираем шум, не сливая стойку с маркером
    kernel = np.ones((3,3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  kernel, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)
    return m

# --- Детект "рамок" ворот среди красного ---
def detect_red_gates(frame_bgr):
    """
    Возвращает список словарей:
      {
        "box": np.int32(4,2),
        "bbox": (x,y,w,h),
        "px_width": int,
        "cx": float, "cy": float,
      }, mask
    """
    mask = red_mask_hsv(frame_bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h_img, w_img = frame_bgr.shape[:2]
    min_area = 0.0008 * (w_img * h_img)   # динамический порог площади (~0.08% кадра)
    gates = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        rect = cv2.minAreaRect(cnt)
        (cx, cy), (w, h), _ = rect
        if w < 25 or h < 25:
            continue

        # Прямоугольная форма с отношением сторон не экстремальным (рамка ≈ прямоугольник)
        ar = max(w, h) / (min(w, h) + 1e-6)
        if ar > 3.8:          # слишком вытянуто — похоже на одиночную планку
            continue

        bbox_area = w * h
        if bbox_area <= 0:
            continue

        solidity = float(area) / float(bbox_area)
        # Рамка полая: контурная площадь заметно меньше площади bbox
        if not (0.12 <= solidity <= 0.55):
            continue

        # Толщина планок (оцениваем по соотношению периметра к площади)
        per = cv2.arcLength(cnt, True)
        if per <= 0:
            continue
        thinness = (4.0 * np.pi * area) / (per * per)  # близко к 1 — круг/заливка
        if thinness > 0.35:
            # Слишком "толсто-залитая" фигура (не рамка)
            continue

        box = cv2.boxPoints(rect).astype(np.int32)
        gates.append({
            "box": box,
            "bbox": (int(cx - w/2), int(cy - h/2), int(w), int(h)),
            "px_width": int(max(w, h)),
            "cx": float(cx), "cy": float(cy)
        })

    return gates, mask

def _overlap_1d(a1, a2, b1, b2):
    left = max(a1, b1); right = min(a2, b2)
    return max(0.0, right - left)

# --- Фильтр: считаем воротами только те КРАСНЫЕ объекты, НАД которыми есть ВОРОТА ---
def filter_gates_with_gate_above(gates, min_horiz_overlap_ratio=0.3, min_vertical_gap_px=10, max_vertical_gap_ratio=0.6, frame_h=720):
    kept = []
    max_vertical_gap_px = int(max_vertical_gap_ratio * frame_h)

    for i, g in enumerate(gates):
        x, y, w, h = g["bbox"]
        cx_i, cy_i = g["cx"], g["cy"]
        x1_i, x2_i = x, x + w

        has_above = False
        for j, hgate in enumerate(gates):
            if i == j: 
                continue
            xh, yh, wh, hh = hgate["bbox"]
            cx_j, cy_j = hgate["cx"], hgate["cy"]
            x1_j, x2_j = xh, xh + wh

            # "Ворота выше" — центр по Y меньше на параметр
            if cy_j >= cy_i - min_vertical_gap_px:
                continue

            # Достаточное горизонтальное перекрытие
            overlap = _overlap_1d(x1_i, x2_i, x1_j, x2_j)
            ref_w = float(min(w, wh)) if min(w, wh) > 0 else 1.0
            if (overlap / ref_w) < min_horiz_overlap_ratio:
                continue

            # Не слишком далеко по вертикали
            if (cy_i - cy_j) > max_vertical_gap_px:
                continue

            has_above = True
            break

        if has_above:
            kept.append(g)
    return kept

# --- ArUco ---
def detect_aruco(frame_bgr):
    aruco = cv2.aruco
    dict_ = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

    corners = ids = None
    try:
        params = aruco.DetectorParameters()
        detector = aruco.ArucoDetector(dict_, params)
        corners, ids, _ = detector.detectMarkers(frame_bgr)
    except Exception:
        try:
            params = aruco.DetectorParameters_create()
            corners, ids, _ = aruco.detectMarkers(frame_bgr, dict_, parameters=params)
        except Exception:
            pass

    markers = []
    if ids is not None and len(ids) > 0:
        aruco.drawDetectedMarkers(frame_bgr, corners, ids)
        for i, c in enumerate(corners):
            c = np.array(c, dtype=np.float32).reshape(-1, 2)
            x, y, w, h = cv2.boundingRect(c)
            distance_m = None
            if CAM_MTX is not None and CAM_DIST is not None:
                try:
                    corners_pose = np.array([c.reshape(1, 4, 2)], dtype=np.float32)
                    rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
                        corners_pose, ARUCO_MARKER_SIZE_M, CAM_MTX, CAM_DIST
                    )
                    t = tvecs[0][0]
                    distance_m = float(np.linalg.norm(t))
                    cv2.drawFrameAxes(frame_bgr, CAM_MTX, CAM_DIST, rvecs[0], tvecs[0], ARUCO_MARKER_SIZE_M * 0.5)
                except Exception:
                    distance_m = None
            if distance_m is None:
                px_w = max(w, h)
                distance_m = estimate_distance_from_bbox_width(px_w, ARUCO_MARKER_SIZE_M, FOCAL_LENGTH_PX)

            markers.append({
                "id": int(ids[i][0]),
                "bbox": (int(x), int(y), int(w), int(h)),
                "corners": c,
                "distance_m": distance_m
            })
    return markers

# --- Системные графики ---
def get_gpu_load_percent():
    try:
        import GPUtil
        gpus = GPUtil.getGPUs()
        if not gpus:
            return None
        return float(gpus[0].load * 100.0)
    except Exception:
        return None

def draw_stats_panel(frame, cpu_hist, ram_hist, gpu_hist, x=10, y=10, w=300, h=130):
    cv2.rectangle(frame, (x, y), (x + w, y + h), COL_PANEL_BG, -1)
    for gx in range(x + 40, x + w, 40):
        cv2.line(frame, (gx, y), (x, y + h), COL_GRID, 1)
    for gy in range(y + 20, y + h, 20):
        cv2.line(frame, (x, gy), (x + w, gy), COL_GRID, 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "CPU/RAM/GPU %", (x + 6, y + 16), font, 0.5, COL_TEXT, 1, cv2.LINE_AA)

    gx0, gy0 = x + 6, y + 24
    gh = h - 30
    gw = w - 12

    def draw_series(hist, color):
        if len(hist) < 2:
            return
        pts = []
        for i, v in enumerate(hist):
            px = int(gx0 + (i / (HIST_LEN - 1)) * gw)
            py = int(gy0 + gh - (v / 100.0) * gh)
            pts.append([px, py])
        cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

    draw_series(cpu_hist, COL_CPU)
    draw_series(ram_hist, COL_RAM)
    draw_series(gpu_hist, COL_GPU)

    cpu_now = cpu_hist[-1] if cpu_hist else 0
    ram_now = ram_hist[-1] if ram_hist else 0
    gpu_now = gpu_hist[-1] if gpu_hist else 0
    info = f"CPU {cpu_now:5.1f}%  RAM {ram_now:5.1f}%  GPU {gpu_now:5.1f}%"
    cv2.putText(frame, info, (x + 6, y + h - 6), font, 0.5, COL_TEXT, 1, cv2.LINE_AA)

# --- Главный цикл ---
def main():
    # Отладка на фото
    if TEST_IMAGE_PATH and os.path.isfile(TEST_IMAGE_PATH):
        frame = cv2.imread(TEST_IMAGE_PATH)
        if frame is None:
            print("Не удалось загрузить тестовое изображение.")
            return

        gates_all, mask = detect_red_gates(frame)
        gates = filter_gates_with_gate_above(
            gates_all,
            min_horiz_overlap_ratio=0.35,         # на фото ворота почти по одной линии
            min_vertical_gap_px=8,
            max_vertical_gap_ratio=0.7,
            frame_h=frame.shape[0]
        )

        for g in gates_all:
            cv2.polylines(frame, [g["box"]], True, (70,70,70), 2, cv2.LINE_AA)
        for g in gates:
            cv2.polylines(frame, [g["box"]], True, COL_GATE, 3, cv2.LINE_AA)
            dist = estimate_distance_from_bbox_width(g["px_width"], GATE_KNOWN_WIDTH_M, FOCAL_LENGTH_PX)
            tx, ty = int(np.min(g["box"][:,0])), int(np.min(g["box"][:,1]))
            put_label(frame, f"GATE*: {dist:.2f} m" if dist else "GATE*: n/a", (tx, ty), (30,30,30), COL_GATE)

        markers = detect_aruco(frame)
        for m in markers:
            x,y,w,h = m["bbox"]
            cv2.rectangle(frame, (x,y), (x+w,y+h), COL_ARUCO, 2)
            text = f"ArUco {m['id']}: {m['distance_m']:.2f} m" if m["distance_m"] else f"ArUco {m['id']}: n/a"
            put_label(frame, text, (x, y), (30,30,30), COL_ARUCO)

        cv2.imshow("mask", mask)
        cv2.imshow("result", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # Работа с камерой
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    if FRAME_W and FRAME_H:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    if not cap.isOpened():
        print("Не удалось открыть веб-камеру.")
        return

    cpu_hist = deque([0.0]*HIST_LEN, maxlen=HIST_LEN)
    ram_hist = deque([0.0]*HIST_LEN, maxlen=HIST_LEN)
    gpu_hist = deque([0.0]*HIST_LEN, maxlen=HIST_LEN)

    prev_t = time.time()
    fps = 0.0
    fps_acc = deque(maxlen=10)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Метрики
        cpu = psutil.cpu_percent(interval=None)
        ram = psutil.virtual_memory().percent
        gpu = get_gpu_load_percent() or 0.0
        cpu_hist.append(cpu); ram_hist.append(ram); gpu_hist.append(gpu)

        # Ворота: детект → фильтр "над ним есть ещё ворота"
        gates_all, _ = detect_red_gates(frame)
        gates = filter_gates_with_gate_above(
            gates_all,
            min_horiz_overlap_ratio=0.35,
            min_vertical_gap_px=8,
            max_vertical_gap_ratio=0.7,
            frame_h=frame.shape[0]
        )

        # Рисуем все кандидаты серым тонким — для наглядности
        for g in gates_all:
            cv2.polylines(frame, [g["box"]], True, (70,70,70), 2, cv2.LINE_AA)

        # Итоговые ворота — цветом
        for g in gates:
            cv2.polylines(frame, [g["box"]], True, COL_GATE, 3, cv2.LINE_AA)
            dist = estimate_distance_from_bbox_width(g["px_width"], GATE_KNOWN_WIDTH_M, FOCAL_LENGTH_PX)
            tx, ty = int(np.min(g["box"][:,0])), int(np.min(g["box"][:,1]))
            put_label(frame, f"GATE*: {dist:.2f} m" if dist else "GATE*: n/a", (tx, ty), (30,30,30), COL_GATE)

        # ArUco
        markers = detect_aruco(frame)
        for m in markers:
            x,y,w,h = m["bbox"]
            cv2.rectangle(frame, (x,y), (x+w,y+h), COL_ARUCO, 2)
            text = f"ArUco {m['id']}: {m['distance_m']:.2f} m" if m["distance_m"] else f"ArUco {m['id']}: n/a"
            put_label(frame, text, (x, y), (30,30,30), COL_ARUCO)

        # Панель
        draw_stats_panel(frame, list(cpu_hist), list(ram_hist), list(gpu_hist), x=10, y=10, w=300, h=130)

        # FPS
        now = time.time()
        dt = now - prev_t
        prev_t = now
        if dt > 0:
            fps_acc.append(1.0 / dt)
            fps = sum(fps_acc) / len(fps_acc)
        if SHOW_FPS:
            put_label(frame, f"FPS: {fps:4.1f}", (frame.shape[1]-120, 30), bg_color=(30,30,30))

        cv2.imshow("okak", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
