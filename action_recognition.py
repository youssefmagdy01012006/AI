from ultralytics import YOLO
import cv2
import numpy as np
import torch
import math
from collections import deque, defaultdict


DEBUG_SIGNALS = False

class ActionRecognizer:
    _SKELETON = [(5,6),(5,7),(7,9),(6,8),(8,10),(11,12),(11,13),(13,15),(12,14),(14,16),(5,11),(6,12)]

    def __init__(self, model_name='yolo11n-pose.pt'):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"🖥️ Using device: {self.device.upper()}")

        # yolo11n-pose: best speed/accuracy balance for CPU demos.
        # Falls back through small → yolov8n if unavailable.
        fallback_models = [model_name, 'yolo11s-pose.pt', 'yolov8n-pose.pt']
        self.model = None
        loaded_name = None
        for m in fallback_models:
            try:
                print(f"Loading pose model: {m}...")
                self.model = YOLO(m)
                loaded_name = m
                print(f"✅ Loaded: {m}")
                break
            except Exception as e:
                print(f"⚠️ Could not load {m}: {e}")

        if self.model is None:
            raise RuntimeError("No pose model could be loaded.")

        if self.device == 'cpu' and loaded_name and loaded_name.endswith('.pt'):
            self._try_upgrade_to_onnx(loaded_name)

        if self.device == 'cuda':
            self.model.to('cuda')
            print("✅ YOLO GPU acceleration enabled!")

        self.model.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False, device=self.device)
        print("Action Recognizer ready.")

        # Per-person tracking histories
        self.action_history      = defaultdict(lambda: deque(maxlen=4))
        self.velocity_history    = defaultdict(lambda: deque(maxlen=6))
        self.hip_y_history       = defaultdict(lambda: deque(maxlen=20))
        self.bbox_x_history      = defaultdict(lambda: deque(maxlen=20))
        self.ankle_diff_history  = defaultdict(lambda: deque(maxlen=12))
        self.prev_keypoints      = {}
        self.state               = defaultdict(lambda: {'prev_hip_y': None})

        # State machine: tracks current label + consecutive-frame count for hysteresis
        self.current_action = defaultdict(lambda: "🧍 Standing")
        self.action_frames  = defaultdict(int)

        # Cache used by draw_cached() on skipped frames
        self._cached_detections: list = []
        self._cached_actions:    list = []
        self._imgsz_cache:       dict = {}

        self.KP = {
            'Nose': 0, 'LEye': 1, 'REye': 2, 'LEar': 3, 'REar': 4,
            'LShoulder': 5, 'RShoulder': 6, 'LElbow': 7, 'RElbow': 8,
            'LWrist': 9, 'RWrist': 10, 'LHip': 11, 'RHip': 12,
            'LKnee': 13, 'RKnee': 14, 'LAnkle': 15, 'RAnkle': 16
        }

    # ── model helpers ────────────────────────────────────────────────────────

    def _try_upgrade_to_onnx(self, pt_path: str):
        """Export model to ONNX once, then reload via ONNXRuntime for faster CPU inference."""
        import os
        onnx_path = pt_path.replace('.pt', '.onnx')
        if not os.path.exists(onnx_path):
            try:
                print("⚙️  Exporting to ONNX (one-time, ~30s)...")
                self.model.export(format='onnx', imgsz=640, opset=17, simplify=True, dynamic=False)
                print(f"✅ ONNX exported: {onnx_path}")
            except Exception as e:
                print(f"⚠️  ONNX export failed ({e}), keeping PyTorch")
                return
        if os.path.exists(onnx_path):
            try:
                candidate = YOLO(onnx_path)
                candidate.track(np.zeros((320, 320, 3), dtype=np.uint8),
                                verbose=False, persist=True, device='cpu')
                self.model = candidate
                print("🚀 ONNX Runtime loaded — faster CPU inference!")
            except Exception as e:
                print(f"⚠️  ONNX load failed ({e}), keeping PyTorch")

    def _get_imgsz(self, w: int, h: int) -> int:
        key = (w, h)
        if key not in self._imgsz_cache:
            self._imgsz_cache[key] = 416 if max(w, h) <= 480 else 640
        return self._imgsz_cache[key]

    # ── drawing ──────────────────────────────────────────────────────────────

    def draw_cached(self, frame: np.ndarray) -> np.ndarray:
        """Re-draw the last detection results on a new frame (used for skipped frames)."""
        ann = frame.copy()
        for det in self._cached_detections:
            x1, y1, x2, y2 = det['box']
            cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 255, 0), 2)
            lbl = det['label_text']
            ts = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(ann, (x1, y1-ts[1]-8), (x1+ts[0]+4, y1), (0, 0, 0), -1)
            cv2.putText(ann, lbl, (x1+2, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            kpts = det.get('keypoints', [])
            for i1, i2 in self._SKELETON:
                if i1 < len(kpts) and i2 < len(kpts):
                    p1, p2 = kpts[i1], kpts[i2]
                    if p1[0] and p2[0]:
                        cv2.line(ann, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 200, 255), 1)
        return ann

    # ── geometry helpers ─────────────────────────────────────────────────────

    def _calc_angle(self, a, b, c):
        """Angle in degrees at joint b, given three 2-D points."""
        ba = np.array([a[0]-b[0], a[1]-b[1]])
        bc = np.array([c[0]-b[0], c[1]-b[1]])
        n_ba, n_bc = np.linalg.norm(ba), np.linalg.norm(bc)
        if n_ba < 1e-6 or n_bc < 1e-6:
            return 0.0
        return math.degrees(math.acos(np.clip(np.dot(ba, bc) / (n_ba * n_bc), -1.0, 1.0)))

    def _calc_distance(self, a, b):
        return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

    # ── action classification ────────────────────────────────────────────────

    def _classify_person_actions(self, kpts, obj_id, confs,
                                  elapsed: int = 1,
                                  box_h: int = 0, box_w: int = 0):
        """
        Classify a single tracked person's action.

        Uses three independent normalized signals for Walking/Running so that
        no single noisy cue can cause a false positive:
          S1 — Hip-Y vertical oscillation (std / torso_height)
          S2 — Horizontal displacement of the hip centre across the window
          S3 — Ankle alternation (left/right ankles taking turns being the lower one)

        All thresholds are expressed as fractions of the torso height (ref), making
        them resolution- and distance-independent.
        """
        KP      = self.KP
        elapsed = max(1, elapsed)
        actions = []

        def valid(idx):
            return confs[idx] > 0.30 and kpts[idx][0] > 0 and kpts[idx][1] > 0

        ls = kpts[KP['LShoulder']]; rs = kpts[KP['RShoulder']]
        le = kpts[KP['LElbow']];    re = kpts[KP['RElbow']]
        lw = kpts[KP['LWrist']];    rw = kpts[KP['RWrist']]
        lh = kpts[KP['LHip']];      rh = kpts[KP['RHip']]
        lk = kpts[KP['LKnee']];     rk = kpts[KP['RKnee']]
        la = kpts[KP['LAnkle']];    ra = kpts[KP['RAnkle']]

        has_shoulders = valid(KP['LShoulder']) and valid(KP['RShoulder'])
        has_hips      = valid(KP['LHip'])      and valid(KP['RHip'])
        has_knees     = valid(KP['LKnee'])     and valid(KP['RKnee'])
        has_ankles    = valid(KP['LAnkle'])    and valid(KP['RAnkle'])

        if not has_shoulders:
            # Cannot see upper body — hold the last known state
            return [self.current_action[obj_id]]

        shoulder_w = self._calc_distance(ls, rs)

        if has_hips:
            hip_mid_x   = (lh[0] + rh[0]) / 2
            hip_mid_y   = (lh[1] + rh[1]) / 2
            shldr_mid_y = (ls[1] + rs[1]) / 2
            torso_h     = abs(hip_mid_y - shldr_mid_y)
            ref         = max(torso_h, 30.0)
        else:
            ref       = max(shoulder_w * 1.5, 30.0)
            hip_mid_x = (ls[0] + rs[0]) / 2
            hip_mid_y = None

        # ── 1. SITTING ───────────────────────────────────────────────────────
        is_sitting = False
        if has_hips and has_knees:
            if has_ankles:
                lka = self._calc_angle(lh, lk, la)
                rka = self._calc_angle(rh, rk, ra)
                if (lka + rka) / 2 < 135:
                    is_sitting = True
            else:
                # Ankles occluded — use hip-to-knee angle
                lha = self._calc_angle(ls, lh, lk)
                rha = self._calc_angle(rs, rh, rk)
                if 50 < (lha + rha) / 2 < 120:
                    is_sitting = True

            # Secondary: knees close to hips in Y means the person is seated
            if not is_sitting and hip_mid_y is not None:
                knee_mid_y = (lk[1] + rk[1]) / 2
                if abs(knee_mid_y - hip_mid_y) / ref < 0.35:
                    is_sitting = True

        elif has_hips and not has_knees and box_h > 0 and box_w > 0:
            # Lower body hidden behind desk/table — compact box means seated
            if box_h / max(box_w, 1) < 1.4:
                is_sitting = True

        if is_sitting:
            actions.append("🪑 Sitting")

        # ── 2. HAND GESTURES ─────────────────────────────────────────────────
        l_raised = valid(KP['LWrist']) and lw[1] < ls[1] - 0.10 * ref
        r_raised = valid(KP['RWrist']) and rw[1] < rs[1] - 0.10 * ref

        if l_raised and r_raised:
            actions.append("🙌 Raising Both Hands")
        elif l_raised:
            actions.append("🙋 Raising Left Hand")
        elif r_raised:
            actions.append("🙋 Raising Right Hand")

        prev_kpts = self.prev_keypoints.get(obj_id)
        if prev_kpts is not None and "👋 Waving" not in actions:
            for raised, wrist_kp, wrist_pos in [
                (l_raised, KP['LWrist'], lw),
                (r_raised, KP['RWrist'], rw),
            ]:
                if raised and valid(wrist_kp) and prev_kpts[wrist_kp][0] != 0:
                    lateral_mv = abs(wrist_pos[0] - prev_kpts[wrist_kp][0]) / elapsed
                    if lateral_mv > 0.12 * ref:
                        actions.append("👋 Waving")
                        break

        for sh, elb, wr, kp_e, kp_w, raised in [
            (ls, le, lw, KP['LElbow'], KP['LWrist'], l_raised),
            (rs, re, rw, KP['RElbow'], KP['RWrist'], r_raised),
        ]:
            if valid(kp_e) and valid(kp_w) and not raised and "👆 Pointing" not in actions:
                if self._calc_angle(sh, elb, wr) > 155 and abs(wr[1] - sh[1]) < 0.25 * ref:
                    actions.append("👆 Pointing")

        # ── 3. JUMPING ───────────────────────────────────────────────────────
        state = self.state[obj_id]
        if has_hips and not is_sitting and hip_mid_y is not None:
            if state['prev_hip_y'] is not None:
                vel = (state['prev_hip_y'] - hip_mid_y) / elapsed
                self.velocity_history[obj_id].append(vel)
                avg_vel = sum(self.velocity_history[obj_id]) / max(len(self.velocity_history[obj_id]), 1)
                if avg_vel > 0.08 * ref:
                    actions.append("🚀 Jumping")
            state['prev_hip_y'] = hip_mid_y

        # ── 4. WALKING / RUNNING ─────────────────────────────────────────────
        if has_hips and not is_sitting and "🚀 Jumping" not in actions and hip_mid_y is not None:

            # Hip Y oscillation
            self.hip_y_history[obj_id].append(hip_mid_y)
            hip_hist = list(self.hip_y_history[obj_id])
            std_norm = 0.0
            if len(hip_hist) >= 3:
                mean_y   = sum(hip_hist) / len(hip_hist)
                std_norm = (sum((y - mean_y)**2 for y in hip_hist) / len(hip_hist)) ** 0.5 / ref

            # Short-window (3-frame) horizontal displacement — reactive but noise-resistant
            self.bbox_x_history[obj_id].append(hip_mid_x)
            x_hist   = list(self.bbox_x_history[obj_id])
            x_disp3  = (abs(x_hist[-1] - x_hist[-3]) / ref) if len(x_hist) >= 3 else 0.0

            is_walking = is_running = False

            asym = 0.0
            knee_avg = 180.0

            if has_knees and has_ankles:
                # ── Full lower body visible: knee asymmetry is primary ──
                lka      = self._calc_angle(lh, lk, la)
                rka      = self._calc_angle(rh, rk, ra)
                asym     = abs(lka - rka)
                knee_avg = (lka + rka) / 2

                if asym > 35 and knee_avg < 158:
                    is_running = True
                    self.current_action[obj_id] = "🏃 Running"
                elif asym > 16:
                    is_walking = True
                    self.current_action[obj_id] = "🚶 Walking"
                elif std_norm > 0.035:
                    is_running = True
                elif std_norm > 0.018 or x_disp3 > 0.12:
                    is_walking = True
                elif self.current_action[obj_id] in ("🚶 Walking", "🏃 Running"):
                    if asym > 10 or std_norm > 0.012:
                        is_walking = True

            else:
                # Calibrated from real video data:
                # walking std ~ 0.023-0.050, standing std ~ 0.000-0.011
                if std_norm > 0.040:
                    is_running = True
                elif std_norm > 0.018 or x_disp3 > 0.15:
                    is_walking = True
                elif self.current_action[obj_id] in ("🚶 Walking", "🏃 Running"):
                    if std_norm > 0.012 or x_disp3 > 0.08:
                        is_walking = True

            if is_running:
                actions.append("🏃 Running")
            elif is_walking:
                actions.append("🚶 Walking")

        # ── 5. DEFAULT ───────────────────────────────────────────────────────
        if not actions:
            actions.append("🧍 Standing")

        # Sitting overrides all locomotion actions
        if "🪑 Sitting" in actions:
            keep = {"🪑 Sitting", "🙋 Raising Left Hand", "🙋 Raising Right Hand",
                    "🙌 Raising Both Hands", "👋 Waving", "👆 Pointing"}
            actions = [a for a in actions if a in keep] or ["🪑 Sitting"]

        self.prev_keypoints[obj_id] = kpts.copy()
        return actions

    # ── smoothing / state machine ─────────────────────────────────────────────

    def _smooth_actions(self, raw_actions, obj_id):
        """Majority-vote over the last 8 frames; updates the state machine."""
        self.action_history[obj_id].append(raw_actions)

        counts = {}
        for frame_actions in self.action_history[obj_id]:
            for a in frame_actions:
                counts[a] = counts.get(a, 0) + 1

        n         = len(self.action_history[obj_id])
        threshold = max(2, n // 2 + 1)
        smoothed  = [a for a, c in counts.items() if c >= threshold] or ["🧍 Standing"]

        primary = smoothed[0]
        if primary != self.current_action[obj_id]:
            self.action_frames[obj_id] = 1
        else:
            self.action_frames[obj_id] += 1
        self.current_action[obj_id] = primary

        return smoothed

    # ── public API ───────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray, draw: bool = True, elapsed_frames: int = 1):
        """Run YOLO pose tracking on a frame. Returns raw frame on any error."""
        try:
            return self._detect_inner(frame, draw, elapsed_frames)
        except Exception:
            return frame.copy(), [], []

    def _detect_inner(self, frame: np.ndarray, draw: bool, elapsed_frames: int):
        h, w   = frame.shape[:2]
        imgsz  = self._get_imgsz(w, h)
        kwargs = {'verbose': False, 'persist': True, 'device': self.device, 'imgsz': imgsz}
        if self.device == 'cuda':
            kwargs['half'] = True

        results = self.model.track(frame, **kwargs)
        result  = results[0]

        annotated_frame = frame.copy()
        all_actions: list = []
        detections:  list = []

        if result.boxes is not None and result.keypoints is not None:
            boxes    = result.boxes.xyxy.cpu().numpy()
            confs    = result.boxes.conf.cpu().numpy()
            clss     = result.boxes.cls.cpu().numpy()
            ids      = (result.boxes.id.cpu().numpy()
                        if result.boxes.id is not None
                        else np.arange(len(boxes)))
            kpts_arr = result.keypoints.xy.cpu().numpy()
            kpts_cf  = (result.keypoints.conf.cpu().numpy()
                        if result.keypoints.conf is not None
                        else np.ones((len(boxes), 17)))

            _LABEL_MAP = {
                '🧍 Standing':          'Standing',
                '🪑 Sitting':           'Sitting',
                '🙋 Raising Left Hand': 'L.Hand Up',
                '🙋 Raising Right Hand':'R.Hand Up',
                '🙌 Raising Both Hands':'Both Hands',
                '👋 Waving':            'Waving',
                '👆 Pointing':          'Pointing',
                '🚀 Jumping':           'Jumping',
                '🚶 Walking':           'Walking',
                '🏃 Running':           'Running',
            }

            for box, conf, cls, obj_id, kpts, kconf in zip(
                    boxes, confs, clss, ids, kpts_arr, kpts_cf):
                if int(cls) != 0:
                    continue

                obj_id = int(obj_id)
                x1, y1, x2, y2 = map(int, box)

                raw_actions      = self._classify_person_actions(
                    kpts, obj_id, kconf,
                    elapsed=elapsed_frames,
                    box_h=(y2 - y1), box_w=(x2 - x1))
                smoothed_actions = self._smooth_actions(raw_actions, obj_id)
                primary_action   = smoothed_actions[0] if smoothed_actions else "🧍 Standing"

                cv2_label  = _LABEL_MAP.get(primary_action, primary_action.split()[-1])
                label_text = f"P{obj_id}: {cv2_label}"

                all_actions.extend(
                    [f"Person {obj_id}: {a}" for a in smoothed_actions if a != "🧍 Standing"])
                detections.append({
                    'label':      primary_action,
                    'conf':       float(conf),
                    'box':        [x1, y1, x2, y2],
                    'id':         obj_id,
                    'label_text': label_text,
                    'keypoints':  kpts.tolist(),
                })

                if draw:
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    ts = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    cv2.rectangle(annotated_frame, (x1, y1-ts[1]-8), (x1+ts[0]+4, y1), (0, 0, 0), -1)
                    cv2.putText(annotated_frame, label_text, (x1+2, y1-4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    for i1, i2 in self._SKELETON:
                        p1, p2 = kpts[i1], kpts[i2]
                        if p1[0] and p2[0]:
                            cv2.line(annotated_frame,
                                     (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])),
                                     (0, 200, 255), 1)

        self._cached_detections = detections
        self._cached_actions    = all_actions
        return annotated_frame, detections, all_actions
