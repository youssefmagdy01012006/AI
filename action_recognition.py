import os
import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import math
from collections import deque, defaultdict

DEBUG_SIGNALS = False

class TFActionRecognizer:
    _SKELETON = [(5,6),(5,7),(7,9),(6,8),(8,10),(11,12),(11,13),(13,15),(12,14),(14,16),(5,11),(6,12)]

    def __init__(self):
        print("🖥️ Initializing TensorFlow Engine...")
        try:
            # Using MoveNet Thunder for higher precision tracking landmarks
            self.model = hub.load("https://tfhub.dev/google/movenet/singlepose/thunder/4")
            self.movenet = self.model.signatures['serving_default']
            print("✅ TensorFlow MoveNet Thunder Loaded Successfully!")
        except Exception as e:
            raise RuntimeError(f"Failed to load TFHub model: {e}")

        # Increased history length to stabilize majority voting filters
        self.action_history   = defaultdict(lambda: deque(maxlen=15))
        self.velocity_history = defaultdict(lambda: deque(maxlen=10))
        self.hip_y_history    = defaultdict(lambda: deque(maxlen=25))
        self.bbox_x_history   = defaultdict(lambda: deque(maxlen=25))
        self.prev_keypoints   = {}
        self.state            = defaultdict(lambda: {'prev_hip_y': None})

        self.current_action   = defaultdict(lambda: "🧍 Standing")
        self.KP = {
            'Nose': 0, 'LEye': 1, 'REye': 2, 'LEar': 3, 'REar': 4,
            'LShoulder': 5, 'RShoulder': 6, 'LElbow': 7, 'RElbow': 8,
            'LWrist': 9, 'RWrist': 10, 'LHip': 11, 'RHip': 12,
            'LKnee': 13, 'RKnee': 14, 'LAnkle': 15, 'RAnkle': 16
        }

    def _calc_angle(self, a, b, c):
        ba = np.array([a[0]-b[0], a[1]-b[1]])
        bc = np.array([c[0]-b[0], c[1]-b[1]])
        n_ba, n_bc = np.linalg.norm(ba), np.linalg.norm(bc)
        if n_ba < 1e-6 or n_bc < 1e-6:
            return 180.0
        return math.degrees(math.acos(np.clip(np.dot(ba, bc) / (n_ba * n_bc), -1.0, 1.0)))

    def _calc_distance(self, a, b):
        return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

    def _classify_person_actions(self, kpts, obj_id, confs, box_h: int = 0, box_w: int = 0):
        KP = self.KP
        actions = []

        def valid(idx):
            return idx < len(confs) and confs[idx] > 0.35

        # Keypoint structural nodes
        ls = kpts[KP['LShoulder']]; rs = kpts[KP['RShoulder']]
        lh = kpts[KP['LHip']];       rh = kpts[KP['RHip']]
        lk = kpts[KP['LKnee']];      rk = kpts[KP['RKnee']]
        la = kpts[KP['LAnkle']];     ra = kpts[KP['RAnkle']]
        lw = kpts[KP['LWrist']];     rw = kpts[KP['RWrist']]
        le = kpts[KP['LElbow']];     re = kpts[KP['RElbow']]

        if not (valid(KP['LShoulder']) and valid(KP['RShoulder'])):
            return [self.current_action[obj_id]]

        # Dynamic reference normalization factor based on torso height
        if valid(KP['LHip']) and valid(KP['RHip']):
            hip_mid_x   = (lh[0] + rh[0]) / 2
            hip_mid_y   = (lh[1] + rh[1]) / 2
            shldr_mid_y = (ls[1] + rs[1]) / 2
            ref         = max(abs(hip_mid_y - shldr_mid_y), 40.0)
        else:
            ref         = max(self._calc_distance(ls, rs) * 1.5, 40.0)
            hip_mid_x   = (ls[0] + rs[0]) / 2
            hip_mid_y   = None

        # ── 1. FIXED SITTING DETECTOR (Prevents false positives while standing) ──
        is_sitting = False
        if valid(KP['LHip']) and valid(KP['RHip']) and valid(KP['LKnee']) and valid(KP['RKnee']):
            lha = self._calc_angle(ls, lh, lk)
            rha = self._calc_angle(rs, rh, rk)
            # Severe hip flexion restriction ensures accurate sitting detection
            if lha < 125 and rha < 125:
                if valid(KP['LAnkle']) and valid(KP['RAnkle']):
                    lka = self._calc_angle(lh, lk, la)
                    rka = self._calc_angle(rh, rk, ra)
                    if lka < 130 and rka < 130:
                        is_sitting = True
                else:
                    is_sitting = True

        if is_sitting:
            actions.append("🪑 Sitting")

        # ── 2. HAND GESTURES (Requires hands to be notably higher than shoulders) ──
        l_raised = valid(KP['LWrist']) and lw[1] < (ls[1] - 0.25 * ref)
        r_raised = valid(KP['RWrist']) and rw[1] < (rs[1] - 0.25 * ref)

        if l_raised and r_raised:
            actions.append("🙌 Raising Both Hands")
        elif l_raised:
            actions.append("🙋 Raising Left Hand")
        elif r_raised:
            actions.append("🙋 Raising Right Hand")

        # Dynamic tracking filters to prevent arm waves from being flagged as walking/running
        arm_movement = False
        prev_kpts = self.prev_keypoints.get(obj_id)
        if prev_kpts is not None:
            l_wrist_disp = self._calc_distance(lw, prev_kpts[KP['LWrist']]) / ref if valid(KP['LWrist']) else 0
            r_wrist_disp = self._calc_distance(rw, prev_kpts[KP['RWrist']]) / ref if valid(KP['RWrist']) else 0
            if max(l_wrist_disp, r_wrist_disp) > 0.15:
                arm_movement = True
                if (l_raised or r_raised) and max(l_wrist_disp, r_wrist_disp) > 0.25:
                    actions.append("👋 Waving")

        # ── 3. JUMPING DETECTOR ──
        if hip_mid_y is not None and not is_sitting:
            state = self.state[obj_id]
            if state['prev_hip_y'] is not None:
                vel = (state['prev_hip_y'] - hip_mid_y) / ref
                self.velocity_history[obj_id].append(vel)
                if len(self.velocity_history[obj_id]) >= 3:
                    avg_vel = sum(list(self.velocity_history[obj_id])[-3:]) / 3
                    if avg_vel > 0.12:  # Strict upward standard threshold
                        actions.append("🚀 Jumping")
            state['prev_hip_y'] = hip_mid_y

        # ── 4. STABILIZED WALKING / RUNNING RULES ──
        if hip_mid_y is not None and not is_sitting and "🚀 Jumping" not in actions and not arm_movement:
            self.bbox_x_history[obj_id].append(hip_mid_x)
            x_hist = list(self.bbox_x_history[obj_id])
            
            # Use broader frame lookup steps to counter camera shake
            x_disp = (abs(x_hist[-1] - x_hist[-6]) / ref) if len(x_hist) >= 6 else 0.0

            is_walking = False
            is_running = False

            if valid(KP['LKnee']) and valid(KP['RKnee']) and valid(KP['LAnkle']) and valid(KP['RAnkle']):
                lka = self._calc_angle(lh, lk, la)
                rka = self._calc_angle(rh, rk, ra)
                asym = abs(lka - rka)
                
                # Requires structural leg asymmetry combined with clear spatial movement
                if asym > 40 and x_disp > 0.35:
                    is_running = True
                elif asym > 18 and x_disp > 0.12:
                    is_walking = True
            else:
                if x_disp > 0.40:
                    is_running = True
                elif x_disp > 0.15:
                    is_walking = True

            if is_running:
                actions.append("🏃 Running")
            elif is_walking:
                actions.append("🚶 Walking")

        if not actions:
            actions.append("🧍 Standing")

        # Prioritize gestures if person is sitting
        if "🪑 Sitting" in actions:
            keep = {"🪑 Sitting", "🙋 Raising Left Hand", "🙋 Raising Right Hand", 
                    "🙌 Raising Both Hands", "👋 Waving"}
            actions = [a for a in actions if a in keep]

        self.prev_keypoints[obj_id] = kpts.copy()
        return actions

    def _smooth_actions(self, raw_actions, obj_id):
        # Rolling majority window processing filter logic
        for a in raw_actions:
            self.action_history[obj_id].append(a)
            
        hist = list(self.action_history[obj_id])
        if not hist:
            return ["🧍 Standing"]
            
        counts = {}
        for a in hist:
            counts[a] = counts.get(a, 0) + 1
            
        # Select the most stable classification pattern
        sorted_actions = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        primary = sorted_actions[0][0]
        
        self.current_action[obj_id] = primary
        return [primary]

    def detect(self, frame: np.ndarray, draw: bool = True):
        try:
            h, w = frame.shape[:2]
            
            # Rescale tensor explicitly for MoveNet input matching requirements
            input_image = cv2.resize(frame, (256, 256))
            input_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
            input_tensor = tf.convert_to_tensor(input_image, dtype=tf.int32)
            input_tensor = tf.expand_dims(input_tensor, axis=0)

            outputs = self.movenet(input_tensor)
            keypoints_with_scores = outputs['output_0'].numpy()[0, 0, :, :]

            kpts_absolute = np.zeros((17, 2))
            kpts_confidences = np.zeros(17)
            
            for idx in range(17):
                kpts_absolute[idx, 0] = keypoints_with_scores[idx, 1] * w
                kpts_absolute[idx, 1] = keypoints_with_scores[idx, 0] * h
                kpts_confidences[idx] = keypoints_with_scores[idx, 2]

            valid_kpts = kpts_absolute[kpts_confidences > 0.35]
            if len(valid_kpts) > 0:
                x1, y1 = np.min(valid_kpts[:, 0]), np.min(valid_kpts[:, 1])
                x2, y2 = np.max(valid_kpts[:, 0]), np.max(valid_kpts[:, 1])
                box_w, box_h = int(x2 - x1), int(y2 - y1)
            else:
                x1, y1, x2, y2 = 0, 0, w, h
                box_w, box_h = w, h

            obj_id = 0
            raw_actions = self._classify_person_actions(kpts_absolute, obj_id, kpts_confidences, box_h, box_w)
            smoothed = self._smooth_actions(raw_actions, obj_id)
            primary_action = smoothed[0]

            label_text = f"P0: {primary_action}"
            annotated_frame = frame.copy()
            
            if draw and len(valid_kpts) > 0:
                # Green tracking rectangle boundary box configuration
                cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                ts = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(annotated_frame, (int(x1), int(y1)-ts[1]-8), (int(x1)+ts[0]+4, int(y1)), (0, 0, 0), -1)
                cv2.putText(annotated_frame, label_text, (int(x1)+2, int(y1)-4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Render the skeletal wire joints
                for i1, i2 in self._SKELETON:
                    if kpts_confidences[i1] > 0.35 and kpts_confidences[i2] > 0.35:
                        p1 = (int(kpts_absolute[i1, 0]), int(kpts_absolute[i1, 1]))
                        p2 = (int(kpts_absolute[i2, 0]), int(kpts_absolute[i2, 1]))
                        cv2.line(annotated_frame, p1, p2, (0, 200, 255), 2)

            return annotated_frame, primary_action
        except Exception as e:
            if DEBUG_SIGNALS:
                print(f"❌ Error logic thread exception: {e}")
            return frame.copy(), "🧍 Standing"


# ── OFFLINE VIDEO RUNNER PROCESSING PARADIGM ──
if __name__ == "__main__":
    INPUT_VIDEO = "output_14112.mp4"    # Your source video path
    OUTPUT_VIDEO = "fixed_output.mp4"   # The clean output file path
    
    if not os.path.exists(INPUT_VIDEO):
        print(f"❌ Input video missing at path: {INPUT_VIDEO}")
        exit()

    recognizer = TFActionRecognizer()
    cap = cv2.VideoCapture(INPUT_VIDEO)
    
    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps          = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (frame_width, frame_height))
    
    print(f"\n⚙️ Analyzing video files without utilizing a live webcam device...")
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        
        # Run detection and pass frames through tracking filters
        annotated_frame, action_str = recognizer.detect(frame, draw=True)
        out.write(annotated_frame)
        
        if frame_count % max(1, total_frames // 10) == 0 or frame_count == total_frames:
            print(f" 🟩 Progress: {(frame_count / total_frames) * 100:.1f}% Finished processing.")
            
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"\n🎉