import os
import shutil as _shutil

# Windows: WinError 1314 (privilege not held) is raised as plain OSError, not
# PermissionError, so huggingface_hub's built-in fallback never fires.
# Patch os.symlink to copy the file instead when that specific error occurs.
_orig_symlink = os.symlink
def _win_safe_symlink(src, dst, target_is_directory=False, dir_fd=None):
    try:
        _orig_symlink(src, dst, target_is_directory=target_is_directory, dir_fd=dir_fd)
    except OSError as e:
        if getattr(e, "winerror", None) == 1314:
            _shutil.copy2(src, dst)
        else:
            raise
os.symlink = _win_safe_symlink

import gradio as gr
import cv2
import threading
import time
import tempfile
import subprocess
import queue
import torch

from stream_processor import StreamProcessor
from video_utils import download_video
from subtitle_renderer import render_subtitle_on_frame, AdvancedSubtitleProcessor, prerender_subtitle, apply_subtitle_overlay
from action_recognition import ActionRecognizer
from faster_whisper import WhisperModel
from visual_summarizer import SceneSummarizer

# Global state
GLOBAL_WHISPER_AR = None
GLOBAL_WHISPER_EN = None
GLOBAL_ACTION_RECOGNIZER = None
running_stream = False
stop_flag = False

def get_whisper(lang):
    global GLOBAL_WHISPER_AR, GLOBAL_WHISPER_EN
    device       = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    if lang == "ar":
        if GLOBAL_WHISPER_AR is None:
            model_size = "small"   # fast enough for demo, good Arabic accuracy
            print(f"Loading Whisper {model_size} Arabic on {device.upper()}...")
            GLOBAL_WHISPER_AR = WhisperModel(model_size, device=device, compute_type=compute_type)
        return GLOBAL_WHISPER_AR
    else:
        if GLOBAL_WHISPER_EN is None:
            model_size = "small"   # fits comfortably in 2GB VRAM
            print(f"Loading Whisper {model_size} English on {device.upper()}...")
            GLOBAL_WHISPER_EN = WhisperModel(model_size, device=device, compute_type=compute_type)
        return GLOBAL_WHISPER_EN

def get_yolo():
    global GLOBAL_ACTION_RECOGNIZER
    if GLOBAL_ACTION_RECOGNIZER is None:
        print("🚀 Lazily loading YOLOv8-Pose...")
        GLOBAL_ACTION_RECOGNIZER = ActionRecognizer()
    return GLOBAL_ACTION_RECOGNIZER

def _extractive_summarize(text: str, num_sentences: int = 3) -> str:
    """Extract the most important sentences using word frequency scoring."""
    import re
    # Split into sentences (works for Arabic and English)
    sentences = re.split(r'[.!?।؟]\s*', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    if not sentences:
        return text[:300]
    if len(sentences) <= num_sentences:
        return ". ".join(sentences)

    # Score sentences by word frequency
    words = re.findall(r'\w+', text.lower())
    stop = {"و","في","من","على","أن","إن","هو","هي","كان","التي","الذي",
            "the","a","an","is","was","are","were","of","in","to","and","or"}
    freq = {}
    for w in words:
        if w not in stop and len(w) > 2:
            freq[w] = freq.get(w, 0) + 1

    scores = []
    for s in sentences:
        ws = re.findall(r'\w+', s.lower())
        score = sum(freq.get(w, 0) for w in ws if w not in stop)
        scores.append((score, s))

    top = sorted(scores, reverse=True)[:num_sentences]
    # Return in original order
    top_sents = {s for _, s in top}
    ordered = [s for s in sentences if s in top_sents]
    result = ". ".join(ordered) + "."
    # Hard cap at 350 characters
    return result[:350] + "..." if len(result) > 350 else result


def generate_summary(segments_list: list, action_events: list, duration_sec: float,
                     scene_desc: str = "", lang_code: str = "en") -> str:
    """Concise key-points summary. Language matches audio (en/ar)."""
    import re

    is_ar  = lang_code == "ar"
    mins   = int(duration_sec // 60)
    secs   = int(duration_sec % 60)

    # ── Parse action events ───────────────────────────────────────────────
    person_actions: dict = {}
    action_counts:  dict = {}
    ACTION_KEYWORDS = ["Walking", "Running", "Sitting", "Standing", "Jumping",
                       "Waving", "Pointing", "Bending", "Raising"]

    for event in action_events:
        m = re.search(r'Person (\d+): (.+)', event)
        if m:
            pid, raw_act = m.group(1), m.group(2)
            person_actions.setdefault(pid, set())
            for kw in ACTION_KEYWORDS:
                if kw in raw_act:
                    person_actions[pid].add(kw)
                    action_counts[kw] = action_counts.get(kw, 0) + 1

    # Real people count (cluster nearby IDs = same person)
    unique_ids  = sorted(int(p) for p in person_actions.keys())
    real_people = 0
    if unique_ids:
        real_people = 1
        for i in range(1, len(unique_ids)):
            if unique_ids[i] - unique_ids[i-1] > 20:
                real_people += 1

    # Primary action (most frequent non-standing)
    primary = ""
    for act, _ in sorted(action_counts.items(), key=lambda x: -x[1]):
        if act.lower() != "standing":
            primary = act.lower()
            break

    # Filter noise: require ≥ 5 detections to count as real action
    MIN_COUNT = 5
    filtered  = {a: c for a, c in action_counts.items()
                 if c >= MIN_COUNT and a.lower() != "standing"}

    # Speech
    full_text  = " ".join(s['text'].strip() for s in segments_list if s['text'].strip())
    word_count = len(full_text.split()) if full_text else 0

    # ── Build summary ────────────────────────────────────────────────────
    lines = []
    has_people  = real_people > 0 and bool(filtered)
    has_speech  = bool(full_text)

    if is_ar:
        ACTION_AR = {
            "walking":"المشي","running":"الجري","sitting":"الجلوس",
            "jumping":"القفز","waving":"التلويح","pointing":"الإشارة",
            "bending":"الانحناء","raising":"رفع اليد",
        }
        lines.append(f"⏱️ المدة: {mins}:{secs:02d}")
        lines.append("")

        # People + actions — only if real humans detected
        if has_people:
            people_ar  = "شخص واحد" if real_people == 1 else f"{real_people} أشخاص"
            primary_ar = ACTION_AR.get(primary, primary)
            lines.append(f"👥 الأشخاص: {people_ar} | النشاط الرئيسي: {primary_ar}")
            top_actions = sorted(filtered.items(), key=lambda x: -x[1])[:4]
            acts_str = " | ".join(ACTION_AR.get(a.lower(), a) for a, _ in top_actions)
            lines.append(f"🏃 الحركات: {acts_str}")
            lines.append("")

        # Speech summary
        if has_speech:
            summary_text = _extractive_summarize(full_text, num_sentences=3)
            lines.append(f"🎙️ ملخص الكلام:")
            lines.append(summary_text)
        else:
            lines.append("🎙️ لم يتم اكتشاف كلام.")

    else:
        lines.append(f"⏱️ Duration: {mins}:{secs:02d}")
        lines.append("")

        # People + actions — only if real humans detected
        if has_people:
            people_str  = "1 person" if real_people == 1 else f"{real_people} people"
            lines.append(f"👥 People: {people_str} | Main activity: {primary}")
            top_actions = sorted(filtered.items(), key=lambda x: -x[1])[:4]
            acts_str = " | ".join(a for a, _ in top_actions)
            lines.append(f"🏃 Actions: {acts_str}")
            lines.append("")

        # Speech summary
        if has_speech:
            summary_text = _extractive_summarize(full_text, num_sentences=3)
            lines.append(f"🎙️ Speech Summary:")
            lines.append(summary_text)
        else:
            lines.append("🎙️ No speech detected.")

    return "\n".join(lines)


def generate_srt_from_segments(segments, srt_path):
    """Generate SRT subtitle file from Whisper segments"""
    with open(srt_path, 'w', encoding='utf-8') as f:
        for i, segment in enumerate(segments, 1):
            start = segment['start']
            end = segment['end']
            text = segment['text'].strip()
            
            def format_time(seconds):
                hours = int(seconds // 3600)
                minutes = int((seconds % 3600) // 60)
                secs = int(seconds % 60)
                millis = int((seconds % 1) * 1000)
                return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
            
            f.write(f"{i}\n")
            f.write(f"{format_time(start)} --> {format_time(end)}\n")
            f.write(f"{text}\n\n")
    return srt_path

def _best_temp_dir():
    """Return the drive/path with the most free space for temp files."""
    import shutil
    candidates = [tempfile.gettempdir(), 'G:\\', 'D:\\', 'E:\\']
    best, best_free = tempfile.gettempdir(), 0
    for d in candidates:
        try:
            if os.path.exists(d):
                free = shutil.disk_usage(d).free
                if free > best_free:
                    best_free, best = free, d
        except Exception:
            pass
    return best

def process_video_with_captions(video_input, youtube_url, tiktok_url, language,
                                enable_advanced, font_size, font_color,
                                effect_type, position, outline, shadow, opacity):
    global running_stream, stop_flag

    try:
        # ── Disk space guard (need at least 100 MB free) ──
        import shutil as _shutil
        tmp = _best_temp_dir()
        free_mb = _shutil.disk_usage(tmp).free // (1024 * 1024)
        if free_mb < 100:
            yield None, f"❌ Not enough disk space ({free_mb} MB free). Please free up space.", ""
            return

        video_path = None
        if youtube_url and youtube_url.strip():
            yield None, "Downloading YouTube...", ""
            video_path = download_video(youtube_url)
        elif tiktok_url and tiktok_url.strip():
            yield None, "Downloading TikTok...", ""
            video_path = download_video(tiktok_url)
        elif video_input is not None:
            video_path = video_input.name if hasattr(video_input, 'name') else video_input

        if not video_path or not os.path.exists(video_path):
            yield None, "No valid video input provided", ""
            return

        stop_flag = False
        running_stream = True

        cap = cv2.VideoCapture(video_path)
        src_fps     = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_frames  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        # Trim video to max 3 minutes to keep processing time reasonable
        MAX_DURATION_SEC = 180
        src_duration = src_frames / src_fps if src_fps > 0 else 0
        if src_duration > MAX_DURATION_SEC:
            trimmed_path = os.path.join(_best_temp_dir(), f"_trim_{os.getpid()}.mp4")
            subprocess.run(
                ["ffmpeg", "-y", "-i", video_path,
                 "-t", str(MAX_DURATION_SEC),
                 "-c", "copy", trimmed_path],
                capture_output=True
            )
            if os.path.exists(trimmed_path) and os.path.getsize(trimmed_path) > 0:
                video_path  = trimmed_path
                src_frames  = int(MAX_DURATION_SEC * src_fps)
                yield None, f"Video trimmed to {MAX_DURATION_SEC//60} min for faster processing.", ""

        # 10 fps — enough for reliable action detection, 33% faster than 15fps
        MAX_PROC_FPS = 10.0
        frame_skip   = max(1, round(src_fps / MAX_PROC_FPS))
        fps          = src_fps / frame_skip
        total_frames = max(1, src_frames // frame_skip)

        lang_code = "ar" if language == "Arabic" else "en"

        yield None, "Loading AI models (first run may download Whisper large-v3 ~3GB)...", ""
        audio_model    = get_whisper(lang_code)
        action_recognizer = get_yolo()

        yield None, "Step 1/3: Extracting audio...", ""

        tmp_dir = _best_temp_dir()
        temp_audio_path = os.path.join(tmp_dir, f"_aud_{os.getpid()}.wav")
        subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-vn",
             "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", temp_audio_path],
            capture_output=True
        )

        # Build subtitle config first (needed by both Whisper and YOLO threads)
        adv_proc = AdvancedSubtitleProcessor()
        if enable_advanced:
            subtitle_config = adv_proc.get_config(
                font_size=font_size, font_color=font_color,
                position=position.replace(' ', '_').lower(),
                effect=effect_type.split(' ')[0].lower(),
                outline=outline, shadow=shadow, opacity=opacity)
            effect_map = {v: k for k, v in adv_proc.effects.items()}
            if effect_type in effect_map: subtitle_config['effect'] = effect_map[effect_type]
            position_map = {v: k for k, v in adv_proc.positions.items()}
            if position in position_map: subtitle_config['position'] = position_map[position]
        else:
            subtitle_config = adv_proc.get_config(
                font_size=36, font_color='Yellow', position='bottom',
                effect='none', outline=3, shadow=3, opacity=1.0)
        subtitle_config['language'] = lang_code

        # ── Parallel Whisper ────────────────────────────────────────────────
        # Transcription runs in background; YOLO starts immediately.
        # Each segment is pre-rendered as soon as it arrives — zero idle time.
        import bisect as _bisect
        segments_list   = []
        subtitle_overlays = {}
        whisper_done    = threading.Event()

        if lang_code == "ar":
            transcribe_opts = {
                "language": "ar",
                "vad_filter": True,
                "vad_parameters": {"threshold": 0.3},
                "initial_prompt": "This is an Arabic audio recording.",
                "beam_size": 2, "best_of": 1, "temperature": 0.0,
                "no_speech_threshold": 0.3,
            }
        else:
            transcribe_opts = {
                "language": "en",
                "vad_filter": True,
                "vad_parameters": {"threshold": 0.3},   # less aggressive — catches quiet speech
                "beam_size": 3,                         # up from 1 → fewer missed words
                "temperature": 0.0,
                "condition_on_previous_text": True,
                "no_speech_threshold": 0.3,             # default 0.6 was dropping valid speech
            }

        def whisper_thread_fn():
            try:
                segs, _ = audio_model.transcribe(temp_audio_path, **transcribe_opts)
                for seg in segs:
                    if stop_flag: break
                    entry = {'start': seg.start, 'end': seg.end, 'text': seg.text}
                    segments_list.append(entry)
                    key = seg.text
                    if key not in subtitle_overlays:
                        subtitle_overlays[key] = prerender_subtitle(
                            seg.text, subtitle_config, width, height)
            finally:
                try: os.unlink(temp_audio_path)
                except: pass
                whisper_done.set()

        threading.Thread(target=whisper_thread_fn, daemon=True, name="WhisperThread").start()

        def find_active_seg(t):
            """O(log n) lookup; safe to call while segments_list is growing."""
            segs = segments_list          # CPython list reads are GIL-safe
            if not segs: return None
            starts = [s['start'] for s in segs]
            idx = _bisect.bisect_right(starts, t) - 1
            if idx >= 0 and segs[idx]['end'] >= t:
                return segs[idx]
            return None

        yield None, f"Step 2/3: Processing video ({total_frames} frames) — Whisper running in parallel...", ""

        # Output file — save to project outputs/ folder so Gradio can always serve it
        _project_dir = os.path.dirname(os.path.abspath(__file__))
        _out_dir = os.path.join(_project_dir, "outputs")
        os.makedirs(_out_dir, exist_ok=True)
        final_path = os.path.join(_out_dir, f"output_{os.getpid()}.mp4")
        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}", "-pix_fmt", "bgr24", "-r", str(fps),
            "-i", "pipe:0",
            "-i", video_path,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-map", "0:v:0", "-map", "1:a:0?", "-shortest",
            final_path
        ]
        ffmpeg_proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

        # Queues — reader and YOLO decoupled; FFmpeg writer runs in its own thread
        frame_queue  = queue.Queue(maxsize=120)
        write_queue  = queue.Queue(maxsize=120)
        ffmpeg_queue = queue.Queue(maxsize=60)   # buffer between main loop and FFmpeg writer
        action_events = []
        recent_action_strs = set()
        scene_summarizer = SceneSummarizer(interval_sec=4.0)

        def reader_thread():
            r_cap = cv2.VideoCapture(video_path)
            src_idx = 0
            while not stop_flag and r_cap.isOpened():
                ret, frame = r_cap.read()
                if not ret:
                    break
                if src_idx % frame_skip == 0:
                    frame_queue.put(frame)
                src_idx += 1
            r_cap.release()
            frame_queue.put(None)

        def ffmpeg_writer_thread():
            """Dedicated thread so FFmpeg pipe writes never block the main loop."""
            while True:
                data = ffmpeg_queue.get()
                if data is None:
                    break
                try:
                    ffmpeg_proc.stdin.write(data)
                except (BrokenPipeError, OSError):
                    break
            try:
                ffmpeg_proc.stdin.close()
            except Exception:
                pass

        threading.Thread(target=ffmpeg_writer_thread, daemon=True).start()

        # ── Adaptive motion-based YOLO detection ────────────────────────────
        # yolo11n is fast enough to run every 1-3 frames on CPU.
        # We run it whenever scene changes OR every 4 frames max.
        # On skipped frames, last detections are re-drawn on the current frame.
        MOTION_THRESHOLD = 0.012   # 1.2% pixel diff triggers YOLO
        MAX_SKIP_FRAMES  = 5       # never skip more than 5 consecutive frames

        def yolo_thread():
            f_count = 0
            frames_since_yolo = MAX_SKIP_FRAMES
            prev_small = None

            while not stop_flag:
                frame = frame_queue.get()
                if frame is None:
                    write_queue.put(None)
                    break

                f_count += 1
                curr_t = f_count * frame_skip / src_fps  # real timestamp in source video

                small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_NEAREST)
                if prev_small is not None:
                    motion = cv2.absdiff(small, prev_small).mean() / 255.0
                    run_yolo = motion > MOTION_THRESHOLD or frames_since_yolo >= MAX_SKIP_FRAMES
                else:
                    run_yolo = True
                prev_small = small

                if run_yolo:
                    # detect() is fully wrapped — never raises
                    ann_frame, _, actions = action_recognizer.detect(
                        frame, draw=True, elapsed_frames=frames_since_yolo + 1)
                    frames_since_yolo = 0
                    for act in actions:
                        if act not in recent_action_strs:
                            recent_action_strs.add(act)
                            ts = f"[{int(curr_t//60):02d}:{int(curr_t%60):02d}]"
                            action_events.append(f"{ts} 🎯 {act}")
                else:
                    ann_frame = action_recognizer.draw_cached(frame)
                    frames_since_yolo += 1

                write_queue.put((ann_frame, curr_t, f_count))
                if len(recent_action_strs) > 20:
                    recent_action_strs.clear()

        threading.Thread(target=reader_thread, daemon=True).start()
        threading.Thread(target=yolo_thread, daemon=True).start()

        processed_count = 0
        while not stop_flag:
            item = write_queue.get()
            if item is None: break
            ann_frame, curr_t, f_count = item

            # Sample key frame for BLIP visual captioning (every 4 seconds)
            scene_summarizer.try_caption(ann_frame, curr_t)

            # Non-blocking: push to ffmpeg_writer_thread queue
            ffmpeg_queue.put(ann_frame.tobytes())

            processed_count += 1
            if processed_count % 20 == 0:   # update UI every 20 frames (~0.7s at 30fps)
                pct = int(processed_count / max(total_frames, 1) * 100)
                yield None, f"Step 2/3: Processing {processed_count}/{total_frames} frames ({pct}%)...", ""

        # Wait for Whisper to finish
        yield None, "Step 3/3: Waiting for audio transcription to finish...", ""
        whisper_done.wait(timeout=600)

        # Signal FFmpeg writer to finish and wait
        yield None, "Step 3/3: Finalizing video encoding...", ""
        ffmpeg_queue.put(None)
        ffmpeg_proc.wait()

        if stop_flag:
            yield None, "Processing stopped", ""
            return

        # Burn subtitles via FFmpeg (guaranteed to work regardless of timing)
        if segments_list:
            yield None, "Step 3/3: Burning subtitles into video...", ""
            srt_path  = final_path.replace('.mp4', '.srt')
            temp_path = final_path.replace('.mp4', '_sub.mp4')
            generate_srt_from_segments(segments_list, srt_path)

            is_arabic = lang_code == "ar"
            font_name = "Tahoma" if is_arabic else "Arial"
            alignment = 2   # bottom-center (ASS alignment)
            style = (f"FontName={font_name},FontSize=22,"
                     f"PrimaryColour=&H00FFFF00,"   # yellow
                     f"OutlineColour=&H00000000,"
                     f"Outline=2,Shadow=1,"
                     f"Alignment={alignment},MarginV=40,"
                     f"Bold=1")

            # Windows: replace backslashes in path to avoid ffmpeg parse issues
            srt_escaped = srt_path.replace('\\', '/').replace(':', '\\:')
            sub_result = subprocess.run([
                "ffmpeg", "-y", "-i", final_path,
                "-vf", f"subtitles='{srt_escaped}':force_style='{style}'",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                "-c:a", "copy", temp_path
            ], capture_output=True)

            if sub_result.returncode == 0 and os.path.exists(temp_path) and os.path.getsize(temp_path) > 0:
                try:
                    os.replace(temp_path, final_path)
                except OSError:
                    import shutil
                    shutil.copy2(temp_path, final_path)
                    try: os.remove(temp_path)
                    except: pass
            else:
                # Fallback: keep video without subtitles rather than failing
                print(f"Subtitle burn warning: {sub_result.stderr.decode(errors='ignore')[-300:]}")

            try: os.remove(srt_path)
            except: pass

        running_stream = False

        # Auto-cleanup: keep only the 2 most recent output files to save disk space
        _out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
        try:
            all_outputs = sorted(
                [f for f in os.listdir(_out_dir) if f.endswith('.mp4')],
                key=lambda f: os.path.getmtime(os.path.join(_out_dir, f))
            )
            for old_f in all_outputs[:-2]:
                try: os.remove(os.path.join(_out_dir, old_f))
                except: pass
        except Exception:
            pass

        # Generate summary
        duration_sec = src_frames / src_fps if src_fps > 0 else 0
        scene_summarizer.finish()
        scene_desc   = scene_summarizer.get_scene_description()
        summary      = generate_summary(segments_list, action_events, duration_sec, scene_desc, lang_code)

        if os.path.exists(final_path) and os.path.getsize(final_path) > 0:
            yield final_path, "✅ Done!", summary
        else:
            yield None, "❌ FFmpeg failed to produce output. Check that FFmpeg is installed.", ""

    except Exception as e:
        import traceback; traceback.print_exc()
        yield None, f"Error: {str(e)}", ""

def stop_processing():
    global stop_flag, running_stream
    stop_flag = True
    running_stream = False
    return "⏹ Stopped"

def create_interface():
    dummy_proc = AdvancedSubtitleProcessor()
    with gr.Blocks(title="AI Action Recognition + Live Captions", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🎥 Multi-Person Action Tracker & Live Captions\n### Real-time YOLOv8-Pose • 3-Stage Multi-Threaded • Global AI Pipeline")
        with gr.Row():
            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.Tab("📂 Upload File"):
                        video_input = gr.File(label="Video File", file_types=[".mp4", ".avi", ".mov", ".mkv"])
                    with gr.Tab("🎬 YouTube URL"):
                        youtube_text = gr.Textbox(label="YouTube Link")
                    with gr.Tab("🎵 TikTok URL"):
                        tiktok_text = gr.Textbox(label="TikTok Link")
                
                lang_radio = gr.Radio(["English", "Arabic"], label="🌐 Audio Language", value="English")
                with gr.Accordion("✨ Advanced Subtitle Styling (Optional)", open=False):
                    enable_adv = gr.Checkbox(label="Enable Advanced Effects", value=False)
                    with gr.Row():
                        font_size_slider = gr.Slider(20, 80, value=30, label="Size")
                        font_color_drop = gr.Dropdown(choices=list(dummy_proc.colors.keys()), value='Yellow', label="Color")
                    with gr.Row():
                        effect_drop = gr.Dropdown(choices=list(dummy_proc.effects.values()), value='Smooth Fade', label="Animation")
                        pos_drop = gr.Dropdown(choices=list(dummy_proc.positions.values()), value='Bottom Center', label="Position")
                    with gr.Row():
                        outline_slider = gr.Slider(0, 5, value=2, label="Outline")
                        shadow_slider = gr.Slider(0, 5, value=2, label="Shadow")
                        opacity_slider = gr.Slider(0.5, 1.0, value=1.0, label="Opacity")
                
                with gr.Row():
                    process_btn = gr.Button("▶ Process Video", variant="primary", size="lg")
                    stop_btn = gr.Button("⏹ Stop", variant="stop", size="lg")
                status = gr.Textbox(label="Pipeline Status", value="Ready to Launch!")
                video_output = gr.Video(label="Output Video", height=450)

            with gr.Column(scale=1):
                gr.Markdown("### 📋 Stream Summary")
                summary_box = gr.Textbox(label="", lines=18, interactive=False,
                                         placeholder="Summary will appear here after processing...")
                gr.Markdown("### ⚡ Performance Profiling:\n- YOLO11n-Pose + ONNX Runtime\n- Adaptive Motion-Based Detection\n- Parallel Whisper + YOLO Pipeline\n- Netflix-Style Subtitles\n- 3-Thread Producer/Consumer Queue")

        process_btn.click(
            process_video_with_captions,
            [video_input, youtube_text, tiktok_text, lang_radio, enable_adv, font_size_slider, font_color_drop, effect_drop, pos_drop, outline_slider, shadow_slider, opacity_slider],
            [video_output, status, summary_box]
        )
        stop_btn.click(stop_processing, None, status)
    return demo

if __name__ == "__main__":
    import warnings, string, threading
    warnings.filterwarnings("ignore")

    # Pre-load all models in background so first request starts instantly
    def _preload_models():
        print("Pre-loading models in background...")
        get_yolo()
        get_whisper("en")
        get_whisper("ar")
        print("All models loaded and ready.")

    threading.Thread(target=_preload_models, daemon=True).start()

    demo = create_interface()
    demo.queue(max_size=1)
    allowed = [f"{d}:\\" for d in string.ascii_uppercase if os.path.exists(f"{d}:\\")]
    demo.launch(inbrowser=True, allowed_paths=allowed, server_port=7860)
