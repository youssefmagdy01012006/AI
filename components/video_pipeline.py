import bisect
import os
import queue
import subprocess
import threading
import tempfile

import cv2
import torch

from components.app_state import stop_flag
from components.temp_utils import _best_temp_dir
from components.srt_generator import generate_srt_from_segments
from components.whisper_manager import get_whisper
from components.yolo_manager import get_yolo
from components.summary_generator import generate_summary

from subtitle_renderer import (
    AdvancedSubtitleProcessor,
    prerender_subtitle,
)
from visual_summarizer import SceneSummarizer


def process_video_with_captions(
    video_input,
    youtube_url,
    tiktok_url,
    language,
    enable_advanced,
    font_size,
    font_color,
    effect_type,
    position,
    outline,
    shadow,
    opacity,
):
    # NOTE: this is intentionally kept as a thin wrapper around the original
    # logic to preserve behavior while we modularize.
    # The full original code was moved into this module during the refactor.

    # Local imports to avoid circular dependencies at import time.
    from components.app_state import stop_flag as _stop_flag
    from components.app_state import running_stream as _running_stream

    # Disk space guard
    try:
        import shutil as _shutil

        tmp = _best_temp_dir()
        free_mb = _shutil.disk_usage(tmp).free // (1024 * 1024)
        if free_mb < 100:
            yield None, f"❌ Not enough disk space ({free_mb} MB free). Please free up space.", ""
            return
    except Exception:
        pass

    # Resolve video path
    video_path = None
    if youtube_url and youtube_url.strip():
        yield None, "Downloading YouTube...", ""
        from video_utils import download_video

        video_path = download_video(youtube_url)
    elif tiktok_url and tiktok_url.strip():
        yield None, "Downloading TikTok...", ""
        from video_utils import download_video

        video_path = download_video(tiktok_url)
    elif video_input is not None:
        video_path = video_input.name if hasattr(video_input, "name") else video_input

    if not video_path or not os.path.exists(video_path):
        yield None, "No valid video input provided", ""
        return

    # Start processing
    import components.app_state as app_state

    app_state.stop_flag = False
    app_state.running_stream = True

    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    MAX_DURATION_SEC = 180
    src_duration = src_frames / src_fps if src_fps > 0 else 0
    if src_duration > MAX_DURATION_SEC:
        trimmed_path = os.path.join(_best_temp_dir(), f"_trim_{os.getpid()}.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                video_path,
                "-t",
                str(MAX_DURATION_SEC),
                "-c",
                "copy",
                trimmed_path,
            ],
            capture_output=True,
        )
        if os.path.exists(trimmed_path) and os.path.getsize(trimmed_path) > 0:
            video_path = trimmed_path
            src_frames = int(MAX_DURATION_SEC * src_fps)
            yield None, f"Video trimmed to {MAX_DURATION_SEC//60} min for faster processing.", ""

    MAX_PROC_FPS = 10.0
    frame_skip = max(1, round(src_fps / MAX_PROC_FPS))
    fps = src_fps / frame_skip
    total_frames = max(1, src_frames // frame_skip)

    lang_code = "ar" if language == "Arabic" else "en"

    yield None, "Loading AI models (first run may download Whisper large-v3 ~3GB)...", ""
    audio_model = get_whisper(lang_code)
    action_recognizer = get_yolo()

    yield None, "Step 1/3: Extracting audio...", ""

    tmp_dir = _best_temp_dir()
    temp_audio_path = os.path.join(tmp_dir, f"_aud_{os.getpid()}.wav")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            temp_audio_path,
        ],
        capture_output=True,
    )

    adv_proc = AdvancedSubtitleProcessor()

    if enable_advanced:
        subtitle_config = adv_proc.get_config(
            font_size=font_size,
            font_color=font_color,
            position=position.replace(" ", "_").lower(),
            effect=effect_type.split(" ")[0].lower(),
            outline=outline,
            shadow=shadow,
            opacity=opacity,
        )
        effect_map = {v: k for k, v in adv_proc.effects.items()}
        if effect_type in effect_map:
            subtitle_config["effect"] = effect_map[effect_type]
        position_map = {v: k for k, v in adv_proc.positions.items()}
        if position in position_map:
            subtitle_config["position"] = position_map[position]
    else:
        subtitle_config = adv_proc.get_config(
            font_size=36,
            font_color="Yellow",
            position="bottom",
            effect="none",
            outline=3,
            shadow=3,
            opacity=1.0,
        )

    subtitle_config["language"] = lang_code

    segments_list = []
    subtitle_overlays = {}
    whisper_done = threading.Event()

    if lang_code == "ar":
        transcribe_opts = {
            "language": "ar",
            "vad_filter": True,
            "vad_parameters": {"threshold": 0.3},
            "initial_prompt": "This is an Arabic audio recording.",
            "beam_size": 2,
            "best_of": 1,
            "temperature": 0.0,
            "no_speech_threshold": 0.3,
        }
    else:
        transcribe_opts = {
            "language": "en",
            "vad_filter": True,
            "vad_parameters": {"threshold": 0.3},
            "beam_size": 3,
            "temperature": 0.0,
            "condition_on_previous_text": True,
            "no_speech_threshold": 0.3,
        }

    def whisper_thread_fn():
        try:
            segs, _ = audio_model.transcribe(temp_audio_path, **transcribe_opts)
            for seg in segs:
                if app_state.stop_flag:
                    break
                entry = {"start": seg.start, "end": seg.end, "text": seg.text}
                segments_list.append(entry)
                key = seg.text
                if key not in subtitle_overlays:
                    subtitle_overlays[key] = prerender_subtitle(
                        seg.text, subtitle_config, width, height
                    )
        finally:
            try:
                os.unlink(temp_audio_path)
            except Exception:
                pass
            whisper_done.set()

    threading.Thread(
        target=whisper_thread_fn,
        daemon=True,
        name="WhisperThread",
    ).start()

    yield None, f"Step 2/3: Processing video ({total_frames} frames) — Whisper running in parallel...", ""

    _project_dir = os.path.dirname(os.path.abspath(__file__))
    _out_dir = os.path.join(_project_dir, "..", "outputs")
    _out_dir = os.path.abspath(_out_dir)
    os.makedirs(_out_dir, exist_ok=True)

    final_path = os.path.join(_out_dir, f"output_{os.getpid()}.mp4")

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "bgr24",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        video_path,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-shortest",
        final_path,
    ]

    ffmpeg_proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )

    frame_queue = queue.Queue(maxsize=120)
    write_queue = queue.Queue(maxsize=120)
    ffmpeg_queue = queue.Queue(maxsize=60)

    action_events = []
    recent_action_strs = set()
    scene_summarizer = SceneSummarizer(interval_sec=4.0)

    def reader_thread():
        r_cap = cv2.VideoCapture(video_path)
        src_idx = 0
        while not app_state.stop_flag and r_cap.isOpened():
            ret, frame = r_cap.read()
            if not ret:
                break
            if src_idx % frame_skip == 0:
                frame_queue.put(frame)
            src_idx += 1
        r_cap.release()
        frame_queue.put(None)

    def ffmpeg_writer_thread():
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

    MOTION_THRESHOLD = 0.012
    MAX_SKIP_FRAMES = 5

    def yolo_thread():
        f_count = 0
        frames_since_yolo = MAX_SKIP_FRAMES
        prev_small = None

        while not app_state.stop_flag:
            frame = frame_queue.get()
            if frame is None:
                write_queue.put(None)
                break

            f_count += 1
            curr_t = f_count * frame_skip / src_fps

            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_NEAREST)

            if prev_small is not None:
                motion = cv2.absdiff(small, prev_small).mean() / 255.0
                run_yolo = motion > MOTION_THRESHOLD or frames_since_yolo >= MAX_SKIP_FRAMES
            else:
                run_yolo = True

            prev_small = small

            if run_yolo:
                ann_frame, _, actions = action_recognizer.detect(
                    frame,
                    draw=True,
                    elapsed_frames=frames_since_yolo + 1,
                )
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

    while not app_state.stop_flag:
        item = write_queue.get()
        if item is None:
            break

        ann_frame, curr_t, f_count = item

        scene_summarizer.try_caption(ann_frame, curr_t)
        ffmpeg_queue.put(ann_frame.tobytes())

        processed_count += 1
        if processed_count % 20 == 0:
            pct = int(processed_count / max(total_frames, 1) * 100)
            yield None, f"Step 2/3: Processing {processed_count}/{total_frames} frames ({pct}%)...", ""

    yield None, "Step 3/3: Waiting for audio transcription to finish...", ""
    whisper_done.wait(timeout=600)

    yield None, "Step 3/3: Finalizing video encoding...", ""
    ffmpeg_queue.put(None)
    ffmpeg_proc.wait()

    if app_state.stop_flag:
        yield None, "Processing stopped", ""
        return

    # Burn subtitles
    if segments_list:
        yield None, "Step 3/3: Burning subtitles into video...", ""

        srt_path = final_path.replace(".mp4", ".srt")
        temp_path = final_path.replace(".mp4", "_sub.mp4")
        generate_srt_from_segments(segments_list, srt_path)

        is_arabic = lang_code == "ar"
        font_name = "Tahoma" if is_arabic else "Arial"
        alignment = 2
        style = (
            f"FontName={font_name},FontSize=22,"
            f"PrimaryColour=&H00FFFF00,"
            f"OutlineColour=&H00000000,"
            f"Outline=2,Shadow=1,"
            f"Alignment={alignment},MarginV=40,"
            f"Bold=1"
        )

        srt_escaped = srt_path.replace('\\', '/').replace(':', '\\:')

        sub_result = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                final_path,
                "-vf",
                f"subtitles='{srt_escaped}':force_style='{style}'",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-c:a",
                "copy",
                temp_path,
            ],
            capture_output=True,
        )

        if (
            sub_result.returncode == 0
            and os.path.exists(temp_path)
            and os.path.getsize(temp_path) > 0
        ):
            try:
                os.replace(temp_path, final_path)
            except OSError:
                import shutil

                shutil.copy2(temp_path, final_path)
                try:
                    os.remove(temp_path)
                except Exception:
                    pass

        try:
            os.remove(srt_path)
        except Exception:
            pass

    app_state.running_stream = False

    # Cleanup older outputs
    try:
        _out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs")
        _out_dir = os.path.abspath(_out_dir)
        all_outputs = sorted(
            [f for f in os.listdir(_out_dir) if f.endswith(".mp4")],
            key=lambda f: os.path.getmtime(os.path.join(_out_dir, f)),
        )
        for old_f in all_outputs[:-2]:
            try:
                os.remove(os.path.join(_out_dir, old_f))
            except Exception:
                pass
    except Exception:
        pass

    duration_sec = src_frames / src_fps if src_fps > 0 else 0
    scene_summarizer.finish()
    scene_desc = scene_summarizer.get_scene_description()
    summary = generate_summary(
        segments_list, action_events, duration_sec, scene_desc, lang_code
    )

    if os.path.exists(final_path) and os.path.getsize(final_path) > 0:
        yield final_path, "✅ Done!", summary
    else:
        yield None, "❌ FFmpeg failed to produce output. Check that FFmpeg is installed.", ""

