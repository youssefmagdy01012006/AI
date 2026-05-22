import gradio as gr

from subtitle_renderer import AdvancedSubtitleProcessor


def create_interface():
    dummy_proc = AdvancedSubtitleProcessor()

    with gr.Blocks(title="AI Action Recognition + Live Captions", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🍵 Multi-Person Action Tracker & Live Captions\n"
            "### Real-time YOLOv8-Pose • 3-Stage Multi-Threaded • Global AI Pipeline"
        )

        with gr.Row():
            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.Tab("📂 Upload File"):
                        video_input = gr.File(
                            label="Video File",
                            file_types=[".mp4", ".avi", ".mov", ".mkv"],
                        )
                    with gr.Tab("🎬 YouTube URL"):
                        youtube_text = gr.Textbox(label="YouTube Link")
                    with gr.Tab("📝 TikTok URL"):
                        tiktok_text = gr.Textbox(label="TikTok Link")

                lang_radio = gr.Radio(
                    ["English", "Arabic"], label="🌐 Audio Language", value="English"
                )

                with gr.Accordion("✨ Advanced Subtitle Styling (Optional)", open=False):
                    enable_adv = gr.Checkbox(label="Enable Advanced Effects", value=False)
                    with gr.Row():
                        font_size_slider = gr.Slider(20, 80, value=30, label="Size")
                        font_color_drop = gr.Dropdown(
                            choices=list(dummy_proc.colors.keys()),
                            value="Yellow",
                            label="Color",
                        )
                    with gr.Row():
                        effect_drop = gr.Dropdown(
                            choices=list(dummy_proc.effects.values()),
                            value="Smooth Fade",
                            label="Animation",
                        )
                        pos_drop = gr.Dropdown(
                            choices=list(dummy_proc.positions.values()),
                            value="Bottom Center",
                            label="Position",
                        )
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
                gr.Markdown("### 👥 Stream Summary")
                summary_box = gr.Textbox(
                    label="",
                    lines=18,
                    interactive=False,
                    placeholder="Summary will appear here after processing...",
                )
                gr.Markdown(
                    "### ⚡ Performance Profiling:\n"
                    "- YOLO11n-Pose + ONNX Runtime\n"
                    "- Adaptive Motion-Based Detection\n"
                    "- Parallel Whisper + YOLO Pipeline\n"
                    "- Netflix-Style Subtitles\n"
                    "- 3-Thread Producer/Consumer Queue"
                )

        # ---- Callbacks (THIS WAS MISSING AFTER THE SPLIT) ----
        from components.video_pipeline import process_video_with_captions
        from components.app_state import stop_processing

        process_btn.click(
            process_video_with_captions,
            [
                video_input,
                youtube_text,
                tiktok_text,
                lang_radio,
                enable_adv,
                font_size_slider,
                font_color_drop,
                effect_drop,
                pos_drop,
                outline_slider,
                shadow_slider,
                opacity_slider,
            ],
            [video_output, status, summary_box],
        )
        stop_btn.click(stop_processing, None, status)

    return demo
