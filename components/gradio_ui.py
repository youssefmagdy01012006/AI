import gradio as gr


def create_interface():

    with gr.Blocks(title="AI-Powered Speech and Action Recognition with Video Content Summarization", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# AI-Powered Speech and Action Recognition with Video Content Summarization"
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

                with gr.Row():
                    process_btn = gr.Button("▶ Process Video", variant="primary", size="lg")
                    stop_btn = gr.Button("⏹ Stop", variant="stop", size="lg")

                video_output = gr.Video(label="Output Video", height=450)

            with gr.Column(scale=1):
                gr.Markdown("### 👥 Summary")
                summary_box = gr.Textbox(
                    label="",
                    lines=18,
                    interactive=False,
                    placeholder="Summary will appear here after processing...",
                )

        # ---- Callbacks ----
        from components.video_pipeline import process_video_with_captions
        from components.app_state import stop_processing

        process_btn.click(
            process_video_with_captions,
            [
                video_input,
                youtube_text,
                tiktok_text,
                lang_radio,
            ],
            [video_output, summary_box],
        )
        stop_btn.click(stop_processing, None, None)

    return demo
