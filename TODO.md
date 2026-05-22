# TODO - Modular refactor (split functions into components)

- [ ] Create `components/` package (with `__init__.py`).
- [ ] Move Whisper caching/singleton: `get_whisper` into `components/whisper_manager.py`.
- [ ] Move YOLO caching/singleton: `get_yolo` into `components/yolo_manager.py`.
- [ ] Move transcript helpers: `_clean_transcript`, `_smart_summarize` into `components/transcript_utils.py`.
- [ ] Move summary builder: `generate_summary` into `components/summary_generator.py`.
- [ ] Move SRT generation: `generate_srt_from_segments` into `components/srt_generator.py`.
- [ ] Move temp-path helper: `_best_temp_dir` into `components/temp_utils.py`.
- [ ] Move app global stop flags + `stop_processing` into `components/app_state.py`.
- [ ] Move Gradio UI creation into `components/gradio_ui.py`.
- [ ] Move multithreaded pipeline into `components/video_pipeline.py` and update imports.
- [x] Refactor `app.py` to become a thin entrypoint: keep symlink patch, preload thread, launch, and call `create_interface()`.

- [x] Validate: run a syntax check/import and run `python app.py` (or `run.bat`).



