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

from components.gradio_ui import create_interface
from components.yolo_manager import get_yolo
from components.whisper_manager import get_whisper



if __name__ == "__main__":
    import warnings
    import string
    import threading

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

    # Wire callbacks after UI is created
    # (We keep UI-building in components/gradio_ui.py to isolate presentation.)
    # The gradio_ui.py already returned the Blocks instance.
    demo.queue(max_size=1)

    allowed = [f"{d}:\\" for d in string.ascii_uppercase if os.path.exists(f"{d}\\")]
    demo.launch(inbrowser=True, allowed_paths=allowed, server_port=7860, show_error=True)


