import torch
from faster_whisper import WhisperModel

GLOBAL_WHISPER_AR = None
GLOBAL_WHISPER_EN = None


def get_whisper(lang: str):
    """Return cached Whisper model for 'ar' or 'en'."""
    global GLOBAL_WHISPER_AR, GLOBAL_WHISPER_EN

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    if lang == "ar":
        if GLOBAL_WHISPER_AR is None:
            model_size = "small"
            print(f"Loading Whisper {model_size} Arabic on {device.upper()}...")
            GLOBAL_WHISPER_AR = WhisperModel(
                model_size, device=device, compute_type=compute_type
            )
        return GLOBAL_WHISPER_AR

    if GLOBAL_WHISPER_EN is None:
        model_size = "small"
        print(f"Loading Whisper {model_size} English on {device.upper()}...")
        GLOBAL_WHISPER_EN = WhisperModel(
            model_size, device=device, compute_type=compute_type
        )

    return GLOBAL_WHISPER_EN

