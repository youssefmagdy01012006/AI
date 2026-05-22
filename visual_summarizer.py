import cv2
import torch
import threading
import queue
import numpy as np
from PIL import Image

_BLIP_PROCESSOR = None
_BLIP_MODEL     = None
_BLIP_LOCK      = threading.Lock()


def _load_blip() -> bool:
    global _BLIP_PROCESSOR, _BLIP_MODEL
    if _BLIP_MODEL is not None:
        return True
    with _BLIP_LOCK:
        if _BLIP_MODEL is not None:
            return True
        try:
            from transformers import BlipProcessor, BlipForConditionalGeneration
            print("Loading BLIP-1 captioning model (first time only)...")
            _BLIP_PROCESSOR = BlipProcessor.from_pretrained(
                "Salesforce/blip-image-captioning-base"
            )
            _BLIP_MODEL = BlipForConditionalGeneration.from_pretrained(
                "Salesforce/blip-image-captioning-base",
                torch_dtype=torch.float32,
            ).eval()
            print("BLIP-1 ready.")
            return True
        except Exception as e:
            print(f"BLIP load failed (visual captions disabled): {e}")
            return False


def _caption_bgr(bgr_frame: np.ndarray) -> str:
    if not _load_blip():
        return ""
    try:
        rgb  = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        img  = Image.fromarray(rgb).resize((384, 384))
        inputs = _BLIP_PROCESSOR(img, return_tensors="pt")
        with torch.no_grad():
            out = _BLIP_MODEL.generate(**inputs, max_new_tokens=40, num_beams=3)
        return _BLIP_PROCESSOR.decode(out[0], skip_special_tokens=True).strip()
    except Exception as e:
        print(f"Caption error: {e}")
        return ""


class SceneSummarizer:
    """
    Non-blocking visual captioner.
    Frames are queued and captioned in a background thread so the main
    processing pipeline is never blocked — even during model download.
    """

    def __init__(self, interval_sec: float = 4.0):
        self.interval   = interval_sec
        self._last_t    = -interval_sec
        self.captions   = []          # filled by background thread
        self._q         = queue.Queue(maxsize=20)
        self._done      = False

        # Start background captioning thread immediately
        t = threading.Thread(target=self._worker, daemon=True, name="BLIPThread")
        t.start()

    def try_caption(self, bgr_frame: np.ndarray, timestamp: float) -> None:
        """Non-blocking — just enqueue the frame if interval elapsed."""
        if timestamp - self._last_t < self.interval:
            return
        self._last_t = timestamp
        try:
            # Store a small copy so we don't hold the full frame in memory
            small = cv2.resize(bgr_frame, (384, 384))
            self._q.put_nowait((timestamp, small))
        except queue.Full:
            pass   # skip frame if queue is backed up

    def finish(self) -> None:
        """Signal worker to stop after draining the queue."""
        self._q.put(None)

    def _worker(self):
        while True:
            item = self._q.get()
            if item is None:
                break
            timestamp, frame = item
            cap = _caption_bgr(frame)
            if cap:
                self.captions.append((timestamp, cap))

    def get_scene_description(self) -> str:
        """Call after finish() — returns deduplicated scene description."""
        if not self.captions:
            return ""

        unique, prev = [], ""
        for _, cap in self.captions:
            if cap.lower() != prev.lower():
                unique.append(cap)
                prev = cap

        if not unique:
            return self.captions[0][1].capitalize() + "."
        if len(unique) == 1:
            return unique[0].capitalize() + "."

        joined = ". ".join(c.rstrip(".") for c in unique[:4])
        return joined.capitalize() + "."
