import yt_dlp
import os
import subprocess
import torch
from faster_whisper import WhisperModel


class YouTubeSTT:
    def __init__(self):
        print("Loading Whisper model...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        self.model = WhisperModel("small", device=device, compute_type=compute_type)

    def download_audio(self, url):
        ydl_opts = {
            "format": "bestaudio/best",
            "quiet": True,
            "outtmpl": "temp_audio.%(ext)s",
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }],
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        for ext in ["wav", "mp3", "m4a", "webm"]:
            f = f"temp_audio.{ext}"
            if os.path.exists(f):
                return f

        raise FileNotFoundError("Audio download failed.")

    def transcribe(self, audio_path):
        print("Transcribing...")
        segments, _ = self.model.transcribe(audio_path, vad_filter=True)
        return " ".join(seg.text for seg in segments).strip()

    def summarize(self, text):
        prompt = f"Summarize this text into clear bullet points:\n\n{text}"
        result = subprocess.run(
            ["ollama", "run", "mistral"],
            input=prompt,
            text=True,
            capture_output=True
        )
        return result.stdout

    def process(self, url):
        audio = self.download_audio(url)
        text = self.transcribe(audio)

        if os.path.exists(audio):
            os.remove(audio)

        summary = self.summarize(text)
        return text, summary
