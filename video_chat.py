import yt_dlp
import whisper
import os
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import PromptTemplate

class YouTubeSTT:
    def __init__(self):
        print("Loading Whisper model...")
        self.model = whisper.load_model("base")

        print("Loading Ollama model (for summary)...")
        self.llm = ChatOllama(model="mistral")  # You can change the model if needed

    def download_audio(self, url):
        """Download audio from YouTube using yt_dlp."""
        ydl_opts = {
            "format": "bestaudio/best",
            "quiet": True,
            "outtmpl": "temp_audio.%(ext)s"
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        # Look for downloaded audio file
        for ext in ["mp3", "m4a", "wav", "webm"]:
            file = f"temp_audio.{ext}"
            if os.path.exists(file):
                return file

        raise FileNotFoundError("Audio file not found after download.")

    def transcribe(self, audio_path):
        """Convert audio to text using Whisper."""
        print("Transcribing...")
        result = self.model.transcribe(audio_path)
        return result["text"]

    def summarize(self, text):
        """Summarize text using Ollama LLM."""
        prompt = PromptTemplate.from_template("""
        Summarize this text into clear bullet points:
        {text}
        """)
        chain = prompt | self.llm
        return chain.invoke({"text": text})

    def process(self, url):
        """Full pipeline: download → transcribe → summarize."""
        audio = self.download_audio(url)
        text = self.transcribe(audio)

        # cleanup
        if os.path.exists(audio):
            os.remove(audio)

        summary = self.summarize(text)
        return text, summary
