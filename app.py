import os
import time
import streamlit as st
from google import genai
import tempfile
from pydantic import BaseModel, Field
from google.genai import types

# Define the structured output format for Gemini
class SubtitleSegment(BaseModel):
    start: float = Field(description="Start time of the spoken segment in seconds")
    end: float = Field(description="End time of the spoken segment in seconds")
    text: str = Field(description="The exact text spoken in its native language script (Arabic or English)")

class TranscriptSchema(BaseModel):
    segments: list[SubtitleSegment]

def format_seconds_to_srt_time(seconds: float) -> str:
    """Converts a float number of seconds to the standard SRT time format: HH:MM:SS,mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    milliseconds = int(round((seconds % 1) * 1000))
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"

def generate_srt_string(segments: list[SubtitleSegment]) -> str:
    """Generates standard SRT file contents from a list of segments."""
    srt_lines = []
    for index, seg in enumerate(segments, start=1):
        start_time = format_seconds_to_srt_time(seg.start)
        end_time = format_seconds_to_srt_time(seg.end)
        srt_lines.append(f"{index}")
        srt_lines.append(f"{start_time} --> {end_time}")
        srt_lines.append(f"{seg.text}\n")
    return "\n".join(srt_lines)

def transcribe_video_via_gemini(video_path: str):
    """Uploads the file to Gemini File API and requests structured transcription."""
    # The client automatically reads the GEMINI_API_KEY environment variable
    # If using local .env file or system environment variables:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)
    # 1. Upload video file to Gemini's remote workspace
    video_file = client.files.upload(file=video_path)
    
    # 2. Poll until Google finishes processing the video track
    while video_file.state.name == "PROCESSING":
        time.sleep(4)
        video_file = client.files.get(name=video_file.name)

    if video_file.state.name == "FAILED":
        raise ValueError(f"Gemini API file extraction failed: {video_file.error.message}")

    # 3. Request dynamic transcription instruction sets
    prompt = """
    Analyze the audio track of this video and generate an accurate speech-to-text transcription.
    
    Requirements:
    1. Automatically detect the spoken language. The file contains English, Arabic, or a code-switched mix of both.
    2. Transcribe exactly what is heard using native scripts (write Arabic in Arabic letters, English in English).
    3. Segment the text sequentially into distinct lines with tight start and end timestamps.
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[video_file, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TranscriptSchema,
                temperature=0.0,
            ),
        )
        # Validate the response matches our structural requirements
        structured_data = TranscriptSchema.model_validate_json(response.text)
        return structured_data.segments
        
    finally:
        # Ensure the file resource is removed from Google Cloud storage
        client.files.delete(name=video_file.name)

# --- Streamlit Dashboard Layout UI ---
st.set_page_config(page_title="Multilingual Subtitle Generator", layout="centered")
st.title("🎬 Multilingual Subtitle Exporter")
st.write("Upload a video containing English or Arabic speech to automatically extract structured subtitles.")

# Ensure the user has set up their environment key
if not os.environ.get("GEMINI_API_KEY"):
    st.error("🔒 GEMINI_API_KEY environment variable not found. Please set it before running.")
else:
    uploaded_file = st.file_uploader("Choose a video file...", type=["mp4", "mkv", "mov", "avi"])

    if uploaded_file is not None:
        st.video(uploaded_file)
        
        if st.button("🚀 Generate Subtitles", type="primary"):
            with st.spinner("Processing video layers and extracting language audio..."):
                try:
                    # Save local file stream to a temporary directory for processing
                    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as temp_file:
                        temp_file.write(uploaded_file.read())
                        temp_path = temp_file.name
                    
                    # Run the Gemini transcription loop
                    segments = transcribe_video_via_gemini(temp_path)
                    
                    # Cleanup local temporary tracking reference
                    os.unlink(temp_path)
                    
                    if segments:
                        st.success("✨ Subtitles successfully processed!")
                        
                        # Generate the SRT file string content
                        srt_content = generate_srt_string(segments)
                        
                        # Provide downloadable action options
                        st.download_button(
                            label="📥 Download Subtitles (.SRT)",
                            data=srt_content,
                            file_name=f"{os.path.splitext(uploaded_file.name)[0]}.srt",
                            mime="text/srt",
                        )
                        
                        # Display preview window inside the user interface dashboard
                        st.subheader("📝 Subtitle Preview")
                        for index, item in enumerate(segments, 1):
                            st.write(f"**[{index}] ({item.start:.2f}s -> {item.end:.2f}s):** {item.text}")
                    else:
                        st.warning("No clear spoken language lanes detected in the media file.")
                        
                except Exception as e:
                    st.error(f"An unexpected error occurred: {str(e)}")