import os
import time
import shutil
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# Local project imports (keeping your setup intact)
import components.app_state as app_state
from components.temp_utils import _best_temp_dir
from components.summary_generator import generate_summary

# 1. Define the Pydantic schema for structured subtitle segments
class SubtitleSegment(BaseModel):
    start: float = Field(description="Start time of the spoken segment in seconds (e.g., 1.5)")
    end: float = Field(description="End time of the spoken segment in seconds (e.g., 4.2)")
    text: str = Field(description="The exact text spoken in this segment in its native language (Arabic script or English text)")

class TranscriptSchema(BaseModel):
    segments: list[SubtitleSegment]

def process_video_with_captions(
    video_input,
    youtube_url,
    tiktok_url,
    language, # Keeps signature parity; Gemini will use this as a hint or auto-detect
):
    """
    Refactored processing function utilizing the Gemini API for robust, 
    multilingual (Arabic/English) dynamic transcription and timestamp tracking.
    """
    # Disk space guard
    try:
        tmp = _best_temp_dir()
        free_mb = shutil.disk_usage(tmp).free // (1024 * 1024)
        if free_mb < 100:
            yield None, f"❌ Not enough disk space ({free_mb} MB free)."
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
        yield None, "No valid video input provided"
        return

    # Start API configuration
    app_state.stop_flag = False
    app_state.running_stream = True

    # Initialize the modern Gemini Client
    # Ensure GEMINI_API_KEY is set in your environment variables
    client = genai.Client()

    yield None, "Uploading video to Gemini File API..."
    try:
        video_file = client.files.upload(file=video_path)
    except Exception as e:
        yield None, f"❌ Failed to upload video to Gemini API: {str(e)}"
        return

    # Poll the File API state until processed
    while video_file.state.name == "PROCESSING":
        if app_state.stop_flag:
            yield None, "Processing canceled by user."
            return
        yield None, "Gemini is processing and analyzing video track layers..."
        time.sleep(5)
        video_file = client.files.get(name=video_file.name)

    if video_file.state.name == "FAILED":
        yield None, f"❌ Gemini file processing failed: {video_file.error.message}"
        return

    yield None, "Transcribing audio (Detecting Arabic & English spoken lanes)..."

    prompt = f"""
    Analyze the audio track of this video and generate an accurate speech-to-text transcription.
    
    Instructions:
    1. Detect the spoken language dynamically. The video may switch back and forth between Arabic and English.
    2. Transcription must be in the exact native script of the speaker (Write Arabic text for Arabic sections, English text for English sections).
    3. Break down the speech into natural, digestible subtitle segments with accurate float start and end timestamps.
    4. Current reference preference hint provided by user setting: {language}. However, give absolute priority to what is physically spoken in the track.
    """

    try:
        # Use gemini-2.5-flash for speed and structural accuracy
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[video_file, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TranscriptSchema,
                temperature=0.0,
            ),
        )
        
        # Parse the structured response back into your original list format
        structured_data = TranscriptSchema.model_validate_json(response.text)
        segments_list = [
            {"start": seg.start, "end": seg.end, "text": seg.text} 
            for seg in structured_data.segments
        ]
        
    except Exception as e:
        yield None, f"❌ Error during transcription generation: {str(e)}"
        return
    finally:
        # Guarantee cleanup of remote storage resources
        print(f"Cleaning up File API resource: {video_file.name}")
        client.files.delete(name=video_file.name)

    # Convert native segments back into your standard summary pipeline
    yield None, "Generating comprehensive execution summary..."
    
    # Simple calculation mock for context
    duration_sec = segments_list[-1]["end"] if segments_list else 0.0
    action_events = ["[Gemini API Auto-Audio Detection] Processed successfully."]
    scene_desc = "Audio track analysis captured seamlessly across language lanes."
    
    lang_code = "ar" if language == "Arabic" else "en"
    summary = generate_summary(
        segments_list, action_events, duration_sec, scene_desc, lang_code
    )

    app_state.running_stream = False
    
    # Return the file path (if your system depends on it) alongside the summary markdown
    yield video_path, summary