import cv2
import threading
import time
import queue
from collections import deque
import numpy as np
import torch
from action_recognition import ActionRecognizer
from faster_whisper import WhisperModel

class StreamProcessor:
    def __init__(self, source=0, model_size="tiny", language="en"):
        """
        Initialize the stream processor.
        source: 0 (webcam) or video file path.
        model_size: whisper model size (tiny/base/small/medium/large).
        language: 'en' or 'ar'.
        """
        self.source = source
        self.language = language
        
        # Models
        self.action_recognizer = ActionRecognizer()
        
        # Use 'medium' model for Arabic for much better accuracy, keep user choice for English
        if language == "ar" and model_size in ("tiny", "small"):
            model_size = "medium"
            print("📢 Upgraded Whisper model to 'medium' for best Arabic accuracy")
        
        # Check for GPU for Whisper
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        print(f"Loading Whisper ({model_size}) on {device.upper()}...")
        self.audio_model = WhisperModel(model_size, device=device, compute_type=compute_type)
        if device == "cuda":
            print("✅ Whisper GPU acceleration enabled!")
        
        # State
        self.running = False
        self.frame_queue = queue.Queue(maxsize=30)
        self.result_queue = queue.Queue()
        self.log_buffer = deque(maxlen=50) # Store recent logs
        self.caption_buffer = deque(maxlen=10) # Store recent captions
        
        # Audio simulation (since we can't easily capture system audio in Python across platforms reliably without complex dependencies like PyAudio/sounddevice which might fail on some envs. For this project, we might need to handle audio from video file or just mic if source is 0).
        # We will assume:
        # If Source is File -> Extract Audio track.
        # If Source is Webcam -> Use Microphone (requires PyAudio usually, but we have SpeechRecognition in requirements).
        
    # Audio Processor
    def _audio_loop(self):
        import speech_recognition as sr
        r = sr.Recognizer()
        
        # If webcam, use Mic
        if self.source == 0:
            with sr.Microphone() as source:
                r.adjust_for_ambient_noise(source)
                while self.running:
                    try:
                        # Listen for short chunks
                        audio = r.listen(source, timeout=1, phrase_time_limit=5)
                        
                        # Transcribe with Whisper (or fast whisper if we adapted it, 
                        # but sr supports google/whisper api too. 
                        # We use our local whisper model on the raw bytes if possible, 
                        # or just utilize sr's recognize_google for speed/demo reliability if local whisper is heavy).
                        # Let's use the local self.audio_model (Faster Whisper)
                        
                        # Faster Whisper expects file or array. 
                        # SR AudioData -> wav bytes -> np array
                        wav_data = audio.get_wav_data()
                        
                        # We can write to temp file or simpler: use sr.recognize_google for the demo 
                        # to avoid complex buffer logic, OR use our model.
                        # The user asked to KEEP the method (Whisper).
                        
                        # Write temp
                        with open("temp_live.wav", "wb") as f:
                            f.write(wav_data)
                            
                        transcribe_opts = {"language": self.language, "vad_filter": True}
                        if self.language == "ar":
                            transcribe_opts["initial_prompt"] = "This is an Arabic audio recording."
                        segments, _ = self.audio_model.transcribe("temp_live.wav", **transcribe_opts)
                        
                        text = " ".join([s.text for s in segments])
                        if text.strip():
                            timestamp = time.strftime("%H:%M:%S")
                            caption_entry = f"[{timestamp}] 🎤 {text}"
                            self.caption_buffer.append(caption_entry)
                            self.result_queue.put((None, [f"[{timestamp}] 🎤 Caption: {text}"], True))
                            
                    except Exception as e:
                        # Timeout or other error
                        pass
        else:
            # Video file audio processing
            self._process_video_audio()
    
    def _process_video_audio(self):
        """Extract and transcribe audio from video file"""
        import subprocess
        import os
        import tempfile
        
        # Get source path
        source_path = self.source
        if hasattr(source_path, 'name'):
            source_path = source_path.name
            
        if not source_path or not os.path.exists(source_path):
            print(f"Video file not found: {source_path}")
            return
            
        try:
            # Extract audio using ffmpeg to a temp WAV file
            temp_audio = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            temp_audio_path = temp_audio.name
            temp_audio.close()
            
            print(f"Extracting audio from: {source_path}")
            
            # Use ffmpeg to extract audio
            result = subprocess.run([
                "ffmpeg", "-y", "-i", source_path,
                "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                temp_audio_path
            ], capture_output=True, text=True)
            
            if result.returncode != 0:
                # FFmpeg might not be available, try alternative
                print("FFmpeg not available, trying alternative method...")
                self._transcribe_with_pydub(source_path)
                return
                
            if not os.path.exists(temp_audio_path):
                print("Audio extraction failed")
                return
                
            print("Transcribing audio...")
            
            # Transcribe the audio file
            lang = "ar" if self.language == "ar" else "en"
            transcribe_opts = {"language": lang, "vad_filter": True}
            if lang == "ar":
                transcribe_opts["initial_prompt"] = "This is an Arabic audio recording."
            segments, info = self.audio_model.transcribe(temp_audio_path, **transcribe_opts)
            
            for segment in segments:
                if not self.running:
                    break
                    
                text = segment.text.strip()
                if text:
                    # Format timestamp from segment
                    start_time = time.strftime("%H:%M:%S", time.gmtime(segment.start))
                    caption_entry = f"[{start_time}] 🎤 {text}"
                    self.caption_buffer.append(caption_entry)
                    
            # Clean up
            try:
                os.unlink(temp_audio_path)
            except:
                pass
                
        except Exception as e:
            print(f"Audio processing error: {e}")
            self._transcribe_with_pydub(source_path)
    
    def _transcribe_with_pydub(self, source_path):
        """Fallback method using pydub for audio extraction"""
        try:
            from pydub import AudioSegment
            import tempfile
            import os
            
            print("Using pydub for audio extraction...")
            
            # Load video audio
            audio = AudioSegment.from_file(source_path)
            
            # Export to temp WAV
            temp_audio = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            temp_path = temp_audio.name
            temp_audio.close()
            
            audio.export(temp_path, format="wav")
            
            # Transcribe
            lang = "ar" if self.language == "ar" else "en"
            transcribe_opts = {"language": lang, "vad_filter": True}
            if lang == "ar":
                transcribe_opts["initial_prompt"] = "This is an Arabic audio recording."
            segments, _ = self.audio_model.transcribe(temp_path, **transcribe_opts)
            
            for segment in segments:
                if not self.running:
                    break
                text = segment.text.strip()
                if text:
                    start_time = time.strftime("%H:%M:%S", time.gmtime(segment.start))
                    caption_entry = f"[{start_time}] 🎤 {text}"
                    self.caption_buffer.append(caption_entry)
            
            # Clean up
            try:
                os.unlink(temp_path)
            except:
                pass
                
        except Exception as e:
            print(f"Pydub fallback failed: {e}")
            # Add a placeholder caption
            self.caption_buffer.append("[00:00:00] 🎤 (Audio extraction unavailable - install ffmpeg)")

    def start(self):
        """Start all processing threads"""
        self.running = True
        
        # Start threads
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.audio_thread = threading.Thread(target=self._audio_loop, daemon=True)
        
        self.capture_thread.start()
        self.process_thread.start()
        self.audio_thread.start()
        
    def stop(self):
        """Stop all processing threads"""
        self.running = False
        # Daemon threads will stop when main thread stops

    def _capture_loop(self):
        """Capture frames from video source"""
        # Handle file path from Gradio File component
        source = self.source
        if hasattr(source, 'name'):  # Gradio file object
            source = source.name
            
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"Error: Could not open video source: {source}")
            return
            
        while self.running:
            ret, frame = cap.read()
            if not ret:
                if source != 0:  # Video file ended, loop
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
                
            # Put frame in queue (drop old if full)
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except:
                    pass
            self.frame_queue.put(frame)
            time.sleep(0.033)  # ~30 FPS
            
        cap.release()
    
    def _process_loop(self):
        """Process frames with YOLO action recognition"""
        while self.running:
            try:
                frame = self.frame_queue.get(timeout=0.5)
            except:
                continue
                
            # Run unified YOLOv8-pose recognition
            processed_frame, detections, pose_actions = self.action_recognizer.detect(frame, draw=True)
            
            # Create log entries for new detections
            events = []
            timestamp = time.strftime("%H:%M:%S")
            for det in detections:
                label = det.get("label", "object")
                conf = det.get("conf", 0)
                events.append(f"[{timestamp}] 🎯 Object: {label} ({conf:.2f})")
            
            for action in pose_actions:
                if action != "🧍 Standing":
                    events.append(f"[{timestamp}] 🏃 Pose: {action}")
            
            # Store results (frame, events, is_caption=False)
            self.result_queue.put((processed_frame, events, False))
            
            # Update log buffer
            for e in events:
                self.log_buffer.append(e)
                
    def get_latest_frame(self):
        """Get most recent processed frame, detection logs, and captions"""
        frame = None
        all_events = list(self.log_buffer)
        
        # Drain result queue to get latest frame
        while not self.result_queue.empty():
            try:
                item = self.result_queue.get_nowait()
                if len(item) == 3:
                    f, events, is_caption = item
                else:
                    f, events = item
                    is_caption = False
                    
                if f is not None:
                    frame = f
                all_events.extend(events)
            except:
                break
        
        # Convert BGR to RGB for Gradio
        if frame is not None:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Get captions from caption buffer
        captions = list(self.caption_buffer)
            
        return frame, all_events, captions

    def generate_summary(self, text_log):
        """Generate short summary of recent events/text using Ollama"""
        if not text_log:
            return ""

        prompt = f"Summarize these live stream events into one sentence ({self.language}):\n" + "\n".join(text_log[-10:])
        try:
            import ollama
            response = ollama.chat(model='mistral', messages=[{'role': 'user', 'content': prompt}])
            return response['message']['content']
        except Exception:
            return "Summary unavailable."


