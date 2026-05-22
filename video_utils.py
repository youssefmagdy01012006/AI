import os
import tempfile
import yt_dlp
import re
import unicodedata

def normalize_url(url: str) -> str:
    """Convert YouTube Shorts URLs to standard watch URLs so yt-dlp handles them correctly."""
    import re
    # youtube.com/shorts/VIDEO_ID → youtube.com/watch?v=VIDEO_ID
    m = re.search(r'youtube\.com/shorts/([A-Za-z0-9_\-]+)', url)
    if m:
        return f"https://www.youtube.com/watch?v={m.group(1)}"
    return url

def detect_platform(url):
    """Detect platform type from URL"""
    if 'tiktok.com' in url or 'vm.tiktok.com' in url:
        return 'tiktok'
    elif 'youtube.com' in url or 'youtu.be' in url:
        return 'youtube'
    else:
        return 'unknown'

def create_safe_filename(original_name):
    """Create safe filename (clean special characters)"""
    # Normalize unicode characters
    normalized = unicodedata.normalize('NFKD', original_name)
    
    # Replace common non-ascii chars if needed, but keeping it simple for now
    # Keep only alphanumeric characters, hyphens and underscores
    safe_name = re.sub(r'[^\w\-_.]', '_', normalized)
    
    # Convert multiple underscores to single
    safe_name = re.sub(r'_+', '_', safe_name)
    
    # Remove leading and trailing underscores
    safe_name = safe_name.strip('_')
    
    # Shorten if too long
    if len(safe_name) > 100:
        name_part, ext = os.path.splitext(safe_name)
        safe_name = name_part[:90] + ext
    
    return safe_name

def download_video(url, output_dir=None):
    """
    Download video from YouTube (including Shorts) / TikTok.
    Returns: path to downloaded video file.
    """
    if output_dir is None:
        output_dir = tempfile.gettempdir()

    url = normalize_url(url)          # convert Shorts → watch URL
    platform = detect_platform(url)
    print(f"Downloading video... (Platform: {platform.upper()}, URL: {url})")

    temp_dir = tempfile.mkdtemp()

    # Format preference: mp4 up to 720p first, then fallbacks
    if platform == 'tiktok':
        format_options = ['best[ext=mp4]', 'best', 'worst[ext=mp4]']
    else:
        format_options = [
            'bestvideo[ext=mp4][height<=720]+bestaudio[ext=m4a]/best[ext=mp4][height<=720]',
            'best[ext=mp4]',
            'bestvideo+bestaudio/best',
            'worst',
        ]
    
    video_path = None
    
    for format_code in format_options:
        try:
            print(f"Trying format '{format_code}'...")
            
            opts = {
                'outtmpl': os.path.join(temp_dir, '%(title)s.%(ext)s'),
                'format': format_code,
                'noplaylist': True,
                'no_warnings': False,
                'extractaudio': False,
                'merge_output_format': 'mp4',
            }
            
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
                
            # Find downloaded file
            video_files = [f for f in os.listdir(temp_dir) if f.endswith(('.mp4', '.webm', '.mkv', '.mov'))]
            
            if video_files:
                original_path = os.path.join(temp_dir, video_files[0])
                
                # Move to output dir with safe name
                safe_name = create_safe_filename(video_files[0])
                final_path = os.path.join(output_dir, safe_name)
                
                import shutil
                shutil.move(original_path, final_path)
                
                # Cleanup temp dir
                try:
                    os.rmdir(temp_dir)
                except:
                    pass
                    
                print(f"Download successful: {final_path}")
                return final_path
                
        except Exception as e:
            print(f"Format '{format_code}' failed: {str(e)[:100]}...")
            continue
            
    if os.path.exists(temp_dir):
        try:
            import shutil
            shutil.rmtree(temp_dir)
        except:
            pass
            
    raise Exception("Failed to download video. Please check the URL or try a different video.")
