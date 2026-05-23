from PIL import Image, ImageDraw, ImageFont
import numpy as np
import textwrap
import random
import cv2

class AdvancedSubtitleProcessor:
    def __init__(self):
        self.colors = {
            'Yellow': '#FFFF00', 'White': '#FFFFFF', 'Red': '#FF0000',
            'Blue': '#0080FF', 'Green': '#00FF00', 'Purple': '#FF00FF',
            'Orange': '#FF8000', 'Pink': '#FF80C0', 'Gold': '#FFD700',
            'Silver': '#C0C0C0', 'Neon Green': '#39FF14', 'Neon Blue': '#1B03A3',
            'Turquoise': '#40E0D0', 'Lavender': '#E6E6FA', 'Lime': '#32CD32'
        }
        
        self.effects = {
            'fade': 'Smooth Fade', 'slide_up': 'Slide Up', 'slide_down': 'Slide Down', 
            'slide_left': 'Slide Left', 'slide_right': 'Slide Right', 'zoom': 'Zoom In/Out',
            'zoom_in': 'Zoom In', 'zoom_out': 'Zoom Out', 'glow': 'Glow Effect',
            'shake': 'Shake', 'rotate_cw': 'Rotate Clockwise', 'rotate_ccw': 'Rotate Counter-Clockwise', 
            'wave': 'Wave Motion', 'pulse': 'Pulse', 'flip': 'Flip', 'spiral': 'Spiral',
            'elastic': 'Elastic', 'bounce': 'Bounce', 'mixed': 'Mixed (Random)', 'none': 'No Effect'
        }
        
        self.positions = {
            'bottom': 'Bottom Center', 'bottom_left': 'Bottom Left', 'bottom_right': 'Bottom Right',
            'middle': 'Middle Center', 'top': 'Top Center', 'top_left': 'Top Left', 'top_right': 'Top Right'
        }
    
    def get_config(self, font_size=30, font_color='Yellow', position='bottom', 
                   effect='fade', outline=3, shadow=2, opacity=1.0):
        """Helper to create configuration dict"""
        
        # Resolve color hex
        color_hex = font_color
        if font_color in self.colors:
            color_hex = self.colors[font_color]
        elif not font_color.startswith('#'):
             color_hex = '#FFFF00'
             
        return {
            'font_size': font_size,
            'color': color_hex,
            'position': position,
            'effect': effect,
            'outline_size': outline,
            'shadow_size': shadow,
            'opacity': opacity
        }

    def apply_text_effects(self, text, time_position, effect_type):
        """Calculate effect parameters based on time (0.0 to 1.0)"""
        effect_params = {}
        
        if effect_type == 'fade':
            effect_params['alpha'] = min(time_position * 3, 1.0)
        elif effect_type == 'slide_up':
            effect_params['offset_y'] = int(20 * (1 - min(time_position * 2, 1)))
        elif effect_type == 'slide_down':
            effect_params['offset_y'] = int(-20 * (1 - min(time_position * 2, 1)))
        elif effect_type == 'slide_left':
            effect_params['offset_x'] = int(30 * (1 - min(time_position * 2, 1)))
        elif effect_type == 'slide_right':
            effect_params['offset_x'] = int(-30 * (1 - min(time_position * 2, 1)))
        elif effect_type in ['zoom', 'zoom_in']:
            effect_params['scale'] = 0.8 + 0.2 * min(time_position * 2, 1)
        elif effect_type == 'zoom_out':
            effect_params['scale'] = 1.2 - 0.2 * min(time_position * 2, 1)
        elif effect_type == 'pulse':
            effect_params['scale'] = 1 + 0.1 * abs(np.sin(time_position * 6))
        elif effect_type == 'wave':
            wave_factor = 0.05 * np.sin(time_position * 8)
            effect_params['wave_offset'] = int(wave_factor * 10)
        elif effect_type == 'shake':
            if time_position < 0.5:
                effect_params['offset_x'] = random.randint(-2, 2)
                effect_params['offset_y'] = random.randint(-2, 2)
        elif effect_type == 'rotate_cw':
            effect_params['rotation'] = time_position * 360
        elif effect_type == 'mixed':
            effect_params['alpha'] = min(time_position * 2, 1.0)
            effect_params['scale'] = 1 + 0.05 * np.sin(time_position * 4)
            effect_params['offset_y'] = int(5 * np.sin(time_position * 3))
            
        return effect_params

def _is_arabic_text(text):
    """Check if text contains Arabic characters"""
    for char in text:
        if '\u0600' <= char <= '\u06FF' or '\u0750' <= char <= '\u077F' or '\uFB50' <= char <= '\uFDFF' or '\uFE70' <= char <= '\uFEFF':
            return True
    return False

def _reshape_arabic(text):
    """Reshape and reorder Arabic text for correct RTL display"""
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        reshaped = arabic_reshaper.reshape(text)
        bidi_text = get_display(reshaped)
        return bidi_text
    except ImportError:
        print("WARNING: arabic_reshaper/python-bidi not installed. Arabic text may display incorrectly.")
        return text

_processor_singleton = None
_overlay_cache: dict = {}


def _get_processor():
    global _processor_singleton
    if _processor_singleton is None:
        _processor_singleton = AdvancedSubtitleProcessor()
    return _processor_singleton


def prerender_subtitle(text, config, frame_w, frame_h):
    """Render a subtitle text once to an RGBA numpy array and cache it.
    Call this before the video loop so each unique subtitle is built only once.
    """
    if not text:
        return None
    cache_key = (text, frame_w, frame_h, config.get('font_size'), config.get('color'),
                 config.get('position'), config.get('outline_size'), config.get('shadow_size'),
                 config.get('language', 'en'))
    if cache_key in _overlay_cache:
        return _overlay_cache[cache_key]
    overlay = _render_subtitle_rgba(text, config, frame_w, frame_h)
    _overlay_cache[cache_key] = overlay
    return overlay


def apply_subtitle_overlay(frame_bgr, overlay_bgra):
    """Fast in-place composite of a pre-rendered BGRA overlay onto a BGR frame.
    No cvtColor calls — overlay is stored in BGR channel order.
    """
    if overlay_bgra is None:
        return frame_bgr
    alpha = overlay_bgra[:, :, 3:4].astype(np.float32) / 255.0
    out = frame_bgr.astype(np.float32)
    out *= (1.0 - alpha)
    out += overlay_bgra[:, :, :3].astype(np.float32) * alpha
    return out.astype(np.uint8)


def _load_best_font(font_size: int, is_arabic: bool) -> ImageFont.FreeTypeFont:
    """Load the best available font for subtitles — bold preferred."""
    import os as _os
    win_fonts = _os.path.join(_os.environ.get('WINDIR', 'C:\\Windows'), 'Fonts')

    if is_arabic:
        candidates = ["tahoma.ttf", "Tahoma.ttf", "arialuni.ttf", "arial.ttf"]
    else:
        # Bold fonts look much better for subtitles
        candidates = [
            "arialbd.ttf",   # Arial Bold
            "calibrib.ttf",  # Calibri Bold
            "impact.ttf",    # Impact
            "verdanab.ttf",  # Verdana Bold
            "arial.ttf",     # Arial regular fallback
        ]

    for fn in candidates:
        for base in ('', win_fonts + '\\'):
            try:
                return ImageFont.truetype(base + fn, font_size)
            except Exception:
                pass
    return ImageFont.load_default()


def _calc_position(position, frame_w, frame_h, total_w, total_h, edge_pad):
    """Return (bx, by) top-left corner of the subtitle box."""
    if position == 'bottom':
        bx = (frame_w - total_w) // 2
        by = frame_h - total_h - edge_pad
    elif position == 'top':
        bx = (frame_w - total_w) // 2
        by = edge_pad
    elif position == 'bottom_left':
        bx, by = edge_pad, frame_h - total_h - edge_pad
    elif position == 'bottom_right':
        bx = frame_w - total_w - edge_pad
        by = frame_h - total_h - edge_pad
    elif position == 'top_left':
        bx, by = edge_pad, edge_pad
    elif position == 'top_right':
        bx = frame_w - total_w - edge_pad
        by = edge_pad
    elif position == 'middle':
        bx = (frame_w - total_w) // 2
        by = (frame_h - total_h) // 2
    else:
        bx = (frame_w - total_w) // 2
        by = frame_h - total_h - edge_pad
    return (max(0, min(bx, frame_w - total_w)),
            max(0, min(by, frame_h - total_h)))


def _draw_subtitle_box(draw, font, joined, tx, ty, bx, by, total_w, total_h,
                       font_color_hex, alpha_int, opacity, text_align, spacing=8):
    """Draw background box + shadow + main text. Shared by both render paths."""
    box_alpha = int(200 * opacity)
    # Background box with rounded corners
    draw.rounded_rectangle([bx, by, bx + total_w, by + total_h],
                            radius=10, fill=(0, 0, 0, box_alpha))
    # Subtle border
    draw.rounded_rectangle([bx, by, bx + total_w, by + total_h],
                            radius=10, outline=(255, 255, 255, 50), width=1)
    # Drop shadow (offset 2px)
    draw.multiline_text((tx + 2, ty + 2), joined, font=font,
                        fill=(0, 0, 0, int(160 * opacity)),
                        align=text_align, spacing=spacing)
    # Main text
    hc = font_color_hex.lstrip('#')
    r, g, b = tuple(int(hc[i:i+2], 16) for i in (0, 2, 4))
    draw.multiline_text((tx, ty), joined, font=font,
                        fill=(r, g, b, alpha_int),
                        align=text_align, spacing=spacing)


def _render_subtitle_rgba(text, config, frame_w, frame_h):
    """Render subtitle text to a BGRA numpy array — Netflix-style with background box."""
    import textwrap as _tw

    # Clean Whisper output (leading/trailing spaces, multiple spaces)
    text = ' '.join(text.split())
    if not text:
        return None

    is_arabic = _is_arabic_text(text)
    language  = config.get('language', 'en')
    if is_arabic or language == 'ar':
        text = _reshape_arabic(text)

    font_color = config.get('color', '#FFFF00')
    position   = config.get('position', 'bottom')
    opacity    = config.get('opacity', 1.0)
    alpha_int  = int(255 * opacity)
    text_align = "right" if is_arabic else "center"

    # Adaptive font size — scale by frame width (horizontal space available)
    base_size    = config.get('font_size', 38)
    scale_factor = max(0.5, min(frame_w / 1280.0, 1.8))
    font_size    = max(22, int(base_size * scale_factor))

    font    = _load_best_font(font_size, is_arabic)
    spacing = max(4, font_size // 6)   # proportional line spacing

    # Max 2 lines — standard subtitle convention
    max_chars = max(10, int(frame_w * 0.72 / (font_size * 0.52)))
    raw_lines = _tw.TextWrapper(width=max_chars).wrap(text) or [text]
    lines     = raw_lines[:2]   # hard cap at 2 lines
    joined    = "\n".join(lines)

    # Measure
    tmp  = Image.new('RGBA', (1, 1))
    d    = ImageDraw.Draw(tmp)
    bb   = d.multiline_textbbox((0, 0), joined, font=font,
                                align=text_align, spacing=spacing)
    text_w = bb[2] - bb[0]
    text_h = bb[3] - bb[1]

    box_pad  = 16
    edge_pad = max(40, int(frame_h * 0.08))  # higher bottom margin — avoids action box overlap
    total_w  = text_w + box_pad * 2
    total_h  = text_h + box_pad * 2

    bx, by = _calc_position(position, frame_w, frame_h, total_w, total_h, edge_pad)
    tx, ty = bx + box_pad, by + box_pad

    txt_layer = Image.new('RGBA', (frame_w, frame_h), (0, 0, 0, 0))
    draw      = ImageDraw.Draw(txt_layer)

    _draw_subtitle_box(draw, font, joined, tx, ty, bx, by, total_w, total_h,
                       font_color, alpha_int, opacity, text_align, spacing)

    rgba = np.array(txt_layer)
    return rgba[:, :, [2, 1, 0, 3]]   # RGBA → BGRA


def render_subtitle_on_frame(frame_bgr, text, config, time_pos=1.0):
    """Render subtitle onto a frame. Uses effect params when enabled, cached overlay otherwise."""
    if not text:
        return frame_bgr

    effect = config.get('effect', 'none')
    h, w = frame_bgr.shape[:2]

    if effect in ('none', ''):
        overlay = prerender_subtitle(text, config, w, h)
        return apply_subtitle_overlay(frame_bgr, overlay)

    # Effects path: reuse background-box style but apply effect transforms
    import textwrap as _tw
    text = ' '.join(text.split())
    processor  = _get_processor()
    h, w       = frame_bgr.shape[:2]
    is_arabic  = _is_arabic_text(text)
    language   = config.get('language', 'en')
    if is_arabic or language == 'ar':
        text = _reshape_arabic(text)

    font_color = config.get('color', '#FFFF00')
    position   = config.get('position', 'bottom')
    opacity    = config.get('opacity', 1.0)
    text_align = "right" if is_arabic else "center"

    effect_params = processor.apply_text_effects(text, time_pos, effect)
    eff_alpha  = effect_params.get('alpha', 1.0) * opacity
    alpha_int  = int(255 * eff_alpha)
    scale      = effect_params.get('scale', 1.0)

    base_size    = config.get('font_size', 38)
    scale_factor = max(0.5, min(w / 1280.0, 1.8))
    font_size    = max(22, int(base_size * scale_factor * scale))
    spacing      = max(4, font_size // 6)
    font         = _load_best_font(font_size, is_arabic)

    max_chars = max(10, int(w * 0.72 / (font_size * 0.52)))
    lines     = (_tw.TextWrapper(width=max_chars).wrap(text) or [text])[:2]
    joined    = "\n".join(lines)

    tmp = Image.new('RGBA', (1, 1))
    d   = ImageDraw.Draw(tmp)
    bb  = d.multiline_textbbox((0, 0), joined, font=font,
                               align=text_align, spacing=spacing)
    text_w = bb[2] - bb[0]
    text_h = bb[3] - bb[1]

    box_pad  = 16
    edge_pad = max(20, int(h * 0.04))
    total_w  = text_w + box_pad * 2
    total_h  = text_h + box_pad * 2

    bx, by = _calc_position(position, w, h, total_w, total_h, edge_pad)
    bx += effect_params.get('offset_x', 0)
    by += effect_params.get('offset_y', 0) + effect_params.get('wave_offset', 0)
    bx = max(0, min(bx, w - total_w))
    by = max(0, min(by, h - total_h))
    tx, ty = bx + box_pad, by + box_pad

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img   = Image.fromarray(frame_rgb).convert('RGBA')
    txt_layer = Image.new('RGBA', pil_img.size, (0, 0, 0, 0))
    draw      = ImageDraw.Draw(txt_layer)

    _draw_subtitle_box(draw, font, joined, tx, ty, bx, by, total_w, total_h,
                       font_color, alpha_int, eff_alpha, text_align, spacing)

    out = Image.alpha_composite(pil_img, txt_layer)
    return cv2.cvtColor(np.array(out), cv2.COLOR_RGBA2BGR)

