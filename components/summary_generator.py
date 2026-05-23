# -*- coding: utf-8 -*-
"""
summary_generator.py
────────────────────
Builds the final human-readable summary panel shown in the UI.
"""
from typing import List, Dict, Any
from components.transcript_utils import _clean_transcript, _smart_summarize


def _fmt_duration(sec: float) -> str:
    """Format seconds as m:ss or h:mm:ss."""
    sec = int(max(0, sec))
    h, rem = divmod(sec, 3600)
    m, s   = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def generate_summary(
    segments_list: List[Dict[str, Any]],
    action_events: List[str],
    duration_sec: float,
    scene_desc: str = "",
    lang_code: str = "en",
) -> str:
    """
    Generate a structured, language-matched video summary.

    Sections (both languages):
      • Video metadata  (duration + word count)
      • Speech summary  (AI-generated or extractive fallback)
      • Detected activities (deduplicated, max 10)
    """
    # 1. Process Text and Metadata Safely
    full_text = " ".join(
        str(s.get("text", "")).strip() 
        for s in segments_list 
        if s and isinstance(s, dict) and s.get("text")
    )
    
    has_speech = bool(full_text.strip())
    word_count = len(full_text.split()) if has_speech else 0
    dur_str    = _fmt_duration(duration_sec) if duration_sec > 0 else "—"

    # 2. Deduplicate action events while preserving order safely
    seen_acts, unique_actions = set(), []
    for evt in action_events:
        if not evt or not isinstance(evt, str):
            continue
        cleaned_evt = evt.strip()
        key = cleaned_evt.lower()
        if key and key not in seen_acts:
            seen_acts.add(key)
            unique_actions.append(cleaned_evt)

    # 3. Dynamic Localized UI Strings (Removes duplication)
    is_ar = lang_code == "ar"
    i18n = {
        "meta": f"📹 مدة الفيديو: {dur_str}   |   الكلمات المكتشفة: {word_count:,}" if is_ar else f"📹 Duration: {dur_str}   |   Words detected: {word_count:,}",
        "title": "🌟 ملخص المحتوى:" if is_ar else "🌟 Speech Summary:",
        "fail": "تعذّر توليد الملخص." if is_ar else "Summary could not be generated.",
        "none": "🌟 لم يُكتشف كلام في هذا الفيديو." if is_ar else "🌟 No speech detected in this video.",
        "acts": "🎯 الأنشطة المرصودة:" if is_ar else "🎯 Detected Activities:"
    }

    lines = [i18n["meta"], ""]

    # 4. Generate Speech Summary Section
    if has_speech:
        clean_text = _clean_transcript(segments_list)
        summary_text = _smart_summarize(clean_text, lang_code)
        lines.append(i18n["title"])
        lines.append(summary_text if summary_text else i18n["fail"])
    else:
        lines.append(i18n["none"])

    # 5. Append Activities Section
    if unique_actions:
        lines.extend(["", i18n["acts"]])
        lines.extend(f"  • {evt}" for evt in unique_actions[:10])

    return "\n".join(lines)