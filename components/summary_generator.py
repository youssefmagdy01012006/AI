from components.transcript_utils import _clean_transcript, _smart_summarize


def generate_summary(
    segments_list: list,
    action_events: list,
    duration_sec: float,
    scene_desc: str = "",
    lang_code: str = "en",
) -> str:
    """Concise key-points summary. Language matches audio (en/ar)."""
    import re

    is_ar = lang_code == "ar"
    mins = int(duration_sec // 60)
    secs = int(duration_sec % 60)

    person_actions: dict = {}
    action_counts: dict = {}

    ACTION_KEYWORDS = [
        "Walking by tensorflow",
        "Running",
        "Sitting",
        "Standing",
        "Jumping",
        "Waving",
        "Pointing",
        "Bending",
        "Raising",
    ]

    for event in action_events:
        m = re.search(r'Person (\d+): (.+)', event)
        if m:
            pid, raw_act = m.group(1), m.group(2)
            person_actions.setdefault(pid, set())
            for kw in ACTION_KEYWORDS:
                if kw in raw_act:
                    person_actions[pid].add(kw)
                    action_counts[kw] = action_counts.get(kw, 0) + 1

    unique_ids = sorted(int(p) for p in person_actions.keys())
    real_people = 0
    if unique_ids:
        real_people = 1
        for i in range(1, len(unique_ids)):
            if unique_ids[i] - unique_ids[i - 1] > 20:
                real_people += 1

    primary = ""
    for act, _ in sorted(action_counts.items(), key=lambda x: -x[1]):
        if act.lower() != "standing":
            primary = act.lower()
            break

    MIN_COUNT = 20
    filtered = {
        a: c
        for a, c in action_counts.items()
        if c >= MIN_COUNT and a.lower() != "standing"
    }

    full_text = " ".join(
        s["text"].strip() for s in segments_list if s.get("text", "").strip()
    )

    has_people = real_people > 0 and bool(filtered)
    has_speech = bool(full_text.strip())

    lines = []

    if is_ar:
        ACTION_AR = {
            "walking by tensorflow": "المشي",
            "running": "الجرى",
            "sitting": "الجلوس",
            "jumping": "القفز",
            "waving": "التلويح",
            "pointing": "الإشارة",
            "bending": "الانحناء",
            "raising": "رفع اليد",
        }
        lines.append(f"⏱️ المدة: {mins}:{secs:02d}")
        lines.append("")

        if has_people:
            people_ar = "شخص واحد" if real_people == 1 else f"{real_people} أشخاص"
            primary_ar = ACTION_AR.get(primary, primary)
            lines.append(
                f"👅 الأشخاص: {people_ar} | النشاط الرئيسي: {primary_ar}"
            )
            top_actions = sorted(filtered.items(), key=lambda x: -x[1])[:4]
            acts_str = " | ".join(ACTION_AR.get(a.lower(), a) for a, _ in top_actions)
            lines.append(f"🎳 الحركات: {acts_str}")
            lines.append("")

        if has_speech:
            clean_text = _clean_transcript(segments_list)
            summary_text = _smart_summarize(clean_text, "ar")
            lines.append("🌟 ملخص الكلام:")
            lines.append(summary_text)
        else:
            lines.append("🌟 لم يتم اكتشاف كلام.")

    else:
        lines.append(f"⏱️ Duration: {mins}:{secs:02d}")
        lines.append("")

        if has_people:
            people_str = "1 person" if real_people == 1 else f"{real_people} people"
            lines.append(f"👥 People: {people_str} | Main activity: {primary}")
            top_actions = sorted(filtered.items(), key=lambda x: -x[1])[:4]
            acts_str = " | ".join(a for a, _ in top_actions)
            lines.append(f"🎳 Actions: {acts_str}")
            lines.append("")

        if has_speech:
            clean_text = _clean_transcript(segments_list)
            summary_text = _smart_summarize(clean_text, "en")
            lines.append("🌟 Speech Summary:")
            lines.append(summary_text)
        else:
            lines.append("🌟 No speech detected.")

    return "\n".join(lines)

