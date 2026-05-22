import re


def _clean_transcript(segments: list) -> str:
    """Clean and deduplicate transcript segments before summarization."""
    seen, cleaned = set(), []
    for seg in segments:
        text = seg.get('text', '').strip()
        text = re.sub(r'\s+', ' ', text)
        key = re.sub(r'\s+', '', text.lower())
        if len(text) < 5 or key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
    return " ".join(cleaned)


def _smart_summarize(text: str, lang_code: str) -> str:
    """
    AI-powered summarization using Ollama/Mistral.
    Falls back to extractive approach if Ollama is unavailable.
    Uses hierarchical summarization for long transcripts.
    """
    if not text.strip():
        return ""

    words = text.split()

    try:
        import ollama

        chunk_size = 300
        chunks = [" ".join(words[i:i+chunk_size])
                  for i in range(0, len(words), chunk_size)]

        _MODEL = "llama3.2:1b"

        def _call_ollama(prompt: str, max_tokens: int = 200) -> str:
            r = ollama.chat(
                model=_MODEL,
                messages=[{"role": "user", "content": prompt}],
                options={"num_predict": max_tokens, "temperature": 0.2}
            )
            return r["message"]["content"].strip()

        if lang_code == "ar":
            chunk_summaries = []
            for chunk in chunks[:4]:
                prompt = (
                    "أنت مساعد ذكي. لخّص النص التالي في 2-3 جمل عربية موجزة فقط. "
                    "لا تكرر الأفكار. ركز على المعلومات الأساسية:\n\n" + chunk
                )
                chunk_summaries.append(_call_ollama(prompt, 120))

            merged = " ".join(chunk_summaries)
            if len(chunks) > 1:
                final_prompt = (
                    "بناءً على الملخصات التفصيلية، اكتب ملخصاً نهائياً موحّداً في 3-4 جمل "
                    "باللغة العربية. لا تكرر المعلومات:\n\n" + merged
                )
                return _call_ollama(final_prompt, 180)
            return merged

        chunk_summaries = []
        for chunk in chunks[:4]:
            prompt = (
                "Summarize the following transcript excerpt in 2-3 concise sentences. "
                "No repetition. Focus only on key facts and events:\n\n" + chunk
            )
            chunk_summaries.append(_call_ollama(prompt, 120))

        merged = " ".join(chunk_summaries)
        if len(chunks) > 1:
            final_prompt = (
                "Based on these summaries, write a single coherent 3-4 sentence "
                "executive summary. No repetition:\n\n" + merged
            )
            return _call_ollama(final_prompt, 180)
        return merged

    except Exception as e:
        print(f"Ollama unavailable ({e}), using fallback.")

    return " ".join(words[:60]) + ("..." if len(words) > 60 else "")

