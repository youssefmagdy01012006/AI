import os
from google import genai
from google.genai import types

def _smart_summarize(clean_text: str, lang_code: str = "en") -> str:
    """
    Sends cleaned transcript text to Gemini for professional summarization.
    """
    if not clean_text.strip():
        return ""

    try:
        # The client automatically reads GEMINI_API_KEY from environment variables
        client = genai.Client()
        
        # Crafting specific instructions based on targeted language
        if lang_code == "ar":
            prompt = f"قم بتلخيص النص التالي المستخرج من مقطع فيديو بشكل احترافي ومختصر على شكل نقاط رئيسية:\n\n{clean_text}"
        else:
            prompt = f"Summarize the following video transcript into clear, professional bullet points:\n\n{clean_text}"

        response = client.models.generate_content(
            model='gemini-2.5-flash', # Fast, highly accurate, and budget-friendly default
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3, # Keeps it highly factual and grounded to your text
            )
        )
        
        return response.text.strip() if response.text else ""
        
    except Exception as e:
        print(f"Error calling Gemini API: {e}")
        return ""