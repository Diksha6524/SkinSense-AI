import os
import streamlit as st
from google import genai
from dotenv import load_dotenv

# Load environment variables (local .env)
load_dotenv()

# Models tried in order. If one fails, the next is used.
MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-3-flash-preview",
]

FALLBACK_TIPS = {
    "default": """**About this Condition**
This is a common skin concern that can be managed with a consistent routine.

**Recommended Skin Care**
- Cleanse your face twice a day with a gentle cleanser
- Moisturise daily and use SPF 30+ sunscreen
- Drink enough water and sleep 7-8 hours

**Things to Avoid**
- Harsh scrubs, hot water and touching your face often

**When to Visit a Dermatologist**
If it persists, spreads or gets worse, consult a dermatologist.""",

    "redness": """**About this Condition**
Redness usually means the skin is irritated or sensitive.

**Recommended Skin Care**
- Fragrance-free gentle cleanser
- Soothing moisturiser (aloe, centella, ceramides)
- SPF 30+ every day

**Ingredients to Look For**
Niacinamide, centella asiatica, ceramides, aloe vera

**Things to Avoid**
Hot water, alcohol-based products, strong acids and scrubs

**When to Visit a Dermatologist**
If redness lasts more than 2 weeks or comes with pain or swelling.""",

    "wrinkles": """**About this Condition**
Wrinkles are fine lines that form as skin loses elasticity, mostly due to age and sun.

**Recommended Skin Care**
- SPF 30+ every single day
- Moisturise with hyaluronic acid or ceramides
- Retinol at night (start slowly, 2 times a week)

**Ingredients to Look For**
Retinol, peptides, vitamin C, hyaluronic acid

**Things to Avoid**
Smoking, too much sun, harsh scrubbing

**When to Visit a Dermatologist**
For professional treatments or if you want a personalised plan.""",
}


def _get_api_key():
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return None


def _fallback(condition):
    key = str(condition).lower().strip().replace(" ", "_")
    tips = FALLBACK_TIPS.get(key, FALLBACK_TIPS["default"])
    return tips + "\n\n*(Personalised tips are temporarily unavailable, showing general advice.)*"


def get_recommendation(condition):
    prompt = f"""
You are an expert dermatologist.

The AI model predicted this skin condition:

{condition}

Explain it in simple language.

Return your response using these headings:

About this Condition

Possible Causes

Recommended Skin Care

Ingredients to Look For

Things to Avoid

When to Visit a Dermatologist

Keep the explanation beginner-friendly.
Do not mention AI.
"""

    api_key = _get_api_key()
    if not api_key:
        st.caption("Debug: API key NOT found (check Streamlit Secrets name: GEMINI_API_KEY)")
        return _fallback(condition)

    st.caption(f"Debug: key found, ends with ...{api_key[-4:]}")

    try:
        client = genai.Client(api_key=api_key)
    except Exception as e:
        st.caption(f"Debug: client error - {type(e).__name__}: {str(e)[:200]}")
        return _fallback(condition)

    for model_name in MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            if response.text:
                return response.text
        except Exception as e:
            st.caption(f"Debug {model_name}: {type(e).__name__} - {str(e)[:250]}")
            continue

    return _fallback(condition)