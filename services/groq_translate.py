import json
from groq import Groq
import os
import re

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

with open("labels.json") as f:
    label_map = json.load(f)

VALID_WORDS = list(label_map.keys())

def translate_to_sign_words(text):
    try:
        prompt = f"""
Convert this sentence into sign language words.

ONLY use words from this list:
{VALID_WORDS}

Rules:
- remove extra words
- replace unknown words with closest meaning
- output ONLY words separated by commas

Example:
Input: "Good morning"
Output: good, morning

Sentence:
{text}
"""

        response = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.1-8b-instant"
        )

        output = response.choices[0].message.content.strip().lower()

        print("RAW OUTPUT:", output)  # 🔥 debug

        # ✅ Extract words using regex
        words = re.findall(r"[a-z_]+", output)

        # ✅ filter valid words
        words = [w for w in words if w in VALID_WORDS]

        return words[:6]

    except Exception as e:
        print("Error:", e)
        return []