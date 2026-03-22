# services/groq_sign_mapper.py

import os
import json
import ast
from groq import Groq

# ================= INIT =================
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ================= LOAD LABELS =================
with open("labels.json") as f:
    label_map = json.load(f)

VALID_WORDS = list(label_map.keys())

# ================= MAIN FUNCTION =================
def map_speech_to_sign_words(text):
    """
    Convert normal sentence → valid sign words from dataset
    """

    try:
        prompt = f"""
You are an AI that converts spoken English into sign language words.

STRICT RULES:
1. ONLY use words from this list:
{VALID_WORDS}

2. Remove unnecessary words (like: is, am, the, a, etc.)

3. If a word is NOT in the list:
   → replace it with the closest meaning from the list

4. Keep output short (max 5-6 words)

5. Output ONLY a Python list (no explanation)

Example:
Input: "I am very happy today"
Output: ["happy", "today"]

Now process:
{text}
"""

        response = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.1-8b-instant"
        )

        output = response.choices[0].message.content.strip()

        # Convert safely to Python list
        words = ast.literal_eval(output)

        # Extra safety filter
        words = [w for w in words if w in VALID_WORDS]

        return words

    except Exception as e:
        print("❌ Groq Sign Mapping Error:", e)
        return []