import os
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def process_sentence(text):
    try:
        prompt = f"""
        Convert these sign words into a proper English sentence:
        Words: {text}
        please do not reframe the sentence much generate a simple sentence and try to keep gender neutral sentence
        Fix grammar and return only sentence.
        """

        response = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.1-8b-instant"
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        print("Groq Error:", e)
        return text
