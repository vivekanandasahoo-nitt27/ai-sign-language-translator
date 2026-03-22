from groq import Groq
import os

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def transcribe_audio(audio_file):
    try:
        # ✅ convert to bytes
        audio_bytes = audio_file.read()

        response = client.audio.transcriptions.create(
            file=("audio.wav", audio_bytes),   # ✅ correct format
            model="whisper-large-v3"
        )

        return response.text

    except Exception as e:
        print("Whisper Error:", e)
        return ""