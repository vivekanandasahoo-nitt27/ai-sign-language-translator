import sounddevice as sd
import scipy.io.wavfile as wav
from groq import Groq
import os

# CONFIG
DURATION = 4  # seconds
SAMPLE_RATE = 16000
FILENAME = "mic_test.wav"

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def record_audio():
    print("🎤 Speak now...")
    audio = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()
    wav.write(FILENAME, SAMPLE_RATE, audio)
    print("✅ Recording saved")

def transcribe():
    with open(FILENAME, "rb") as f:
        response = client.audio.transcriptions.create(
            file=f,
            model="whisper-large-v3"
        )

    print("\n🧠 TRANSCRIPTION:")
    print(response.text)

if __name__ == "__main__":
    record_audio()
    transcribe()