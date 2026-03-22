from flask import Flask, Response, jsonify
from services.predictor import generate_frames, get_latest_data


from flask import Flask, render_template, request, jsonify, send_file
import os
from services.groq_whisper import transcribe_audio
from services.groq_translate import translate_to_sign_words
app = Flask(__name__)

from flask import render_template, request

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_text')
def get_text():
    return jsonify(get_latest_data())


@app.route('/speech_to_sign')
def speech_page():
    return render_template('speech.html')

@app.route('/process_speech', methods=['POST'])
def process_speech():
    if 'audio' not in request.files:
        return jsonify({"text": "", "words": []})

    audio = request.files['audio']

    try:
        text = transcribe_audio(audio)
        print("TEXT:", text)   # 🔥 DEBUG

        words = translate_to_sign_words(text)
        print("WORDS:", words) # 🔥 DEBUG

        return jsonify({
            "text": text,
            "words": words
        })

    except Exception as e:
        print("ERROR:", e)
        return jsonify({
            "text": "",
            "words": []
        })







@app.route('/get_sign/<word>')
def get_sign(word):
    folder = os.path.join("dataset_clean", word)

    if not os.path.exists(folder):
        return "Not found", 404

    files = sorted([
        f for f in os.listdir(folder)
        if f.endswith(('.jpg','.png','.jpeg'))
    ])

    if not files:
        return "No images", 404

    return send_file(os.path.join(folder, files[0]))



if __name__ == '__main__':
    app.run(debug=True)