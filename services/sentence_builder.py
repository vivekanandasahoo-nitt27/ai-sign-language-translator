import time
from services.groq_nlp import process_sentence

class SentenceBuilder:
    def __init__(self):
        self.words = []
        self.last_word = ""
        self.no_detection_counter = 0
        self.start_time = time.time()

    def update(self, word, confidence):
        trigger = False

        if word == "discuss_throw" or confidence < 0.5:
            self.no_detection_counter += 1
        else:
            self.no_detection_counter = 0

        if word != self.last_word and word not in ["", "discuss_throw"]:
            self.words.append(word)
            self.last_word = word

        if self.no_detection_counter > 15:
            trigger = True

        if time.time() - self.start_time > 10:
            trigger = True

        if trigger and len(self.words) > 0:
            raw = " ".join(self.words)
            final = process_sentence(raw)
           

            self.words = []
            self.last_word = ""
            self.no_detection_counter = 0
            self.start_time = time.time()

            return final

        return ""
