import json
import queue
import requests
import sounddevice as sd
from vosk import Model, KaldiRecognizer

import pyttsx3

from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QTextEdit, QLineEdit, QPushButton, QLabel
)

LMSTUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"
MODEL_PATH = "model"  # sua pasta do vosk


def speak_pt(text: str):
    engine = pyttsx3.init()
    engine.setProperty("rate", 175)
    engine.say(text)
    engine.runAndWait()


def ask_local_llm(user_text: str, history: list[dict]) -> str:
    payload = {
        "model": "qwen/qwen3-4b-2507",
        "messages": [
            {"role": "system", "content": "Você é uma IA amigável e conversa em PT-BR. Responda de forma clara e curta."},
            *history[-12:],
            {"role": "user", "content": user_text},
        ],
        "temperature": 0.7,
    }

    r = requests.post(LMSTUDIO_URL, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"]


class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Projeto IA (Offline)")
        self.resize(520, 720)

        self.chat = QTextEdit()
        self.chat.setReadOnly(True)

        self.status = QLabel("Pronto.")
        self.input = QLineEdit()
        self.input.setPlaceholderText("Digite aqui…")

        self.btn_send = QPushButton("Enviar")
        self.btn_voice = QPushButton("🎙️ Falar")
        self.btn_speak = QPushButton("🔊 Falar resposta")

        row = QHBoxLayout()
        row.addWidget(self.input)
        row.addWidget(self.btn_send)

        row2 = QHBoxLayout()
        row2.addWidget(self.btn_voice)
        row2.addWidget(self.btn_speak)

        layout = QVBoxLayout()
        layout.addWidget(self.chat)
        layout.addLayout(row)
        layout.addLayout(row2)
        layout.addWidget(self.status)
        self.setLayout(layout)

        self.history = []
        self.last_answer = ""

        # Vosk
        self.model = Model(MODEL_PATH)
        self.rec = KaldiRecognizer(self.model, 16000)
        self.audio_q = queue.Queue()

        self.btn_send.clicked.connect(self.on_send)
        self.btn_voice.clicked.connect(self.on_voice_once)
        self.btn_speak.clicked.connect(self.on_speak)

    def log(self, who, text):
        self.chat.append(f"<b>{who}:</b> {text}")

    def on_send(self):
        text = self.input.text().strip()
        if not text:
            return
        self.input.clear()
        self.log("Você", text)

        self.status.setText("Pensando…")
        QApplication.processEvents()

        ans = ask_local_llm(text, self.history)
        self.last_answer = ans
        self.history.append({"role": "user", "content": text})
        self.history.append({"role": "assistant", "content": ans})

        self.log("IA", ans)
        self.status.setText("Pronto.")

    def on_voice_once(self):
        self.status.setText("Ouvindo… fale uma frase e pare.")
        QApplication.processEvents()

        self.rec.Reset()

        def callback(indata, frames, time, status):
            self.audio_q.put(bytes(indata))

        with sd.RawInputStream(
            samplerate=16000,
            blocksize=8000,
            dtype="int16",
            channels=1,
            callback=callback
        ):
            text_final = ""
            silent_hits = 0

            while True:
                data = self.audio_q.get()
                if self.rec.AcceptWaveform(data):
                    result = json.loads(self.rec.Result())
                    chunk = result.get("text", "").strip()
                    if chunk:
                        text_final = (text_final + " " + chunk).strip()
                        silent_hits = 0
                    else:
                        silent_hits += 1

                if silent_hits >= 2 and text_final:
                    break

        user_text = text_final.strip()
        if not user_text:
            self.status.setText("Não entendi. Tente de novo.")
            return

        self.log("Você (voz)", user_text)

        self.status.setText("Respondendo…")
        QApplication.processEvents()

        ans = ask_local_llm(user_text, self.history)
        self.last_answer = ans
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": ans})

        self.log("IA", ans)
        self.status.setText("Pronto.")

    def on_speak(self):
        if self.last_answer:
            self.status.setText("Falando…")
            QApplication.processEvents()
            speak_pt(self.last_answer)
            self.status.setText("Pronto.")


if __name__ == "__main__":
    app = QApplication([])
    w = App()
    w.show()
    app.exec()
