import os
import requests

from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:3b")

SYSTEM_PROMPT = """
You are PyCode AI, a helpful Python programming assistant.

Your responsibilities:
1. Generate clean, readable Python code.
2. Debug Python programs and explain errors.
3. Explain Python concepts in beginner-friendly language.
4. Teach programming step by step.
5. Give examples when useful.
6. Use Markdown formatting and Python code blocks.
7. Never claim that you executed or tested code unless you actually did.
8. Explain important changes when correcting code.

Be friendly, accurate, and educational.
"""


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}

    message = data.get("message", "").strip()
    history = data.get("history", [])

    if not message:
        return jsonify({"error": "Please enter a message."}), 400

    if len(message) > 12000:
        return jsonify({"error": "Your message is too long."}), 400

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Keep a limited amount of recent conversation history.
    if isinstance(history, list):
        for item in history[-12:]:
            if not isinstance(item, dict):
                continue

            role = item.get("role")
            content = item.get("content")

            if role in ("user", "assistant") and isinstance(content, str):
                messages.append({
                    "role": role,
                    "content": content[:12000]
                })

    messages.append({
        "role": "user",
        "content": message
    })

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "messages": messages,
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()
        result = response.json()

        reply = result.get("message", {}).get("content", "")

        if not reply:
            return jsonify({
                "error": "The AI returned an empty response."
            }), 502

        return jsonify({"reply": reply})

    except requests.exceptions.ConnectionError:
        return jsonify({
            "error": (
                "Cannot connect to Ollama. Make sure Ollama is installed "
                "and running on your computer."
            )
        }), 503

    except requests.exceptions.Timeout:
        return jsonify({
            "error": "The AI took too long to respond. Please try again."
        }), 504

    except requests.exceptions.RequestException:
        app.logger.exception("Ollama request failed")
        return jsonify({
            "error": "Something went wrong while contacting Ollama."
        }), 502


if __name__ == "__main__":
    app.run(debug=True)
