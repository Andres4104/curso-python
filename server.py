# server.py
"""Servidor Flask para la API de detección de emociones."""
from typing import Any, Dict
from flask import Flask, jsonify, request, render_template_string

from emotion_detector import emotion_predictor  # package import

APP = Flask(__name__)


INDEX_HTML = """
<!doctype html>
<title>Emotion Detector</title>
<h2>Emotion Detector - prueba rápida</h2>
<form method="post" action="/predict" enctype="application/json">
  <label for="text">Texto:</label><br>
  <textarea id="text" name="text" rows="4" cols="50">I am happy</textarea><br>
  <button type="submit">Enviar</button>
</form>
<p>Usar POST /predict con JSON: {"text": "tu texto"} para API.</p>
"""


@APP.route("/", methods=("GET",))
def index() -> str:
    """Página index con formulario simple."""
    return render_template_string(INDEX_HTML)


@APP.route("/predict", methods=("POST",))
def predict() -> Any:
    """Endpoint que devuelve JSON con emociones o error 400 para texto vacío."""
    # Aceptamos JSON o form data; priorizamos JSON
    data: Dict[str, Any] = {}
    if request.is_json:
        data = request.get_json(silent=True) or {}
    else:
        # Si proviene del formulario simple, usar form.get
        text_val = request.form.get("text")
        if text_val is not None:
            data = {"text": text_val}

    text = data.get("text") if isinstance(data, dict) else None
    if not text or not str(text).strip():
        return jsonify({"error": "El campo 'text' no puede estar vacío."}), 400

    try:
        result = emotion_predictor(str(text))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        # Error interno al llamar a Watson o al procesar
        return jsonify({"error": f"Error interno: {exc}"}), 500

    return jsonify(result), 200


def main() -> None:
    """Función de entrada para ejecutar el servidor localmente."""
    APP.run(host="0.0.0.0", port=5000, debug=False)


if __name__ == "__main__":
    main()
