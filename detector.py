"""Módulo principal para detección de emociones.

Provee `emotion_predictor(text: str) -> dict` que devuelve:
{
  "text": "<texto original>",
  "emotions": {"joy": 0.5, "sadness": 0.1, ...},
  "dominant_emotion": "joy"
}
"""
from typing import Dict, Tuple
import os

try:
    # Intentamos importar el cliente oficial de IBM (si está instalado/configurado)
    from ibm_watson import NaturalLanguageUnderstandingV1  # type: ignore
    from ibm_watson.natural_language_understanding_v1 import (  # type: ignore
        Features,
        EmotionOptions,
    )
    from ibm_cloud_sdk_core.authenticators import IAMAuthenticator  # type: ignore
    _HAS_IBMWATSON = True
except Exception:
    _HAS_IBMWATSON = False


def _call_watson_emotion(text: str) -> Dict[str, float]:
    """Llama a la API de Watson NLU para obtener emociones.

    Lanza RuntimeError si hay problema de configuración o si la librería no está disponible.
    """
    if not _HAS_IBMWATSON:
        raise RuntimeError(
            "ibm-watson library no disponible. Instala `pip install ibm-watson` "
            "o ejecuta en modo mock para pruebas."
        )
    api_key = os.environ.get("IBMWATSON_APIKEY")
    url = os.environ.get("IBMWATSON_URL")
    if not api_key or not url:
        raise RuntimeError("Variables de entorno IBMWATSON_APIKEY / IBMWATSON_URL no configuradas.")
    authenticator = IAMAuthenticator(api_key)
    nlu = NaturalLanguageUnderstandingV1(version="2021-08-01", authenticator=authenticator)
    nlu.set_service_url(url)
    response = nlu.analyze(text=text, features=Features(emotion=EmotionOptions())).get_result()
    # Estructura del resultado depende de la versión; convertimos a dict simple
    emotions = {}
    try:
        # respuesta típica: response["emotion"]["document"]["emotion"]
        doc_emotion = response.get("emotion", {}).get("document", {}).get("emotion", {})
        emotions = {k: float(v) for k, v in doc_emotion.items()}
    except Exception as exc:
        raise RuntimeError(f"Respuesta inesperada de Watson: {exc}") from exc
    return emotions


def _dominant_from_emotions(emotions: Dict[str, float]) -> Tuple[str, float]:
    """Devuelve el par (emo, score) con mayor valor."""
    if not emotions:
        return ("neutral", 0.0)
    dominant = max(emotions.items(), key=lambda kv: kv[1])
    return dominant


def emotion_predictor(text: str) -> Dict:
    """Función pública que devuelve el formato requerido.

    - Si `text` es vacío o solo espacios, lanza ValueError.
    - Si la librería IBM está disponible y configurada, la usa.
    - Si no, devuelve valores "simulados" (útil para pruebas locales).
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("El texto de entrada está vacío.")

    # Intento llamar a Watson si está disponible y configurado.
    try:
        emotions = _call_watson_emotion(text)
    except Exception:
        # Fallback/Mock: construimos una evaluación sencilla basada en palabras clave.
        low = 0.05
        emotions = {
            "joy": low,
            "sadness": low,
            "anger": low,
            "fear": low,
            "disgust": low,
            "neutral": low,
        }
        txt_lower = text.lower()
        if any(word in txt_lower for word in ("happy", "joy", "great", "love", "fantastic")):
            emotions["joy"] = 0.8
            emotions["neutral"] = 0.1
        elif any(word in txt_lower for word in ("sad", "unhappy", "depressed", "triste")):
            emotions["sadness"] = 0.85
            emotions["neutral"] = 0.05
        elif any(word in txt_lower for word in ("angry", "furious", "hate")):
            emotions["anger"] = 0.9
        else:
            emotions["neutral"] = 0.6

    dominant_emotion, _ = _dominant_from_emotions(emotions)

    result = {
        "text": text,
        "emotions": emotions,
        "dominant_emotion": dominant_emotion,
    }
    return result
