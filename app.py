import os
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import hashlib
import random
import requests
from dotenv import load_dotenv
from groq import Groq
from pinecone import Pinecone
import pandas as pd
import matplotlib.pyplot as plt
import io
import base64

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except Exception:
    PROPHET_AVAILABLE = False

# Charger les variables d'environnement
load_dotenv(dotenv_path='.env')

app = FastAPI(title="SMART-Energy Backend")

# Configuration des APIs
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
IMAGE_API_URL = os.getenv("MODEL_MODULE_IMAGE_API", "https://k2mar-mon-api-sd.hf.space/generate")
IMAGE_API_STEPS = int(os.getenv("IMAGE_API_STEPS", "20"))
GROQ_EMBEDDING_MODEL = os.getenv("GROQ_EMBEDDING_MODEL", "text-embedding-3")

# Initialiser les clients
groq_client = Groq(api_key=GROQ_API_KEY)

pinecone_index = None
PINECONE_INDEX_DIMENSION = None
if PINECONE_API_KEY and PINECONE_INDEX_NAME:
    try:
        pinecone_client = Pinecone(api_key=PINECONE_API_KEY)
        pinecone_index = pinecone_client.index(PINECONE_INDEX_NAME)
        # Récupérer la dimension du vecteur pour un fallback d'embeddings
        index_stats = pinecone_index.describe_index_stats()
        PINECONE_INDEX_DIMENSION = getattr(index_stats, 'dimension', None)
    except Exception as e:
        print(f"Erreur Pinecone init: {e}")

app.mount("/static", StaticFiles(directory="interface"), name="static")

class ChatRequest(BaseModel):
    message: str
    module: str = "smart_energy"


class ForecastRequest(BaseModel):
    historique: list[dict]
    horizon: int = 168


class AnomalyRequest(BaseModel):
    real_time_data: list[dict]

def generate_image(prompt: str):
    """
    Appelle l'API de génération d'image SMART-Vision via endpoint_module.txt.
    Retourne une URL data:image basée sur le PNG binaire reçu, ou un message d'erreur.
    """
    if not IMAGE_API_URL:
        return "Erreur: URL de l'API d'image non configurée."

    try:
        response = requests.post(
            IMAGE_API_URL,
            json={
                "prompt": prompt,
                "steps": IMAGE_API_STEPS
            },
            headers={"Content-Type": "application/json"},
            timeout=600
        )

        if response.status_code != 200:
            return f"Erreur API SMART-Vision: {response.status_code} {response.text[:200]}"

        if not response.content:
            return "Erreur API SMART-Vision: réponse vide."

        content_type = response.headers.get("Content-Type", "")
        if "image" not in content_type.lower():
            return f"Erreur API SMART-Vision: Content-Type inattendu: {content_type}"

        image_bytes = response.content
    except requests.exceptions.Timeout:
        return "Erreur: Timeout lors de la requête à l'API d'image (10 min)."
    except requests.exceptions.RequestException as e:
        return f"Erreur de connexion à l'API d'image: {str(e)}"
    except Exception as e:
        return f"Erreur interne génération image: {str(e)}"

    try:
        import base64
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        return f"data:image/png;base64,{image_base64}"
    except Exception as e:
        return f"Erreur conversion base64: {str(e)}"

def fallback_text_embedding(text: str, dimension: int = 384):
    text_bytes = text.encode('utf-8')
    seed = int(hashlib.sha256(text_bytes).hexdigest()[:16], 16)
    rng = random.Random(seed)
    vector = [rng.uniform(-1.0, 1.0) for _ in range(dimension)]
    norm = sum(x * x for x in vector) ** 0.5
    if norm > 0:
        vector = [x / norm for x in vector]
    return vector


def _plot_series_to_base64(history_df: pd.DataFrame, forecast_df: pd.DataFrame = None):
    plt.switch_backend('Agg')
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(history_df['ds'], history_df['y'], label='historique')
    if forecast_df is not None:
        ax.plot(forecast_df['ds'], forecast_df['yhat'], label='prediction')
    ax.set_xlabel('Date')
    ax.set_ylabel('Consommation (kWh)')
    ax.legend()
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return 'data:image/png;base64,' + base64.b64encode(buf.read()).decode('utf-8')


def get_embeddings(text: str):
    try:
        response = groq_client.embeddings.create(
            model=GROQ_EMBEDDING_MODEL,
            input=[text]
        )
        if hasattr(response, 'data') and response.data:
            return response.data[0].embedding
        if isinstance(response, dict) and "data" in response and response["data"]:
            return response["data"][0].get("embedding")
    except Exception as e:
        print(f"Erreur embeddings Groq: {e}")
        dimension = PINECONE_INDEX_DIMENSION or 384
        print("Utilisation du fallback d'embedding local pour Pinecone.")
        return fallback_text_embedding(text, dimension=dimension)
    return None


def search_pinecone(query: str, top_k: int = 4):
    if pinecone_index is None:
        return []

    embedding = get_embeddings(query)
    if embedding is None:
        return []

    try:
        results = pinecone_index.query(
            vector=embedding,
            top_k=top_k,
            include_metadata=True,
            include_values=False
        )
        matches = []
        if hasattr(results, 'matches'):
            matches = results.matches
        elif isinstance(results, dict) and "matches" in results:
            matches = results["matches"]

        documents = []
        for match in matches:
            metadata = getattr(match, 'metadata', None) or match.get('metadata', {})
            text = metadata.get('text') or metadata.get('content') or metadata.get('source_text') or ''
            source = (
                metadata.get('source')
                or metadata.get('filename')
                or metadata.get('title')
                or metadata.get('url')
                or metadata.get('doc_id')
                or metadata.get('id')
                or str(getattr(match, 'id', None) or match.get('id', 'unknown'))
            )
            documents.append({
                'text': text,
                'source': source,
                'metadata': metadata
            })
        return documents
    except Exception as e:
        print(f"Erreur Pinecone query: {e}")
        return []


def build_rag_prompt(user_message: str, documents: list[dict]):
    system_prompt = (
        "Tu es l'assistant SMART-Energy, expert en énergie, solaire et consommation. "
        "Tu dois répondre en utilisant uniquement les informations trouvées dans les documents fournis. "
        "Si l'information n'est pas dans les documents, réponds honnêtement que les données ne sont pas disponibles. "
        "À la fin de ta réponse, ajoute impérativement une section 'Sources' avec la liste des URLs exactes utilisées. "
        "N'écris pas de réponse sans sources si les documents en contiennent."
    )

    if documents:
        context = "\n\n".join(
            f"Source: {doc['source']}\nContenu: {doc['text']}" for doc in documents
        )
        system_prompt += "\n\nDocuments disponibles :\n" + context

    user_prompt = f"Utilisateur : {user_message}\n\nRéponse :"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]


def detect_intention(message: str) -> str:
    """Utilise Groq pour détecter si l'utilisateur demande une image/schéma ou du texte/RAG."""
    prompt = f"L'utilisateur a écrit : '{message}'. Veut-il générer explicitement une image, une photo ou un schéma de panneau solaire / installation CVC ? Réponds uniquement par 'IMAGE' ou 'TEXTE'."
    try:
        response = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
        )
        intention = response.choices[0].message.content.strip().upper()
        return "IMAGE" if "IMAGE" in intention else "TEXTE"
    except Exception:
        return "TEXTE"

@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("interface/code.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post('/api/v1/forecast')
async def forecast(request: ForecastRequest):
    try:
        hist = request.historique or []
        horizon = int(request.horizon or 168)
        if not hist:
            return JSONResponse({"error": "historique vide"}, status_code=400)

        df = pd.DataFrame(hist)
        # Normaliser noms
        if 'timestamp' in df.columns:
            df = df.rename(columns={'timestamp': 'ds'})
        if 'consommation_totale_kwh' in df.columns:
            df = df.rename(columns={'consommation_totale_kwh': 'y'})

        df['ds'] = pd.to_datetime(df['ds'])
        df = df.sort_values('ds')

        forecast_df = None
        if PROPHET_AVAILABLE:
            try:
                m = Prophet()
                m.fit(df[['ds', 'y']])
                future = m.make_future_dataframe(periods=horizon, freq='h')
                fc = m.predict(future)
                forecast_df = fc[['ds', 'yhat']].rename(columns={'yhat': 'yhat'})
                # keep only future horizon for predictions
                preds = forecast_df.tail(horizon)
                predictions = [{'ds': str(r['ds']), 'yhat': float(r['yhat'])} for _, r in preds.iterrows()]
            except Exception as e:
                PROPHET_ERROR = str(e)
                PROPHET_AVAILABLE_LOCAL = False
        if forecast_df is None:
            # fallback: use simple last value repeated or rolling mean
            last = float(df['y'].iloc[-1])
            idx = pd.date_range(start=df['ds'].iloc[-1] + pd.Timedelta(hours=1), periods=horizon, freq='h')
            predictions = [{'ds': str(d), 'yhat': last} for d in idx]
            forecast_df = pd.DataFrame({'ds': idx, 'yhat': [p['yhat'] for p in predictions]})

        # generate plot base64
        image_base64 = _plot_series_to_base64(df.rename(columns={'y': 'y'}), forecast_df.rename(columns={'yhat': 'yhat'}))

        # simple rag_summary placeholder
        rag_summary = "Prévision générée."

        return JSONResponse({
            'rag_summary': rag_summary,
            'predictions': predictions,
            'courbe_base64': image_base64
        })
    except Exception as e:
        return JSONResponse({'error': str(e)}, status_code=500)


@app.post('/api/v1/anomaly/{foyer_id}')
async def anomaly(foyer_id: str, request: AnomalyRequest):
    try:
        data = request.real_time_data or []
        if not data:
            return JSONResponse({"error": "real_time_data vide"}, status_code=400)

        df = pd.DataFrame(data)
        if 'timestamp' in df.columns:
            df = df.rename(columns={'timestamp': 'ds'})
        if 'consommation_totale_kwh' in df.columns:
            df = df.rename(columns={'consommation_totale_kwh': 'y'})
        df['ds'] = pd.to_datetime(df['ds'])
        df = df.sort_values('ds')

        # detect anomalies via z-score
        mean = df['y'].mean()
        std = df['y'].std(ddof=0) if df['y'].std(ddof=0) > 0 else 1.0
        df['z'] = (df['y'] - mean) / std
        anomalies = []
        for _, row in df.iterrows():
            if abs(row['z']) > 2.5:
                anomalies.append({'ds': str(row['ds']), 'y': float(row['y']), 'z': float(row['z'])})

        rag_summary = 'Anomalies détectées' if anomalies else 'Aucune anomalie détectée'

        return JSONResponse({
            'rag_summary': rag_summary,
            'data': {
                'anomalies': anomalies,
                'count': len(anomalies)
            }
        })
    except Exception as e:
        return JSONResponse({'error': str(e)}, status_code=500)

@app.post("/api/chat")
async def chat(request: ChatRequest):
    try:
        user_message = request.message
        module = request.module.lower()

        if module == "smart_vision":
            image_url = generate_image(user_message)
            if image_url and image_url.startswith("data:image"):
                return JSONResponse({
                    "type": "image",
                    "content": "Voici le schéma/image demandé :",
                    "image_url": image_url
                })
            error_msg = image_url if image_url else "Erreur inconnue lors de la génération d'image."
            return JSONResponse({
                "type": "text",
                "content": f"Je suis désolé, je n'ai pas pu générer l'image SMART-Vision. {error_msg}"
            })

        # 1. Détection d'intention (Image vs Texte)
        intention = detect_intention(user_message)
        
        if intention == "IMAGE":
            image_url = generate_image(user_message)
            if image_url and image_url.startswith("data:image"):
                return JSONResponse({
                    "type": "image",
                    "content": "Voici le schéma/image demandé :",
                    "image_url": image_url
                })
            else:
                error_msg = image_url if image_url else "Erreur inconnue lors de la génération d'image."
                return JSONResponse({
                    "type": "text",
                    "content": f"Je suis désolé, je n'ai pas pu générer l'image due à une erreur de l'API d'image. {error_msg}"
                })
        else:
            # 2B. Module 1: Génération de Texte (RAG Groq + Pinecone)
            documents = search_pinecone(user_message)
            try:
                if documents:
                    messages = build_rag_prompt(user_message, documents)
                else:
                    messages = [
                        {"role": "system", "content": "Tu es l'assistant SMART-Energy, expert en énergie, solaire et consommation. "
                            "Tu dois répondre en utilisant uniquement les informations dont tu disposes et, si possible, fournir une section 'Sources' avec les liens exacts. "
                            "Si tu ne trouves pas l'information dans les documents, dis que l'information n'est pas disponible."},
                        {"role": "user", "content": user_message}
                    ]

                response = groq_client.chat.completions.create(
                    messages=messages,
                    model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
                )
                bot_reply = response.choices[0].message.content
                result = {
                    "type": "text",
                    "content": bot_reply
                }
                if documents:
                    result["sources"] = [doc["source"] for doc in documents if doc.get("source")]
                return JSONResponse(result)
            except Exception as e:
                return JSONResponse({
                    "type": "text",
                    "content": f"Erreur lors de la communication avec Groq : {str(e)}"
                })
    except Exception as e:
        return JSONResponse({
            "type": "text",
            "content": f"Erreur serveur interne : {str(e)}"
        })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
