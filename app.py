import os
import io
import json
import base64
from pathlib import Path

import numpy as np
import requests
import mysql.connector
from mysql.connector import Error as MySQLError
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image
import fitz
from sentence_transformers import SentenceTransformer

app = Flask(__name__, static_folder="static")
CORS(app)

# =============================================================================
# Configuration
# =============================================================================

# ── Groq ──────────────────────────────────────────────────────────────────────
GROQ_API_KEY  = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
CHAT_MODEL    = os.getenv("CHAT_MODEL", "llama-3.3-70b-versatile")

if not GROQ_API_KEY:
    raise RuntimeError("❌  Variable d'environnement GROQ_API_KEY manquante !")

# ── YOLO ──────────────────────────────────────────────────────────────────────
YOLO_MODEL_PATH      = Path(os.getenv("YOLO_MODEL_PATH", "best.pt"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))

# ── MySQL ─────────────────────────────────────────────────────────────────────
MYSQL_CONFIG = {
    "host":     os.getenv("MYSQL_HOST"),
    "port":     int(os.getenv("MYSQL_PORT", "3306")),
    "database": os.getenv("MYSQL_DATABASE"),
    "user":     os.getenv("MYSQL_USER"),
    "password": os.getenv("MYSQL_PASSWORD"),
}

_missing_mysql = [k for k, v in MYSQL_CONFIG.items() if v is None]
if _missing_mysql:
    raise RuntimeError(f"❌  Variables MySQL manquantes : {', '.join(_missing_mysql)}")

# ── RAG ───────────────────────────────────────────────────────────────────────
DOCS_DIR      = Path(os.getenv("DOCS_DIR", "docs"))
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))
TOP_K_QUERY   = int(os.getenv("TOP_K_QUERY", "4"))

# =============================================================================
# Chargement des modèles
# =============================================================================

_yolo_model = None
_embedder   = None
vector_store: list[dict] = []


def get_yolo() -> YOLO:
    global _yolo_model
    if _yolo_model is None:
        print("Chargement du modèle YOLO...")
        _yolo_model = YOLO(str(YOLO_MODEL_PATH))
        print("Modèle YOLO prêt.")
    return _yolo_model


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        print("Chargement du modèle d'embedding...")
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
        print("Modèle d'embedding prêt.")
    return _embedder


# =============================================================================
# Utilitaires – MySQL
# =============================================================================

def get_connection():
    """Ouvre et retourne une connexion MySQL."""
    return mysql.connector.connect(**MYSQL_CONFIG)


def serialize_row(row: dict) -> dict:
    """Désérialise les champs JSON (causes, consequences, traitements) en listes Python."""
    for field in ("causes", "consequences", "traitements"):
        val = row.get(field)
        if val:
            try:
                row[field] = json.loads(val)
            except (json.JSONDecodeError, TypeError):
                row[field] = [val]
        else:
            row[field] = []
    return row


def parse_list_field(value) -> str:
    """Accepte une liste Python ou une string JSON → retourne une string JSON pour la base."""
    if isinstance(value, list):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return json.dumps(parsed, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
        return json.dumps([value], ensure_ascii=False)
    return json.dumps([], ensure_ascii=False)


def get_maladie_from_db(label_brut: str) -> dict | None:
    """Récupère une maladie par son label YOLO brut."""
    try:
        conn   = get_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM maladie WHERE label = %s LIMIT 1", (label_brut,))
        row = cursor.fetchone()
        cursor.close()
        conn.close()
        return serialize_row(row) if row else None
    except MySQLError as e:
        print(f"[MySQL ERROR] {e}")
        return None


# =============================================================================
# Utilitaires – YOLO
# =============================================================================

def run_yolo(image: Image.Image) -> tuple[list, str]:
    """Détection + image annotée base64."""
    results       = get_yolo().predict(source=image, conf=CONFIDENCE_THRESHOLD, verbose=False)
    annotated_rgb = results[0].plot()[:, :, ::-1]
    buf = io.BytesIO()
    Image.fromarray(annotated_rgb).save(buf, format="PNG")
    return results, base64.b64encode(buf.getvalue()).decode("utf-8")


def run_yolo_light(image: Image.Image) -> list:
    """Détection seule, sans image annotée."""
    return get_yolo().predict(source=image, conf=CONFIDENCE_THRESHOLD, verbose=False)


# =============================================================================
# Utilitaires – RAG
# =============================================================================

def extract_text_from_pdf(pdf_path: Path) -> list[dict]:
    doc, pages = fitz.open(str(pdf_path)), []
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if text:
            pages.append({"text": text, "source": pdf_path.name, "page": i + 1})
    return pages


def chunk_text(text: str) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + CHUNK_SIZE])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def get_embedding(text: str) -> list[float]:
    return get_embedder().encode(text).tolist()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    norm = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(np.dot(va, vb) / norm) if norm else 0.0


def retrieve(query_emb: list[float], top_k: int) -> list[dict]:
    scored = [{**c, "score": cosine_similarity(query_emb, c["embedding"])} for c in vector_store]
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


# =============================================================================
# Utilitaires – Groq LLM
# =============================================================================

def ask_groq(question: str, context: str) -> str:
    headers  = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    messages = [
        {"role": "system", "content": (
            "Tu es un assistant expert en agriculture du cacao. "
            "Réponds en te basant UNIQUEMENT sur le contexte fourni. "
            "Si la réponse n'est pas dans le contexte, dis-le clairement. "
            "Sois précis, structuré et concis."
        )},
        {"role": "user", "content": f"Contexte :\n---\n{context}\n---\n\nQuestion : {question}\n\nRéponse :"},
    ]
    resp = requests.post(
        f"{GROQ_BASE_URL}/chat/completions",
        headers=headers,
        json={"model": CHAT_MODEL, "messages": messages, "max_tokens": 1024},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


# =============================================================================
# Indexation automatique au démarrage
# =============================================================================

def auto_index():
    global vector_store
    vector_store = []
    DOCS_DIR.mkdir(exist_ok=True)
    pdf_files = list(DOCS_DIR.glob("*.pdf"))
    if not pdf_files:
        print("[INDEX] Aucun PDF trouvé dans docs/ — indexation ignorée.")
        return
    print(f"[INDEX] Indexation de {len(pdf_files)} fichier(s) PDF...")
    total_chunks = 0
    for pdf_path in pdf_files:
        for page in extract_text_from_pdf(pdf_path):
            for chunk in chunk_text(page["text"]):
                if chunk.strip():
                    vector_store.append({
                        "text": chunk, "embedding": get_embedding(chunk),
                        "source": page["source"], "page": page["page"],
                    })
                    total_chunks += 1
        print(f"[INDEX] ✔ {pdf_path.name}")
    print(f"[INDEX] Terminée — {total_chunks} chunks chargés.")


# =============================================================================
# Logique de détection partagée
# =============================================================================

def _detect_core(image: Image.Image, include_image: bool) -> tuple[dict, int]:
    if include_image:
        results, image_b64 = run_yolo(image)
        base = {"image_annotee": image_b64}
    else:
        results = run_yolo_light(image)
        base = {}

    if not results or len(results[0].boxes) == 0:
        return {**base, "error": "Aucune maladie détectée. Soumettez une image plus nette.", "detection": None}, 200

    boxes      = results[0].boxes
    best_idx   = int(boxes.conf.argmax())
    confidence = float(boxes.conf[best_idx])
    label_brut = get_yolo().names[int(boxes.cls[best_idx])]

    if confidence < CONFIDENCE_THRESHOLD:
        return {**base,
            "error":     f"Confiance trop faible ({confidence:.0%}). Soumettez une meilleure image.",
            "detection": {"label_brut": label_brut, "confiance": round(confidence, 4)},
        }, 200

    print(f"[DETECT] YOLO label='{label_brut}' conf={confidence:.2%}")
    maladie = get_maladie_from_db(label_brut)

    if maladie is None:
        return {**base,
            "error": f"Label '{label_brut}' non référencé en base de données.",
            "detection": {"label_brut": label_brut, "confiance": round(confidence, 4), "trouve_en_db": False},
        }, 404

    print(f"[DETECT] DB match → '{maladie['nom']}'")
    return {**base,
        "detection":    {"label_brut": label_brut, "confiance": round(confidence, 4), "trouve_en_db": True},
        "maladie":      maladie["nom"],
        "resume":       maladie.get("resume", ""),
        "causes":       maladie.get("causes", []),
        "consequences": maladie.get("consequences", []),
        "traitements":  maladie.get("traitements", []),
    }, 200


# =============================================================================
# Routes – Pages statiques
# =============================================================================

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/test")
def test_page():
    return send_from_directory("static", "test.html")


# =============================================================================
# Routes – Statut général
# =============================================================================

@app.route("/api/status", methods=["GET"])
def status():
    docs    = list(DOCS_DIR.glob("*.pdf")) if DOCS_DIR.exists() else []
    db_ok   = False
    groq_ok = False
    try:
        conn = get_connection()
        conn.close()
        db_ok = True
    except MySQLError:
        pass
    try:
        r = requests.get(f"{GROQ_BASE_URL}/models",
                         headers={"Authorization": f"Bearer {GROQ_API_KEY}"}, timeout=5)
        groq_ok = r.ok
    except Exception:
        pass
    return jsonify({
        "groq_connected":  groq_ok,
        "chat_model":      CHAT_MODEL,
        "embed_model":     "all-MiniLM-L6-v2 (local)",
        "yolo_model":      str(YOLO_MODEL_PATH),
        "db_connected":    db_ok,
        "docs_found":      [p.name for p in docs],
        "chunks_indexed":  len(vector_store),
    })


# =============================================================================
# Routes – Détection YOLO
# =============================================================================

@app.route("/api/detect", methods=["POST"])
def detect():
    """Version complète : JSON + image annotée base64."""
    if "image" not in request.files:
        return jsonify({"error": "Champ 'image' manquant"}), 400
    try:
        image = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
    except Exception:
        return jsonify({"error": "Image invalide ou corrompue"}), 400
    resp, code = _detect_core(image, include_image=True)
    return jsonify(resp), code


@app.route("/api/detect/light", methods=["POST"])
def detect_light():
    """Version mobile : JSON seul, sans image base64."""
    if "image" not in request.files:
        return jsonify({"error": "Champ 'image' manquant"}), 400
    try:
        image = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
    except Exception:
        return jsonify({"error": "Image invalide ou corrompue"}), 400
    resp, code = _detect_core(image, include_image=False)
    return jsonify(resp), code


# =============================================================================
# Routes – RAG / Chat
# =============================================================================

@app.route("/api/index", methods=["POST"])
def index_documents():
    auto_index()
    return jsonify({"status": "ok", "chunks_indexed": len(vector_store)})


@app.route("/api/query", methods=["POST"])
def query():
    body     = request.get_json(force=True)
    question = (body.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Champ 'question' manquant"}), 400
    # Indexation automatique à la première requête
    if not vector_store:
        auto_index()
    if not vector_store:
        return jsonify({"error": "Aucun document indexé."}), 400
    query_emb  = get_embedding(question)
    top_chunks = retrieve(query_emb, TOP_K_QUERY)
    context    = "\n\n".join(f"[{c['source']} – p.{c['page']}]\n{c['text']}" for c in top_chunks)
    try:
        answer = ask_groq(question, context)
    except Exception as e:
        return jsonify({"error": f"Erreur Groq : {str(e)}"}), 500
    return jsonify({
        "answer":  answer,
        "sources": [{"source": c["source"], "page": c["page"], "score": round(c["score"], 4)}
                    for c in top_chunks],
    })


# =============================================================================
# Routes – CRUD Maladies
# =============================================================================

@app.route("/api/db/status", methods=["GET"])
def db_status():
    try:
        conn = get_connection()
        conn.close()
        return jsonify({"connected": True, "database": MYSQL_CONFIG["database"]})
    except MySQLError as e:
        return jsonify({"connected": False, "error": str(e)}), 500


@app.route("/api/db/maladies/all", methods=["GET"])
def get_all_maladies():
    try:
        conn   = get_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM maladie ORDER BY nom")
        rows = [serialize_row(row) for row in cursor.fetchall()]
        cursor.close(); conn.close()
        return jsonify({"maladies": rows, "total": len(rows)})
    except MySQLError as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/db/maladies/bylabel/<string:label>", methods=["GET"])
def get_maladie_by_label(label: str):
    try:
        conn   = get_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM maladie WHERE label = %s LIMIT 1", (label,))
        row = cursor.fetchone()
        cursor.close(); conn.close()
        if row is None:
            return jsonify({"error": f"Label '{label}' introuvable en base"}), 404
        return jsonify(serialize_row(row))
    except MySQLError as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/db/maladies/create", methods=["POST"])
def create_maladie():
    body  = request.get_json(force=True)
    label = (body.get("label") or "").strip()
    nom   = (body.get("nom")   or "").strip()
    if not label or not nom:
        return jsonify({"error": "Les champs 'label' et 'nom' sont obligatoires"}), 400
    resume       = (body.get("resume") or "").strip()
    causes       = parse_list_field(body.get("causes",       []))
    consequences = parse_list_field(body.get("consequences", []))
    traitements  = parse_list_field(body.get("traitements",  []))
    try:
        conn   = get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO maladie (label, nom, resume, causes, consequences, traitements) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (label, nom, resume, causes, consequences, traitements),
        )
        conn.commit()
        new_id = cursor.lastrowid
        cursor.close(); conn.close()
        return jsonify({
            "id": new_id, "label": label, "nom": nom, "resume": resume,
            "causes": json.loads(causes), "consequences": json.loads(consequences),
            "traitements": json.loads(traitements),
        }), 201
    except MySQLError as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/db/maladies/update/<string:label>", methods=["PUT"])
def update_maladie(label: str):
    body = request.get_json(force=True)
    fields, values = [], []
    if "nom"          in body: fields.append("nom = %s");          values.append((body["nom"] or "").strip())
    if "resume"       in body: fields.append("resume = %s");       values.append((body["resume"] or "").strip())
    if "causes"       in body: fields.append("causes = %s");       values.append(parse_list_field(body["causes"]))
    if "consequences" in body: fields.append("consequences = %s"); values.append(parse_list_field(body["consequences"]))
    if "traitements"  in body: fields.append("traitements = %s");  values.append(parse_list_field(body["traitements"]))
    if not fields:
        return jsonify({"error": "Aucun champ à mettre à jour fourni"}), 400
    values.append(label)
    try:
        conn   = get_connection()
        cursor = conn.cursor()
        cursor.execute(f"UPDATE maladie SET {', '.join(fields)} WHERE label = %s", tuple(values))
        conn.commit()
        affected = cursor.rowcount
        cursor.close(); conn.close()
        if affected == 0:
            return jsonify({"error": f"Label '{label}' introuvable"}), 404
        return jsonify({"message": f"Maladie '{label}' mise à jour"})
    except MySQLError as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/db/maladies/delete/<string:label>", methods=["DELETE"])
def delete_maladie(label: str):
    try:
        conn   = get_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM maladie WHERE label = %s", (label,))
        conn.commit()
        affected = cursor.rowcount
        cursor.close(); conn.close()
        if affected == 0:
            return jsonify({"error": f"Label '{label}' introuvable"}), 404
        return jsonify({"message": f"Maladie '{label}' supprimée"})
    except MySQLError as e:
        return jsonify({"error": str(e)}), 500


# =============================================================================
# Routes – CRUD Documents
# =============================================================================

@app.route("/api/db/documents", methods=["GET"])
def get_all_documents():
    indexe_filter = request.args.get("indexe")
    try:
        conn   = get_connection()
        cursor = conn.cursor(dictionary=True)
        if indexe_filter is not None:
            cursor.execute("SELECT * FROM document WHERE indexe = %s ORDER BY titre", (int(indexe_filter),))
        else:
            cursor.execute("SELECT * FROM document ORDER BY titre")
        rows = cursor.fetchall()
        cursor.close(); conn.close()
        return jsonify({"documents": rows, "total": len(rows)})
    except MySQLError as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/db/documents/<int:doc_id>", methods=["GET"])
def get_document_by_id(doc_id: int):
    try:
        conn   = get_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM document WHERE id = %s LIMIT 1", (doc_id,))
        row = cursor.fetchone()
        cursor.close(); conn.close()
        if row is None:
            return jsonify({"error": f"Document id={doc_id} introuvable"}), 404
        return jsonify(row)
    except MySQLError as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/db/documents", methods=["POST"])
def create_document():
    body        = request.get_json(force=True)
    nom_fichier = (body.get("nom_fichier") or "").strip()
    if not nom_fichier:
        return jsonify({"error": "Le champ 'nom_fichier' est obligatoire"}), 400
    titre       = (body.get("titre")       or "").strip() or None
    source      = (body.get("source")      or "").strip() or None
    annee       = body.get("annee")
    description = (body.get("description") or "").strip() or None
    indexe      = int(bool(body.get("indexe", False)))
    try:
        conn   = get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO document (nom_fichier, titre, source, annee, description, indexe) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (nom_fichier, titre, source, annee, description, indexe),
        )
        conn.commit()
        new_id = cursor.lastrowid
        cursor.close(); conn.close()
        return jsonify({
            "id": new_id, "nom_fichier": nom_fichier, "titre": titre,
            "source": source, "annee": annee, "description": description, "indexe": bool(indexe),
        }), 201
    except MySQLError as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/db/documents/<int:doc_id>", methods=["PUT"])
def update_document(doc_id: int):
    body = request.get_json(force=True)
    fields, values = [], []
    if "nom_fichier"  in body: fields.append("nom_fichier = %s");  values.append((body["nom_fichier"] or "").strip())
    if "titre"        in body: fields.append("titre = %s");        values.append((body["titre"] or "").strip() or None)
    if "source"       in body: fields.append("source = %s");       values.append((body["source"] or "").strip() or None)
    if "annee"        in body: fields.append("annee = %s");        values.append(body["annee"])
    if "description"  in body: fields.append("description = %s");  values.append((body["description"] or "").strip() or None)
    if "indexe"       in body: fields.append("indexe = %s");       values.append(int(bool(body["indexe"])))
    if not fields:
        return jsonify({"error": "Aucun champ à mettre à jour fourni"}), 400
    values.append(doc_id)
    try:
        conn   = get_connection()
        cursor = conn.cursor()
        cursor.execute(f"UPDATE document SET {', '.join(fields)} WHERE id = %s", tuple(values))
        conn.commit()
        affected = cursor.rowcount
        cursor.close(); conn.close()
        if affected == 0:
            return jsonify({"error": f"Document id={doc_id} introuvable"}), 404
        return jsonify({"message": f"Document id={doc_id} mis à jour"})
    except MySQLError as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/db/documents/<int:doc_id>/indexe", methods=["PATCH"])
def toggle_indexe(doc_id: int):
    body = request.get_json(force=True)
    if "indexe" not in body:
        return jsonify({"error": "Le champ 'indexe' est obligatoire"}), 400
    indexe = int(bool(body["indexe"]))
    try:
        conn   = get_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE document SET indexe = %s WHERE id = %s", (indexe, doc_id))
        conn.commit()
        affected = cursor.rowcount
        cursor.close(); conn.close()
        if affected == 0:
            return jsonify({"error": f"Document id={doc_id} introuvable"}), 404
        return jsonify({"message": f"Document id={doc_id} indexe={bool(indexe)}"})
    except MySQLError as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/db/documents/<int:doc_id>", methods=["DELETE"])
def delete_document(doc_id: int):
    try:
        conn   = get_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM document WHERE id = %s", (doc_id,))
        conn.commit()
        affected = cursor.rowcount
        cursor.close(); conn.close()
        if affected == 0:
            return jsonify({"error": f"Document id={doc_id} introuvable"}), 404
        return jsonify({"message": f"Document id={doc_id} supprimé"})
    except MySQLError as e:
        return jsonify({"error": str(e)}), 500


# =============================================================================
# Point d'entrée
# =============================================================================

# =============================================================================
# Indexation — déclenchée à la première requête /api/query
# =============================================================================

# =============================================================================
# Point d'entrée (développement local uniquement)
# =============================================================================

if __name__ == "__main__":
    port  = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "False").lower() == "true"
    app.run(debug=debug, port=port, host="0.0.0.0", threaded=True)