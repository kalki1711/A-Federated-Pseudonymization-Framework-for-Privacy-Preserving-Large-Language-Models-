# federated_pseudonymization_streamlit.py
import streamlit as st
import os
import json
import hashlib
import base64
import numpy as np
from cryptography.fernet import Fernet

# Gemini
import google.generativeai as genai

# RAG
from sentence_transformers import SentenceTransformer
import faiss

# NLP
import spacy
import spacy.cli

# ---------------------------------------------------------
# Load spaCy Model
# ---------------------------------------------------------
try:
    nlp = spacy.load("en_core_web_sm")
except:
    spacy.cli.download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

# ---------------------------------------------------------
# Config
# ---------------------------------------------------------
DATA_DIR = "./streamlit_data"
DOC_STORE_DIR = os.path.join(DATA_DIR, "docs")
os.makedirs(DOC_STORE_DIR, exist_ok=True)

AUTH_TOKEN = os.environ.get("DEMO_AUTH_TOKEN", "demo-secret-token")

# Gemini Setup
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "<PUT-YOUR-API-KEY>")
genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel("gemini-pro")

# ---------------------------------------------------------
# Secure Mapping
# ---------------------------------------------------------
class SecureMapping:
    def __init__(self, keyfile=os.path.join(DATA_DIR, "mapping.key"),
                 mapfile=os.path.join(DATA_DIR, "mapping.enc")):
        self.keyfile = keyfile
        self.mapfile = mapfile
        self._load_or_create_key()
        self.fernet = Fernet(self.key)
        self.mapping = {}
        if os.path.exists(self.mapfile):
            self._load()

    def _load_or_create_key(self):
        if os.path.exists(self.keyfile):
            self.key = open(self.keyfile, "rb").read()
        else:
            self.key = Fernet.generate_key()
            open(self.keyfile, "wb").write(self.key)

    def _load(self):
        raw = open(self.mapfile, "rb").read()
        decrypted = self.fernet.decrypt(raw)
        self.mapping = json.loads(decrypted.decode())

    def save(self):
        data = json.dumps(self.mapping).encode()
        encrypted = self.fernet.encrypt(data)
        open(self.mapfile, "wb").write(encrypted)

    def get_pseudonym(self, token: str) -> str:
        if token in self.mapping:
            return self.mapping[token]
        h = hashlib.sha256(token.encode() + self.key).digest()
        pseudo = "[PSEUDO_" + base64.urlsafe_b64encode(h)[:10].decode() + "]"
        self.mapping[token] = pseudo
        return pseudo

    def depseudonymize(self, text: str) -> str:
        out = text
        for orig, pseudo in sorted(self.mapping.items(), key=lambda x: -len(x[1])):
            out = out.replace(pseudo, orig)
        return out


mapping = SecureMapping()

# ---------------------------------------------------------
# Pseudonymizer
# ---------------------------------------------------------
class Pseudonymizer:
    def __init__(self, mapping: SecureMapping):
        self.mapping = mapping
        self.allowed = ["PERSON", "ORG", "GPE", "LOC", "DATE", "TIME", "EMAIL", "MONEY", "NORP"]

    def pseudonymize(self, text: str):
        doc = nlp(text)
        ents = [(ent.text, ent.label_) for ent in doc.ents]
        replaced = text
        repl_list = []
        for ent_text, label in sorted(ents, key=lambda x: len(x[0]), reverse=True):
            if label not in self.allowed:
                continue
            pseudo = self.mapping.get_pseudonym(ent_text)
            replaced = replaced.replace(ent_text, pseudo)
            repl_list.append((ent_text, pseudo))
        return replaced, repl_list


pseudo = Pseudonymizer(mapping)

# ---------------------------------------------------------
# Embedding + FAISS
# ---------------------------------------------------------
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
RAG_DIM = 384

index = faiss.IndexFlatL2(RAG_DIM)
doc_store = []


def index_document(doc_id, pseudotext):
    emb = embedder.encode([pseudotext], convert_to_numpy=True)
    index.add(emb)
    path = os.path.join(DOC_STORE_DIR, f"{doc_id}.txt")
    open(path, "w", encoding="utf-8").write(pseudotext)
    doc_store.append({"id": doc_id, "pseudotext": pseudotext, "path": path})


def retrieve_similar(query, top_k=4):
    if index.ntotal == 0:
        return []
    q_emb = embedder.encode([query], convert_to_numpy=True)
    D, I = index.search(q_emb, top_k)
    results = []
    for idx in I[0]:
        if idx < len(doc_store):
            results.append(doc_store[idx])
    return results


# ---------------------------------------------------------
# Gemini Chat
# ---------------------------------------------------------
def generate_with_model(prompt: str) -> str:
    try:
        response = gemini_model.generate_content(prompt)
        return response.text if response.text else "[empty]"
    except Exception as e:
        return f"[Gemini API error: {e}]"


# ---------------------------------------------------------
# STREAMLIT UI
# ---------------------------------------------------------
st.title("🔐 Federated Pseudonymization + RAG Chat (Gemini + Streamlit)")
st.write("Upload sensitive text, pseudonymize locally, store encrypted mappings, and chat with RAG.")
st.info(f"**Auth Token:** {AUTH_TOKEN}")

tab1, tab2, tab3 = st.tabs(["📤 Upload Document", "💬 Chat", "🔓 Retrieve Original"])

# ---------------------------------------------------------
# TAB 1 — Upload Documents
# ---------------------------------------------------------
with tab1:
    st.header("Upload Sensitive Document")

    doc_id = st.text_input("Document ID")
    raw_text = st.text_area("Paste Raw Sensitive Text")

    if st.button("Pseudonymize & Store"):
        if not doc_id or not raw_text:
            st.error("Missing document ID or text.")
        else:
            pseudotext, repl = pseudo.pseudonymize(raw_text)
            mapping.save()
            index_document(doc_id, pseudotext)

            st.success("Stored!")
            st.subheader("Pseudonym Mapping")
            for orig, pseudo_t in repl:
                st.write(f"**{orig}** → `{pseudo_t}`")

            st.subheader("Pseudonymized Text")
            st.code(pseudotext)


# ---------------------------------------------------------
# TAB 2 — Chat
# ---------------------------------------------------------
with tab2:
    st.header("Chat with RAG + Gemini")

    user_msg = st.text_input("Your message")

    if st.button("Send"):
        if not user_msg.strip():
            st.warning("Enter a message.")
        else:
            hits = retrieve_similar(user_msg)
            context = "\n\n".join(h["pseudotext"] for h in hits)

            prompt = f"Context:\n{context}\n\nUser: {user_msg}\nAssistant:"

            reply = generate_with_model(prompt)
            st.chat_message("user").write(user_msg)
            st.chat_message("assistant").write(reply)


# ---------------------------------------------------------
# TAB 3 — Retrieve Original
# ---------------------------------------------------------
with tab3:
    st.header("Retrieve Original Sensitive Document")

    rid = st.text_input("Document ID to retrieve")
    tok = st.text_input("Auth Token", type="password")

    if st.button("Retrieve"):
        if tok != AUTH_TOKEN:
            st.error("Unauthorized")
        else:
            found = False
            for d in doc_store:
                if d["id"] == rid:
                    original = mapping.depseudonymize(d["pseudotext"])
                    st.success("Here is your sensitive text:")
                    st.code(original)
                    found = True
            if not found:
                st.error("Document not found.")
