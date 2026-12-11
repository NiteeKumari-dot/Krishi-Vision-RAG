from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import re
import uuid
import sqlite3
import secrets
import base64 as urlsafe_base64
from email.message import EmailMessage
from datetime import timedelta

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2.credentials import Credentials as GoogleCredentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build as google_build
from fastembed import TextEmbedding
from groq import Groq
from PIL import Image, UnidentifiedImageError
from qdrant_client import QdrantClient, models

# =============================================================================
# Krishi-Vision — open-world crop-health screening with evidence-aware agricultural guidance.
# The vision model may describe crops/conditions outside the bundled taxonomy.
# Verified advice is only shown for exact records present in the local knowledge base.
# Workflow: image -> open-world visual screening -> exact knowledge retrieval -> advisory.
# =============================================================================

ROOT = Path(__file__).resolve().parent
KB_FILE = ROOT / "knowledge_base" / "agricultural_knowledge.json"
EVALUATION_FILE = ROOT / "data" / "evaluations.csv"
TAXONOMY_FILE = ROOT / "data" / "taxonomy" / "crop_health_taxonomy.json"
LOCAL_QDRANT_PATH = ROOT / "qdrant_local"

load_dotenv(ROOT / ".env", override=False)

GMAIL_SEND_SCOPE = ["https://www.googleapis.com/auth/gmail.send"]
GOOGLE_OAUTH_CLIENT_FILE = Path(os.getenv("GOOGLE_OAUTH_CLIENT_FILE", "credentials.json"))
if not GOOGLE_OAUTH_CLIENT_FILE.is_absolute():
    GOOGLE_OAUTH_CLIENT_FILE = ROOT / GOOGLE_OAUTH_CLIENT_FILE
GOOGLE_OAUTH_TOKEN_FILE = Path(os.getenv("GOOGLE_OAUTH_TOKEN_FILE", "data/gmail_token.json"))
if not GOOGLE_OAUTH_TOKEN_FILE.is_absolute():
    GOOGLE_OAUTH_TOKEN_FILE = ROOT / GOOGLE_OAUTH_TOKEN_FILE

APP_NAME = "Krishi-Vision"
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "krishi_agricultural_knowledge").strip()
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip()
VECTOR_SIZE = 384  # BAAI/bge-small-en-v1.5
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b").strip()
TEXT_MODEL = os.getenv("GROQ_TEXT_MODEL", "openai/gpt-oss-120b").strip()
TOP_K_DEFAULT = max(1, min(8, int(os.getenv("RETRIEVAL_TOP_K", "4"))))
# Replace this URL in .env with your own hosted MP4 if desired.
HERO_VIDEO_URL = os.getenv(
    "HERO_VIDEO_URL",
    "https://videos.pexels.com/video-files/6583135/6583135-hd_1920_1080_25fps.mp4",
).strip()

# English and Hindi are enabled now. The catalog is deliberately extensible so
# additional Indian languages can be added without changing diagnosis and knowledge identifiers.
LANGUAGE_CATALOG = {
    "English": "English",
    "हिन्दी": "Hindi",
    "ਪੰਜਾਬੀ": "Punjabi",
    "বাংলা": "Bengali",
    "मराठी": "Marathi",
    "தமிழ்": "Tamil",
    "తెలుగు": "Telugu",
}
ACTIVE_LANGUAGES = ["English", "हिन्दी"]

UI_TEXT = {
    "English": {
        "language": "Language preference", "state": "State / Union Territory", "nav": "Navigation", "diagnosis": "Crop Diagnosis",
        "knowledge": "Knowledge Base", "evaluation": "Evaluation", "upload": "1. Upload crop image",
        "choose": "Choose a JPG, JPEG, or PNG image", "ground_truth": "Ground-truth label (optional; for held-out evaluation)",
        "analyse": "Analyse image and generate advisory", "how": "How crop screening works",
        "vision": "1 · Open-world vision screening", "rag": "2 · Agricultural knowledge matching",
        "advice": "3 · Grounded or clearly-labelled preliminary advisory", "analysis": "2. Crop-health analysis",
        "likely_crop": "Likely crop", "predicted_condition": "Predicted condition", "category": "Condition category",
        "symptoms": "Visible symptoms", "uncertainty": "Model uncertainty", "retrieved": "3. Retrieved agricultural knowledge",
        "generated": "4. Agricultural advisory", "response_time": "5. Observed response time",
        "vision_api": "Vision API", "embedding": "Embedding", "qdrant": "Qdrant search",
        "text_generation": "Text generation", "total_latency": "Total observed pipeline latency",
        "not_recorded": "— Not recorded —", "source": "Source", "cause": "Cause",
        "organic": "Organic / cultural management", "chemical": "Chemical management",
        "unknown_notice": "This is a preliminary AI screening, not a confirmed diagnosis."
    },
    "Hindi": {
        "language": "भाषा चुनें", "state": "राज्य / केंद्र शासित प्रदेश", "nav": "नेविगेशन", "diagnosis": "फसल का निदान",
        "knowledge": "कृषि ज्ञान आधार", "evaluation": "मूल्यांकन", "upload": "1. फसल की तस्वीर अपलोड करें",
        "choose": "JPG, JPEG या PNG तस्वीर चुनें", "ground_truth": "सही लेबल (वैकल्पिक; मूल्यांकन के लिए)",
        "analyse": "तस्वीर का विश्लेषण करें और सलाह प्राप्त करें", "how": "सिस्टम कैसे काम करता है",
        "vision": "1 · विभिन्न फसलों की AI दृश्य जाँच", "rag": "2 · कृषि ज्ञान का मिलान",
        "advice": "3 · स्रोत-आधारित या स्पष्ट रूप से प्रारंभिक सलाह", "analysis": "2. फसल स्वास्थ्य विश्लेषण",
        "likely_crop": "संभावित फसल", "predicted_condition": "संभावित समस्या", "category": "समस्या की श्रेणी",
        "symptoms": "दिखाई देने वाले लक्षण", "uncertainty": "मॉडल की अनिश्चितता", "retrieved": "3. प्राप्त कृषि जानकारी",
        "generated": "4. कृषि सलाह", "not_recorded": "— दर्ज नहीं —", "source": "स्रोत",
        "cause": "कारण", "organic": "जैविक / कृषि प्रबंधन", "chemical": "रासायनिक प्रबंधन",
        "unknown_notice": "यह AI द्वारा प्रारंभिक जाँच है, अंतिम या पुष्ट निदान नहीं।"
    },
}

def tr(key: str) -> str:
    lang = st.session_state.get("kv_language", "English")
    return UI_TEXT.get(lang, UI_TEXT["English"]).get(key, UI_TEXT["English"].get(key, key))


def is_valid_email(email: str) -> bool:
    return bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", (email or "").strip()))


def get_navigation_options(is_authenticated: bool) -> list[str]:
    return (
        ["Dashboard", "Crop Diagnosis", "Search", "Contact"]
        if is_authenticated
        else ["Home", "About Us", "Features", "Search", "Contact", "Login", "Sign Up"]
    )


def resolve_navigation_page(query_page, redirect_target, nav_options, current_page, is_authenticated):
    if redirect_target in nav_options:
        return redirect_target
    if query_page in nav_options:
        return query_page
    if current_page in nav_options:
        return current_page
    return "Dashboard" if is_authenticated else "Home"

def translate_text(text: str, language: str) -> tuple[str, float]:
    """Translate user-facing generated content while preserving crop/disease names and citations."""
    if language == "English" or not text.strip():
        return text, 0.0
    client = get_groq_client()
    prompt = (
        f"Translate the following agricultural advisory into {language}. "
        "Keep scientific Latin names, crop/disease names, pesticide active ingredients, units, "
        "URLs and citation markers such as [K1] unchanged. Do not add facts or omit warnings. "
        "Use simple farmer-friendly language. Return only the translation.\n\n" + text
    )
    start = perf_counter()
    response = client.chat.completions.create(
        model=TEXT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_completion_tokens=1800,
    )
    return response.choices[0].message.content or text, (perf_counter() - start) * 1000


# The display/ground-truth labels include the crop to distinguish Tomato vs Potato blight.

def load_crop_health_taxonomy() -> dict[str, Any]:
    """Load and validate the expandable crop-health taxonomy."""
    if not TAXONOMY_FILE.exists():
        raise FileNotFoundError(
            f"Crop-health taxonomy not found: {TAXONOMY_FILE}"
        )

    try:
        data = json.loads(TAXONOMY_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid taxonomy JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Taxonomy must contain a JSON object.")

    crops = data.get("crops")
    if not isinstance(crops, list) or not crops:
        raise ValueError("Taxonomy must contain a non-empty crops list.")

    allowed_types = set(data.get("condition_types", []))
    if not allowed_types:
        raise ValueError("Taxonomy must define at least one condition type.")

    crop_names = set()

    for crop in crops:
        if not isinstance(crop, dict):
            raise ValueError("Each crop must be a JSON object.")

        name = str(crop.get("name", "")).strip()
        if not name:
            raise ValueError("Every crop must have a name.")

        if name.casefold() in crop_names:
            raise ValueError(f"Duplicate crop found: {name}")

        crop_names.add(name.casefold())

        conditions = crop.get("conditions", [])
        if not isinstance(conditions, list):
            raise ValueError(f"Conditions for {name} must be a list.")

        condition_names = set()

        for condition in conditions:
            if not isinstance(condition, dict):
                raise ValueError(
                    f"Invalid condition entry for crop {name}."
                )

            condition_name = str(condition.get("name", "")).strip()
            condition_type = str(condition.get("type", "")).strip()

            if not condition_name or not condition_type:
                raise ValueError(
                    f"Every condition for {name} needs a name and type."
                )
            if condition_type not in allowed_types:
                raise ValueError(
                    f"Condition '{condition_name}' for {name} uses unsupported "
                    f"type '{condition_type}'."
                )

            key = (condition_name.casefold(), condition_type.casefold())
            if key in condition_names:
                raise ValueError(
                    f"Duplicate condition '{condition_name}' for {name}."
                )

            condition_names.add(key)

    return data


# Load the taxonomy once when the application starts.
TAXONOMY = load_crop_health_taxonomy()


# Preserve the original PlantVillage evaluation baseline.
# Future additions to the taxonomy will not automatically become
# validated disease classes until their image data and knowledge
# records have been prepared and evaluated.
DISEASES_BY_CROP: dict[str, list[str]] = {
    crop["name"]: [
        condition["name"]
        for condition in crop.get("conditions", [])
        if (
            condition.get("type") == "disease"
            and condition.get("baseline_supported") is True
        )
    ]
    for crop in TAXONOMY["crops"]
    if any(
        condition.get("type") == "disease"
        and condition.get("baseline_supported") is True
        for condition in crop.get("conditions", [])
    )
}


# Ground-truth labels for the original nine-class evaluation.
GROUND_TRUTH_LABELS = [
    f"{crop} - {disease}"
    for crop, diseases in DISEASES_BY_CROP.items()
    for disease in diseases
]


# Backward-compatible, condition-neutral record schema. The legacy JSON key
# "disease" is retained as the canonical condition label so existing records
# and Qdrant filters remain compatible. New records may describe pests,
# nutrient deficiencies and abiotic disorders as well as diseases.
REQUIRED_KB_FIELDS = (
    "crop", "disease", "symptoms", "cause", "organic_remedy",
    "chemical_remedy", "source",
)
OPTIONAL_KB_FIELDS = (
    "source_url", "additional_source_url", "dataset_label", "condition_type",
    "region", "state", "language", "verification_status", "reviewed_by",
    "review_date", "source_published_date", "notes",
)
KB_FIELDS = REQUIRED_KB_FIELDS + OPTIONAL_KB_FIELDS
ALLOWED_KB_TYPES = {"disease", "pest", "nutrient_deficiency", "abiotic_disorder", "other"}
INDIAN_STATES_AND_UTS = [
    "All India", "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala",
    "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Odisha",
    "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh",
    "Uttarakhand", "West Bengal", "Andaman and Nicobar Islands", "Chandigarh",
    "Dadra and Nagar Haveli and Daman and Diu", "Delhi", "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry"
]

EVALUATION_COLUMNS = [
    "timestamp_utc",
    "image_name",
    "predicted_crop",
    "predicted_disease",
    "ground_truth_label",
    "correct_exact_match",
    "vision_api_latency_ms",
    "embedding_latency_ms",
    "qdrant_search_latency_ms",
    "retrieval_latency_ms",
    "generation_api_latency_ms",
    "total_latency_ms",
    "retrieved_sources",
]

# =============================================================================
# Page setup and styling
# =============================================================================

st.set_page_config(
    page_title="Krishi-Vision | Smart Crop Health",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root{--forest:#123d2a;--green:#267447;--leaf:#78a942;--lime:#d7e8b5;--cream:#f7f7ef;--paper:#fff;--ink:#1b3025;--muted:#68776d;--line:#e4eadd;--gold:#e8b95b}
    html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--ink)}
    .stApp{background:#fbfcf8;color:var(--ink)}
    [data-testid="stHeader"]{background:transparent;height:0;min-height:0}
    [data-testid="stToolbar"],#MainMenu,footer,[data-testid="stStatusWidget"],[data-testid="stSidebar"]{display:none!important}
    [data-testid="stAppViewContainer"]{padding-top:0!important}
    [data-testid="stAppViewContainer"]>.main .block-container{max-width:1440px;padding:0 0 2rem}
    .kv-brandbar{display:flex;align-items:center;justify-content:space-between;padding:1rem clamp(20px,5vw,76px);background:#fff;border-bottom:1px solid #edf0e8}
    .kv-brand-left{display:flex;align-items:center;gap:.85rem}.kv-emblem{width:48px;height:48px;border-radius:16px;background:#eff5e7;display:flex;align-items:center;justify-content:center}
    .kv-brand-name{font-family:'Manrope',sans-serif;font-size:1.55rem;font-weight:800;letter-spacing:-.06em;color:var(--forest);line-height:1.05}
    .kv-brand-tag{font-size:.76rem;color:#738075;letter-spacing:.04em;margin-top:.2rem}.kv-brand-right{display:none}
    [data-testid="stHorizontalBlock"]{gap:1rem}
    .kv-nav-wrap{padding:.35rem clamp(16px,4vw,64px);background:#fff;border-bottom:1px solid var(--line)}
    .kv-nav-wrap [data-testid="stRadio"]>div{gap:.35rem;flex-wrap:wrap}
    .kv-nav-wrap [data-testid="stRadio"] label{padding:.52rem .9rem;border-radius:999px;color:#3c5a46!important;font-weight:700;font-size:.9rem}
    .kv-nav-wrap [data-testid="stRadio"] label p{color:inherit!important}
    .kv-nav-wrap [data-testid="stRadio"] label:has(input:checked){background:#eaf2df;color:#17482e!important}
    [data-testid="stRadio"]>div{gap:.35rem;flex-wrap:wrap}
    [data-testid="stRadio"] label{border-radius:999px;padding:.48rem .8rem;font-weight:650}
    [data-testid="stRadio"] label:has(input:checked){background:#eaf2df;color:#17482e!important}
    [data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stSelectbox"]>div>div{border-radius:12px!important;border-color:#dce6d8!important;background:#fff}
    div.stButton>button{border-radius:999px;min-height:2.8rem;padding:.55rem 1.2rem;font-weight:700;border:1px solid #cbd9c8;background:#fff;color:var(--forest);transition:all .18s ease}
    div.stButton>button[kind="primary"]{background:var(--green);border-color:var(--green);color:#fff}
    div.stButton>button:hover{transform:translateY(-2px);box-shadow:0 9px 22px rgba(18,61,42,.12);border-color:var(--green)}
    .kv-hero{height:clamp(440px,48vw,640px);position:relative;overflow:hidden;display:flex;align-items:center;background:#193e2a;border-radius:0 0 30px 30px;margin:0 0 1.2rem}
    .kv-hero video{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}
    .kv-hero-shade{position:absolute;inset:0;background:linear-gradient(90deg,rgba(7,35,23,.88) 0%,rgba(7,35,23,.62) 48%,rgba(7,35,23,.08) 100%),linear-gradient(0deg,rgba(0,0,0,.22),transparent 60%)}
    .kv-hero-copy{position:relative;z-index:2;color:#fff;padding:3rem clamp(24px,7vw,105px);max-width:920px}
    .kv-hero-kicker{display:inline-block;padding:.48rem .9rem;border-radius:999px;background:rgba(230,244,211,.15);border:1px solid rgba(230,244,211,.4);font-size:.75rem;letter-spacing:.14em;font-weight:800;color:#e1f2ca}
    .kv-hero-copy h1{font-family:'Manrope',sans-serif;color:#fff!important;font-size:clamp(2.5rem,5.5vw,5rem);line-height:1.04;letter-spacing:-.065em;margin:1.15rem 0 .9rem;max-width:780px}
    .kv-hero-copy p{font-size:clamp(1rem,1.5vw,1.2rem);line-height:1.75;color:#f1f5eb;max-width:650px}
    .kv-section{padding:4rem clamp(22px,6vw,88px)}.kv-section.soft{background:linear-gradient(135deg,#f3f7e9,#fff9ef 72%,#edf5ec)}
    .kv-heading{text-align:center;font-family:'Manrope',sans-serif;font-size:clamp(1.6rem,2.6vw,2.35rem);font-weight:800;letter-spacing:-.05em;color:var(--forest);margin:0 0 .35rem}
    .kv-underline{width:64px;height:4px;border-radius:8px;background:var(--leaf);margin:.85rem auto 1.2rem}
    .kv-about{font-size:1.02rem;line-height:1.85;color:#526257}
    .kv-feature-card{height:100%;min-height:190px;background:#fff;border:1px solid var(--line);border-radius:20px;padding:1.45rem;box-shadow:0 12px 32px rgba(28,67,39,.055);margin:.3rem 0 .8rem;transition:transform .2s,box-shadow .2s}
    .kv-feature-card:hover{transform:translateY(-4px);box-shadow:0 18px 38px rgba(28,67,39,.11)}
    .kv-feature-icon{display:inline-flex;width:54px;height:54px;align-items:center;justify-content:center;border-radius:17px;background:#eff5e5;font-size:1.8rem}
    .kv-feature-card h3{font-family:'Manrope',sans-serif;font-size:1.06rem;color:var(--forest);margin:.9rem 0 .45rem;letter-spacing:-.025em}
    .kv-feature-card p{font-size:.91rem;color:var(--muted);line-height:1.65;margin:0}
    .kv-step-no{display:flex;width:38px;height:38px;align-items:center;justify-content:center;border-radius:50%;background:#eaf2df;color:var(--green);font-weight:800}
    .kv-auth-card{background:#fff;border:1px solid var(--line);border-radius:22px;padding:1.5rem;box-shadow:0 18px 48px rgba(28,67,39,.09)}
    .kv-auth-banner{background:linear-gradient(120deg,#123d2a,#267447);color:white;border-radius:22px;padding:2rem;margin:1rem 0;box-shadow:0 16px 35px rgba(18,61,42,.16)}
    .kv-page-hero{padding:2.3rem clamp(22px,6vw,88px);background:linear-gradient(120deg,#edf4e5,#fff9ef);border-bottom:1px solid var(--line);margin-bottom:1.2rem}
    .kv-page-hero h1{font-family:'Manrope',sans-serif;font-size:clamp(1.8rem,3.5vw,2.8rem);letter-spacing:-.055em;color:var(--forest);margin:0 0 .35rem}
    .kv-page-hero p{color:#637267;margin:0;font-size:1rem}
    .kv-content{padding:1rem clamp(18px,5vw,70px)}
    [data-testid="stFileUploader"]{background:#f7faf3;border:1.5px dashed #b9cdb0;border-radius:20px;padding:1rem}
    [data-testid="stFileUploader"] section{border:0!important}
    [data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:16px;padding:1rem}
    [data-testid="stExpander"]{border:1px solid var(--line);border-radius:14px;background:#fff}
    .kv-footer{margin-top:2rem;background:linear-gradient(120deg,#0c3021,#174e32);color:#e9f2e7;padding:2.8rem clamp(22px,6vw,88px);border-radius:24px 24px 0 0}
    .kv-footer strong{font-family:'Manrope',sans-serif;color:#fff;font-size:1.25rem}
    .kv-resource-card{overflow:hidden;border-radius:20px;background:#fff;border:1px solid var(--line);box-shadow:0 12px 30px rgba(28,67,39,.07);height:100%}
    .kv-resource-card img{width:100%;height:175px;object-fit:cover;display:block}
    .kv-resource-copy{padding:1rem 1.1rem 1.2rem}.kv-resource-copy h3{font:800 1.05rem 'Manrope',sans-serif;color:var(--forest);margin:.1rem 0 .35rem}.kv-resource-copy p{font-size:.88rem;line-height:1.55;color:var(--muted);margin:0}
    /* Refined public header: remove Streamlit radio dots and present true pill navigation. */
    .kv-brandbar{min-height:104px;padding:1.35rem clamp(22px,6vw,92px);background:linear-gradient(105deg,#ffffff 0%,#f4f8ed 100%);border-bottom:1px solid #e3eadc;box-shadow:0 5px 22px rgba(18,61,42,.045)}
    .kv-emblem{width:60px;height:60px;border-radius:19px;background:linear-gradient(145deg,#e9f2dd,#f8f7e9);box-shadow:inset 0 0 0 1px #dce8d1}
    .kv-brand-name{font-size:1.9rem;letter-spacing:-.065em}
    .kv-brand-tag{font-size:.86rem;color:#637468;letter-spacing:.025em}
    .kv-nav-wrap{padding:.65rem clamp(16px,4vw,64px);background:#fff;border-bottom:1px solid #e8eee4}
    [data-testid="stRadio"]>div{display:flex;align-items:center;gap:.42rem;flex-wrap:wrap}
    [data-testid="stRadio"] label{display:flex!important;align-items:center;gap:0!important;padding:.62rem 1.05rem!important;border:1px solid transparent;border-radius:999px!important;background:transparent;transition:all .18s ease;margin:0!important}
    [data-testid="stRadio"] label>div:first-child{display:none!important}
    [data-testid="stRadio"] label:has(input:checked){background:#e9f2df!important;border-color:#d9e7ca!important;color:#17482e!important;box-shadow:0 3px 10px rgba(35,91,53,.06)}
    [data-testid="stRadio"] label:hover{background:#f3f7ee!important;border-color:#e4ecdc!important}
    [data-testid="stRadio"] label p{font-weight:700!important;font-size:.91rem!important}
    [data-testid="stAppViewContainer"]>.main .block-container>div>div:has(>[data-testid="stTextInput"]){padding-left:clamp(16px,4vw,64px);padding-right:clamp(16px,4vw,64px)}
    .kv-hero{min-height:540px;height:clamp(500px,55vw,690px);border-radius:0 0 34px 34px;margin-top:.15rem;box-shadow:0 20px 50px rgba(10,48,29,.16)}
    .kv-hero-copy{max-width:980px}
    .kv-hero-copy h1{max-width:850px;text-shadow:0 2px 20px rgba(0,0,0,.12)}
    .kv-section{padding:4.4rem clamp(22px,7vw,100px)}
    .kv-resource-card{border-radius:22px;transition:transform .2s ease,box-shadow .2s ease}
    .kv-resource-card:hover{transform:translateY(-5px);box-shadow:0 20px 42px rgba(28,67,39,.13)}
    .kv-resource-card img{height:220px}
    .kv-about-hero{display:grid;grid-template-columns:1.05fr .95fr;gap:2rem;align-items:center;padding:2.2rem;background:linear-gradient(130deg,#f0f6e8,#fffaf0);border:1px solid #e2ead9;border-radius:28px;box-shadow:0 16px 40px rgba(28,67,39,.07);margin:1.2rem 0 2rem}
    .kv-about-hero h2{font:800 clamp(1.7rem,3vw,2.6rem)/1.12 'Manrope',sans-serif;letter-spacing:-.055em;color:#123d2a;margin:.4rem 0 .8rem}
    .kv-about-hero p{color:#5c6c60;line-height:1.8;font-size:1.02rem}
    .kv-about-hero img{width:100%;height:320px;object-fit:cover;border-radius:21px;display:block}
    .kv-about-kicker{font-size:.75rem;font-weight:800;letter-spacing:.15em;color:#668e3d}
    .kv-about-panel{height:100%;padding:1.6rem;border:1px solid #e3eadc;border-radius:20px;background:#fff;box-shadow:0 10px 28px rgba(28,67,39,.055)}
    .kv-about-panel h3{font:800 1.1rem 'Manrope',sans-serif;color:#17482e;margin:.7rem 0 .5rem}
    .kv-about-panel p{color:#66756a;line-height:1.7;margin:0}
    @media(max-width:760px){.kv-brandbar{padding:.8rem 1rem;min-height:80px}.kv-brand-name{font-size:1.35rem}.kv-brand-tag{font-size:.7rem}.kv-emblem{width:46px;height:46px}.kv-hero{height:490px;min-height:490px;border-radius:0 0 20px 20px}.kv-hero-copy{padding:1.5rem}.kv-section{padding:2.7rem 1.1rem}.kv-feature-card{min-height:unset}.kv-page-hero{padding:1.7rem 1.2rem}.kv-about-hero{grid-template-columns:1fr;padding:1.2rem}.kv-about-hero img{height:230px}}
    @media(max-width:760px){.kv-brandbar{padding:.8rem 1rem}.kv-brand-name{font-size:1.28rem}.kv-hero{height:490px;border-radius:0 0 20px 20px}.kv-hero-copy{padding:1.5rem}.kv-section{padding:2.7rem 1.1rem}.kv-feature-card{min-height:unset}.kv-page-hero{padding:1.7rem 1.2rem}}
    </style>
    """,
    unsafe_allow_html=True,
)


def render_header(subtitle: str) -> None:
    st.markdown(
        f'<div class="kv-page-hero"><h1>🌿 Crop Health Screening</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


# =============================================================================
# File handling and knowledge-base utilities
# =============================================================================


def ensure_data_files() -> None:
    KB_FILE.parent.mkdir(parents=True, exist_ok=True)
    EVALUATION_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not KB_FILE.exists():
        raise FileNotFoundError(
            f"The curated knowledge file is missing: {KB_FILE}. Restore the supplied "
            "knowledge_base/agricultural_knowledge.json file."
        )
    if not EVALUATION_FILE.exists():
        with EVALUATION_FILE.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=EVALUATION_COLUMNS).writeheader()
    else:
        # Add new evaluation columns without discarding records from the previous app version.
        try:
            with EVALUATION_FILE.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                old_rows = list(reader)
                old_fields = reader.fieldnames or []
            if old_fields != EVALUATION_COLUMNS:
                with EVALUATION_FILE.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=EVALUATION_COLUMNS)
                    writer.writeheader()
                    for row in old_rows:
                        writer.writerow({col: row.get(col, "") for col in EVALUATION_COLUMNS})
        except Exception:
            # Preserve app availability; evaluation can be reset if the file is malformed.
            pass


def normalize_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()



def load_knowledge_entries() -> list[dict[str, str]]:
    """Load source-backed records without restricting crops/conditions to the starter taxonomy.

    Legacy entries with the field `disease` remain valid. For new records that
    field is interpreted as the condition name, irrespective of condition_type.
    """
    ensure_data_files()
    try:
        raw = json.loads(KB_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Knowledge-base JSON is invalid: {exc}") from exc
    if isinstance(raw, dict):
        raw = raw.get("entries", [])
    if not isinstance(raw, list):
        raise ValueError("Knowledge base must be a JSON list or contain an 'entries' list.")

    entries: list[dict[str, str]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Knowledge entry {index} must be a JSON object.")
        # Accept the clearer `condition` key in new files and the legacy `disease` key.
        condition = str(item.get("condition", item.get("disease", ""))).strip()
        cleaned = {key: str(item.get(key, "")).strip() for key in KB_FIELDS}
        cleaned["disease"] = condition
        cleaned["condition_type"] = (cleaned.get("condition_type") or "disease").lower()
        cleaned["region"] = cleaned.get("region") or "India"
        cleaned["verification_status"] = cleaned.get("verification_status") or "verified_source_record"
        missing = [key for key in REQUIRED_KB_FIELDS if not cleaned.get(key)]
        if missing:
            raise ValueError(f"Knowledge entry {index} is missing: {', '.join(missing)}")
        if cleaned["condition_type"] not in ALLOWED_KB_TYPES:
            raise ValueError(f"Knowledge entry {index} has unsupported condition_type '{cleaned['condition_type']}'.")
        if not cleaned["source_url"].startswith(("https://", "http://")):
            raise ValueError(f"Knowledge entry {index} must include a valid source_url for traceability.")
        if cleaned["verification_status"] not in {"verified_source_record", "expert_reviewed"}:
            raise ValueError(f"Knowledge entry {index} is not marked as a verified source record or expert reviewed.")
        key = (normalize_key(cleaned["crop"]), normalize_key(condition), cleaned["condition_type"], normalize_key(cleaned["region"]), normalize_key(cleaned.get("state", "")))
        if key in seen:
            raise ValueError(f"Duplicate knowledge record at entry {index}: {cleaned['crop']} — {condition} ({cleaned['condition_type']}, {cleaned['region']}).")
        seen.add(key)
        entries.append(cleaned)
    if not entries:
        raise ValueError("No curated agricultural knowledge entries were found.")
    return entries



def knowledge_text(entry: dict[str, str]) -> str:
    return "\n".join(
        [
            f"Crop: {entry['crop']}",
            f"Condition: {entry['disease']} ({entry.get('condition_type', 'disease')})",
            f"Symptoms: {entry['symptoms']}",
            f"Cause: {entry['cause']}",
            f"Organic / cultural management: {entry['organic_remedy']}",
            f"Chemical management: {entry['chemical_remedy']}",
            f"Source: {entry['source']}",
        ]
    )


def make_point_id(entry: dict[str, str]) -> str:
    identity = f"{normalize_key(entry['crop'])}|{normalize_key(entry['disease'])}|{entry.get('condition_type', 'disease')}|{normalize_key(entry.get('region', 'India'))}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"krishi-vision-rag:{identity}"))


def knowledge_fingerprint(entries: list[dict[str, str]]) -> str:
    serializable = [dict(sorted(entry.items())) for entry in sorted(entries, key=lambda x: (x["crop"], x["disease"]))]
    payload = json.dumps(
        {"embedding_model": EMBEDDING_MODEL_NAME, "vector_size": VECTOR_SIZE, "entries": serializable},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract_json_object(text: str) -> dict[str, Any]:
    candidate = (text or "").strip()
    candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
    candidate = re.sub(r"\s*```$", "", candidate)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        if not match:
            raise ValueError("The vision model did not return a readable JSON diagnosis.")
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("The vision model response was not a JSON object.")
    return data


def prepare_image(uploaded_file: Any) -> str:
    try:
        uploaded_file.seek(0)
        image = Image.open(uploaded_file)
        image.verify()
        uploaded_file.seek(0)
        image = Image.open(uploaded_file).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("The uploaded file is not a valid JPG or PNG image.") from exc
    except Exception as exc:
        raise ValueError("The uploaded image could not be opened.") from exc

    image.thumbnail((1600, 1600))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88, optimize=True)
    image_bytes = buffer.getvalue()
    if len(image_bytes) > 19 * 1024 * 1024:
        image.thumbnail((1200, 1200))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=78, optimize=True)
        image_bytes = buffer.getvalue()
    if len(image_bytes) > 19 * 1024 * 1024:
        raise ValueError("Image is too large after compression. Upload a smaller image.")
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


# =============================================================================
# Cached model / API clients
# =============================================================================


@st.cache_resource(show_spinner="Loading the local text embedding model (first run downloads it)...")
def get_embedding_model() -> TextEmbedding:
    return TextEmbedding(model_name=EMBEDDING_MODEL_NAME)


@st.cache_resource

def get_qdrant_client() -> QdrantClient:
    url = os.getenv("QDRANT_URL", "").strip()
    api_key = os.getenv("QDRANT_API_KEY", "").strip()
    if url:
        return QdrantClient(url=url, api_key=api_key or None, timeout=30)
    LOCAL_QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(LOCAL_QDRANT_PATH))


def get_qdrant_mode() -> str:
    return "Qdrant Cloud" if os.getenv("QDRANT_URL", "").strip() else "Local Qdrant (development)"


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured. Add your key to the .env file.")
    return Groq(api_key=api_key, timeout=90, max_retries=2)


def embed_documents(texts: list[str]) -> tuple[list[list[float]], float]:
    start = perf_counter()
    model = get_embedding_model()
    vectors = [vector.tolist() for vector in model.embed(texts)]
    return vectors, (perf_counter() - start) * 1000


def embed_query(text: str) -> tuple[list[float], float]:
    vectors, latency = embed_documents([text])
    return vectors[0], latency


# =============================================================================
# Qdrant collection creation, automatic indexing and retrieval
# =============================================================================


def ensure_qdrant_collection(client: QdrantClient) -> None:
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE),
        )
        return

    info = client.get_collection(COLLECTION_NAME)
    config = info.config.params.vectors
    vector_config = config.get("") or next(iter(config.values()), None) if isinstance(config, dict) else config
    existing_size = getattr(vector_config, "size", None)
    if existing_size is not None and existing_size != VECTOR_SIZE:
        raise RuntimeError(
            f"Qdrant collection '{COLLECTION_NAME}' has {existing_size}-dimension vectors; "
            f"the selected embedding model requires {VECTOR_SIZE}. Use a new collection name "
            "in .env rather than mixing embedding dimensions."
        )


def get_existing_collection_fingerprint(client: QdrantClient) -> tuple[int, str | None]:
    if not client.collection_exists(COLLECTION_NAME):
        return 0, None
    info = client.get_collection(COLLECTION_NAME)
    count = int(info.points_count or 0)
    if count == 0:
        return 0, None
    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=1,
        with_payload=True,
        with_vectors=False,
    )
    if not points:
        return count, None
    return count, str((points[0].payload or {}).get("kb_fingerprint", "")) or None


def delete_all_collection_points(client: QdrantClient) -> None:
    """Clear the app-managed collection before re-indexing changed curated records."""
    if not client.collection_exists(COLLECTION_NAME):
        return
    point_ids: list[Any] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=256,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        point_ids.extend(point.id for point in points)
        if offset is None:
            break
    if point_ids:
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.PointIdsList(points=point_ids),
            wait=True,
        )


def index_knowledge_base(entries: list[dict[str, str]], force: bool = False) -> dict[str, Any]:
    fingerprint = knowledge_fingerprint(entries)
    client = get_qdrant_client()
    ensure_qdrant_collection(client)
    current_count, current_fingerprint = get_existing_collection_fingerprint(client)

    if not force and current_count == len(entries) and current_fingerprint == fingerprint:
        return {"indexed": False, "count": current_count, "fingerprint": fingerprint}

    # The collection name is reserved for this app. Existing points are replaced to
    # prevent stale or duplicate records after the JSON knowledge file changes.
    delete_all_collection_points(client)
    documents = [knowledge_text(entry) for entry in entries]
    vectors, embedding_ms = embed_documents(documents)
    points = []
    for entry, vector in zip(entries, vectors):
        payload = {
            **entry,
            "document_text": knowledge_text(entry),
            "kb_fingerprint": fingerprint,
            "managed_by": APP_NAME,
            "crop_key": normalize_key(entry["crop"]),
            "disease_key": normalize_key(entry["disease"]),
            "condition_type": entry.get("condition_type", "disease"),
            "region": entry.get("region", "India"),
        }
        points.append(
            models.PointStruct(id=make_point_id(entry), vector=vector, payload=payload)
        )
    client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
    final_info = client.get_collection(COLLECTION_NAME)
    final_count = int(final_info.points_count or 0)
    if final_count != len(entries):
        raise RuntimeError(f"Qdrant indexed {final_count} points; expected {len(entries)}.")
    return {
        "indexed": True,
        "count": final_count,
        "fingerprint": fingerprint,
        "embedding_ms": embedding_ms,
    }


def retrieve_knowledge(
    query_text: str,
    crop: str,
    disease: str,
    top_k: int,
    condition_type: str | None = None,
    state: str | None = None,
) -> tuple[list[dict[str, Any]], float, float]:
    client = get_qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        raise RuntimeError("The Qdrant collection is not available. Check the setup status and try again.")

    query_vector, embedding_ms = embed_query(query_text)
    must_conditions = [
        models.FieldCondition(key="crop", match=models.MatchValue(value=crop)),
        models.FieldCondition(key="disease", match=models.MatchValue(value=disease)),
    ]
    if condition_type:
        must_conditions.append(models.FieldCondition(key="condition_type", match=models.MatchValue(value=condition_type)))
    exact_filter = models.Filter(
        must=must_conditions,
        should=([models.FieldCondition(
            key="state", match=models.MatchAny(any=[state, "All India", ""])
        )] if state and state != "All India" else None),
    )
    search_start = perf_counter()
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=exact_filter,
        limit=top_k,
        with_payload=True,
    )
    search_ms = (perf_counter() - search_start) * 1000

    results: list[dict[str, Any]] = []
    for rank, point in enumerate(response.points, start=1):
        payload = point.payload or {}
        results.append(
            {
                "reference": f"K{rank}",
                "score": float(point.score) if point.score is not None else None,
                **{key: str(payload.get(key, "")) for key in KB_FIELDS},
            }
        )
    # Require an exact crop-and-disease match: never pass another disease's
    # treatment record to the generation model as a fallback.
    results = [item for item in results if item["crop"] == crop and item["disease"] == disease]
    return results, embedding_ms, search_ms


def semantic_search_knowledge(query_text: str, top_k: int = 8) -> tuple[list[dict[str, Any]], float, float]:
    """Search all indexed knowledge records by semantic similarity."""
    query_text = (query_text or "").strip()
    if not query_text:
        return [], 0.0, 0.0
    client = get_qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        raise RuntimeError("The Qdrant knowledge collection is not initialized.")
    query_vector, embedding_ms = embed_query(query_text)
    started = perf_counter()
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=max(1, min(int(top_k), 20)),
        with_payload=True,
    )
    search_ms = (perf_counter() - started) * 1000
    results = []
    for rank, point in enumerate(response.points, start=1):
        payload = point.payload or {}
        results.append({
            "reference": f"S{rank}",
            "score": float(point.score) if point.score is not None else None,
            **{key: str(payload.get(key, "")) for key in KB_FIELDS},
        })
    return results, embedding_ms, search_ms


def get_collection_count() -> int:
    client = get_qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        return 0
    return int(client.get_collection(COLLECTION_NAME).points_count or 0)


# =============================================================================
# Diagnosis normalization and Groq inference
# =============================================================================



def phrase_matches(text: str, phrase: str) -> bool:
    """Check whether a normalized phrase occurs as complete words."""
    text_key = normalize_key(text)
    phrase_key = normalize_key(phrase)

    if not text_key or not phrase_key:
        return False

    return (
        text_key == phrase_key
        or f" {phrase_key} " in f" {text_key} "
    )


def normalize_crop(value: str) -> str | None:
    key = normalize_key(value)

    for crop in TAXONOMY.get("crops", []):
        names = [
            crop.get("name", ""),
            crop.get("scientific_name", ""),
            *crop.get("aliases", []),
        ]

        for name in names:
            if normalize_key(name) == key:
                return crop["name"]

    return None


def normalize_condition(value: str, crop: str) -> str | None:
    key = normalize_key(value)

    for crop_info in TAXONOMY.get("crops", []):
        if normalize_key(crop_info["name"]) != normalize_key(crop):
            continue

        for condition in crop_info.get("conditions", []):
            names = [
                condition.get("name", ""),
                *condition.get("aliases", []),
            ]

            for name in names:
                if normalize_key(name) == key:
                    return condition["name"]

    return None



def get_condition_metadata(crop: str, condition_name: str) -> dict[str, Any] | None:
    """Return the taxonomy entry for a condition using its canonical name."""
    for crop_info in TAXONOMY.get("crops", []):
        if normalize_key(crop_info.get("name", "")) != normalize_key(crop):
            continue
        for condition in crop_info.get("conditions", []):
            if normalize_key(condition.get("name", "")) == normalize_key(condition_name):
                return condition
    return None



def run_vision_diagnosis(image_data_url: str) -> tuple[dict[str, Any], float]:
    """Identify a likely crop and condition, including names outside the local taxonomy."""
    client = get_groq_client()
    taxonomy_hint = json.dumps(TAXONOMY, ensure_ascii=False)
    prompt = f"""
You are an open-world agricultural crop-health screening assistant. The uploaded image may
show ANY cultivated crop, fruit tree, vegetable, cereal, pulse, oilseed, plantation crop,
ornamental plant or other plant, and ANY disease, pest, nutrient deficiency or abiotic stress.
The local taxonomy below is only a reference for familiar names; it is NOT a whitelist:
{taxonomy_hint}

Inspect the visible plant morphology and lesion/pest/stress patterns. Return exactly one JSON
object with keys:
{{
  "crop": "Common crop name, or Unknown",
  "condition": "Most likely named condition, Healthy, or Uncertain",
  "condition_type": "disease, pest, nutrient_deficiency, abiotic_disorder, healthy, or unknown",
  "symptoms": "Only visible evidence; do not infer invisible symptoms",
  "confidence_note": "Explain visual clues, plausible alternatives and uncertainty"
}}
Rules:
- Do NOT restrict crop or condition names to the supplied taxonomy. Use a well-known name if supported.
- Never force a tomato/maize/potato label when another crop is more likely.
- Use Unknown for crop if the plant cannot be identified reliably.
- Use Uncertain/unknown if the image does not support a reliable condition identification.
- Distinguish disease, pest damage, nutrient deficiency and abiotic stress where possible.
- Do not invent confidence percentages, laboratory results, or a confirmed diagnosis.
- Do not give treatments, pesticide names, doses or recommendations in this vision step.
- If the image is not a plant/crop image, return Unknown / Uncertain / unknown.
""".strip()
    start = perf_counter()
    completion = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ]}],
        temperature=0.1,
        max_completion_tokens=850,
        response_format={"type": "json_object"},
    )
    latency_ms = (perf_counter() - start) * 1000
    raw = extract_json_object(completion.choices[0].message.content or "{}")

    crop_raw = str(raw.get("crop", "Unknown")).strip()
    crop = normalize_crop(crop_raw) or (crop_raw if crop_raw.casefold() not in {"", "unknown", "uncertain"} else "Unknown")
    condition_raw = str(raw.get("condition", "Uncertain")).strip()
    condition_type = str(raw.get("condition_type", "unknown")).strip().lower()
    allowed_types = {"disease", "pest", "nutrient_deficiency", "abiotic_disorder", "healthy", "unknown"}
    if condition_type not in allowed_types:
        condition_type = "unknown"

    condition_metadata = None
    if condition_raw.casefold() == "healthy":
        condition, condition_type = "Healthy", "healthy"
    elif condition_raw.casefold() in {"", "uncertain", "unknown", "unable to identify"}:
        condition, condition_type = "Uncertain / unable to identify", "unknown"
    else:
        condition = normalize_condition(condition_raw, crop) or condition_raw
        condition_metadata = get_condition_metadata(crop, condition)
        if condition_metadata:
            condition_type = str(condition_metadata.get("type", condition_type))

    has_taxonomy_match = bool(condition_metadata)
    is_baseline_class = bool(
        condition_metadata and condition_type == "disease"
        and condition_metadata.get("baseline_supported") is True
    )
    normalized = {
        "crop": crop,
        "disease": condition,
        "condition": condition,
        "condition_type": condition_type,
        "symptoms": str(raw.get("symptoms", "Not provided")).strip() or "Not provided",
        "confidence_note": str(raw.get("confidence_note", "Preliminary visual screening; expert confirmation may be needed.")).strip(),
        "has_taxonomy_match": has_taxonomy_match,
        "is_baseline_class": is_baseline_class,
        "in_scope": is_baseline_class,
        "open_world_prediction": crop != "Unknown" and condition_type != "unknown",
    }
    return normalized, latency_ms



def generate_advisory(
    diagnosis: dict[str, Any], retrieved: list[dict[str, Any]], language: str = "English"
) -> tuple[str, float]:
    client = get_groq_client()
    source_context = []
    for item in retrieved:
        source_context.append(
            f"[{item['reference']}]\n"
            f"Crop: {item['crop']}\nCondition: {item['disease']} ({item.get('condition_type', 'disease')})\n"
            f"Symptoms: {item['symptoms']}\nCause: {item['cause']}\n"
            f"Organic / cultural management: {item['organic_remedy']}\n"
            f"Chemical management: {item['chemical_remedy']}\n"
            f"Source: {item['source']}\nSource URL: {item.get('source_url', '')}"
        )

    prompt = f"""
You are an agricultural information assistant. Prepare a careful, evidence-grounded advisory.
The image model prediction is preliminary, not an expert-confirmed diagnosis.

IMAGE ANALYSIS
Crop: {diagnosis.get('crop', 'Unknown')}
Predicted condition: {diagnosis.get('condition', diagnosis.get('disease', 'Uncertain'))} ({diagnosis.get('condition_type', 'unknown')})
Visible symptoms: {diagnosis.get('symptoms', 'Not provided')}
Uncertainty: {diagnosis.get('confidence_note', 'Not provided')}

RETRIEVED KNOWLEDGE
{chr(10).join(source_context) if source_context else 'No matching knowledge was retrieved.'}

Strict instructions:
1. Use only facts supported by the retrieved knowledge. Do not add treatments from your own memory.
2. Only use retrieved entries that match BOTH the predicted crop and predicted condition/type. If none match, say the knowledge base has no matching entry and do not provide a remedy.
3. Present organic/cultural management and chemical management separately.
4. Do not invent pesticide names, doses, concentration, spray interval, pre-harvest interval, or protective instructions.
5. When the source says to verify a product label or consult a local expert, preserve that caution.
6. Cite claims using the supplied reference label such as [K1]. Do not invent references.
7. Explain that chemical products must be currently registered and labelled for the crop and disease in the user's location.
8. End by advising verification with a KVK, state agricultural university, or qualified local agricultural officer.
9. Write the complete advisory in {language}. Keep scientific names, source names, URLs and [K#] citations unchanged.

Use clear headings equivalent to: Preliminary Identification, Symptoms and Cause, Organic / Cultural Management,
Chemical Management, Sources, Important Caution.
""".strip()

    start = perf_counter()
    completion = client.chat.completions.create(
        model=TEXT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_completion_tokens=1600,
    )
    latency_ms = (perf_counter() - start) * 1000
    return completion.choices[0].message.content or "No advisory was generated.", latency_ms


def generate_general_advisory(diagnosis: dict[str, Any], language: str = "English") -> tuple[str, float]:
    """Give cautious general next-steps for an open-world result without pretending it is source-verified."""
    client = get_groq_client()
    prompt = f"""
You are a cautious agricultural information assistant. The vision result is preliminary.
No exact verified local knowledge-base record was found for this crop-condition pair.

Crop: {diagnosis.get('crop', 'Unknown')}
Possible condition: {diagnosis.get('condition', 'Uncertain')}
Category: {diagnosis.get('condition_type', 'unknown')}
Visible evidence: {diagnosis.get('symptoms', 'Not provided')}
Uncertainty: {diagnosis.get('confidence_note', 'Not provided')}

Write in {language}, using simple farmer-friendly language. Clearly state that this is NOT a
verified diagnosis and that the local agricultural knowledge base has no exact matching record.
You may provide only low-risk general steps: isolate/mark affected plants if practical,
avoid handling wet foliage, clean tools, photograph both leaf surfaces and the whole plant,
record crop variety/location/recent weather/inputs, monitor spread, and seek confirmation
from a local agricultural extension officer or plant clinic.
Do NOT prescribe or name pesticides/fungicides, doses, mixtures, spray schedules, or cures.
Do NOT invent citations, sources, local registrations, or disease-specific treatments.
If crop or condition is Uncertain, say so and request clearer photos of the whole plant and
both sides of affected leaves. End with a recommendation for expert confirmation.
Use headings for Preliminary identification, What to observe, Safe immediate steps, and Caution.
""".strip()
    start = perf_counter()
    completion = client.chat.completions.create(
        model=TEXT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_completion_tokens=1200,
    )
    return completion.choices[0].message.content or "No advisory was generated.", (perf_counter() - start) * 1000


# =============================================================================
# Evaluation and display helpers
# =============================================================================


def append_evaluation(record: dict[str, Any]) -> None:
    ensure_data_files()
    row = {column: record.get(column, "") for column in EVALUATION_COLUMNS}
    with EVALUATION_FILE.open("a", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=EVALUATION_COLUMNS).writerow(row)


def read_evaluations() -> pd.DataFrame:
    ensure_data_files()
    try:
        return pd.read_csv(EVALUATION_FILE)
    except Exception:
        return pd.DataFrame(columns=EVALUATION_COLUMNS)


def show_sources(items: list[dict[str, Any]]) -> None:
    seen: set[tuple[str, str]] = set()
    for item in items:
        source = item.get("source", "Agricultural source")
        url = item.get("source_url", "")
        key = (source, url)
        if key in seen:
            continue
        seen.add(key)
        if url.startswith("https://"):
            st.markdown(f"- [{source}]({url})")
        else:
            st.markdown(f"- {source}")
        extra = item.get("additional_source_url", "")
        if extra.startswith("https://"):
            st.markdown(f"  - [Additional source]({extra})")


def source_reference_text(items: list[dict[str, Any]]) -> str:
    refs = []
    for item in items:
        label = item.get("source", "")
        url = item.get("source_url", "")
        refs.append(f"{label} ({url})" if url else label)
    return " | ".join(sorted(set(value for value in refs if value)))


# =============================================================================
# Automatic first-run knowledge loading and Qdrant indexing
# =============================================================================


def startup_knowledge_sync() -> tuple[str, int, str | None]:
    """Load the supplied JSON and automatically create/index its Qdrant vectors."""
    entries = load_knowledge_entries()
    fingerprint = knowledge_fingerprint(entries)

    if st.session_state.get("kb_synced_fingerprint") == fingerprint:
        return "Already indexed for this app session", len(entries), None

    with st.spinner("Preparing the agricultural knowledge base and checking Qdrant index..."):
        result = index_knowledge_base(entries, force=False)

    st.session_state["kb_synced_fingerprint"] = fingerprint
    if result["indexed"]:
        return "Knowledge base automatically indexed in Qdrant", result["count"], None
    return "Knowledge base already up to date in Qdrant", result["count"], None


# =============================================================================
# Startup: load and index before the user runs diagnosis
# =============================================================================

ensure_data_files()
try:
    KB_STATUS, KB_COUNT, KB_ERROR = startup_knowledge_sync()
except Exception as exc:
    KB_STATUS, KB_COUNT, KB_ERROR = "Knowledge-base initialization failed", 0, str(exc)

# =============================================================================
# =============================================================================
# Local account authentication (SQLite + email OTP)
# =============================================================================
AUTH_DB = ROOT / "data" / "users.sqlite3"

def _auth_db():
    AUTH_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(AUTH_DB)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS users ("
        "email TEXT PRIMARY KEY, name TEXT NOT NULL, password_hash TEXT NOT NULL, "
        "verified INTEGER NOT NULL DEFAULT 0, otp_hash TEXT, otp_expiry TEXT, "
        "created_at TEXT NOT NULL, otp_sent_at TEXT, otp_attempts INTEGER NOT NULL DEFAULT 0)"
    )
    # Migrate databases created by earlier project versions.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
    if "otp_sent_at" not in columns:
        conn.execute("ALTER TABLE users ADD COLUMN otp_sent_at TEXT")
    if "otp_attempts" not in columns:
        conn.execute("ALTER TABLE users ADD COLUMN otp_attempts INTEGER NOT NULL DEFAULT 0")
    conn.commit()
    return conn

def _password_hash(password: str, salt: bytes | None = None) -> str:
    import hashlib
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 240000)
    return salt.hex() + ":" + digest.hex()

def _password_ok(password: str, stored: str) -> bool:
    import hmac
    try:
        salt_hex, digest_hex = stored.split(":", 1)
        return hmac.compare_digest(_password_hash(password, bytes.fromhex(salt_hex)).split(":", 1)[1], digest_hex)
    except Exception:
        return False

def _save_google_credentials(credentials: GoogleCredentials) -> None:
    GOOGLE_OAUTH_TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    GOOGLE_OAUTH_TOKEN_FILE.write_text(credentials.to_json(), encoding="utf-8")


def _load_google_credentials() -> GoogleCredentials | None:
    """Load and refresh the local Gmail API OAuth token, if one exists."""
    if not GOOGLE_OAUTH_TOKEN_FILE.exists():
        return None
    try:
        credentials = GoogleCredentials.from_authorized_user_file(
            str(GOOGLE_OAUTH_TOKEN_FILE), GMAIL_SEND_SCOPE
        )
        if credentials.expired and credentials.refresh_token:
            credentials.refresh(GoogleAuthRequest())
            _save_google_credentials(credentials)
        if not credentials.valid:
            return None
        return credentials
    except Exception:
        return None


def _gmail_service():
    credentials = _load_google_credentials()
    if credentials is None:
        raise RuntimeError(
            "Gmail is not connected. Open Sign Up or Contact and select "
            "'Connect Gmail with Google' before sending email."
        )
    return google_build("gmail", "v1", credentials=credentials, cache_discovery=False)


def _gmail_sender_email() -> str:
    """Return the configured sender address without requesting Gmail profile access.

    The app intentionally requests only the gmail.send OAuth scope. Calling
    users.getProfile() would require a broader Gmail read scope, which is not
    needed to send OTPs or contact-form messages. Configure this address to
    match the Gmail account that completes OAuth authorization.
    """
    address = os.getenv("GMAIL_SENDER_EMAIL", "").strip().lower()
    if not address or not is_valid_email(address):
        raise RuntimeError(
            "Set GMAIL_SENDER_EMAIL in your .env to the same Gmail account "
            "you authorize with Google OAuth."
        )
    return address


def _authorize_gmail_api() -> str:
    """Run the local desktop OAuth flow and save a refreshable Gmail API token."""
    if not GOOGLE_OAUTH_CLIENT_FILE.is_file():
        raise RuntimeError(
            f"OAuth client file not found: {GOOGLE_OAUTH_CLIENT_FILE.name}. "
            "Download a Desktop app OAuth client JSON from Google Cloud and "
            "place it beside app.py."
        )
    flow = InstalledAppFlow.from_client_secrets_file(
        str(GOOGLE_OAUTH_CLIENT_FILE), scopes=GMAIL_SEND_SCOPE
    )
    credentials = flow.run_local_server(
        host="localhost",
        port=0,
        open_browser=True,
        authorization_prompt_message="Open this URL to connect Gmail: {url}",
        success_message="Gmail is connected to Krishi-Vision. You can close this browser tab.",
        access_type="offline",
        prompt="consent",
    )
    _save_google_credentials(credentials)
    return _gmail_sender_email()


def _gmail_is_connected() -> tuple[bool, str]:
    try:
        if _load_google_credentials() is None:
            return False, ""
        return True, _gmail_sender_email()
    except Exception:
        return False, ""


def _gmail_send_message(message: EmailMessage) -> None:
    """Send an RFC 2822 email through the authenticated Gmail API."""
    raw_message = urlsafe_base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")
    _gmail_service().users().messages().send(
        userId="me", body={"raw": raw_message}
    ).execute()


def _send_verification_email(email: str, code: str) -> bool:
    """Send a registration OTP through Gmail API OAuth 2.0."""
    sender = _gmail_sender_email()
    message = EmailMessage()
    message["Subject"] = "Your Krishi-Vision email verification code"
    message["From"] = sender
    message["To"] = email
    message.set_content(
        f"Hello,\n\nYour Krishi-Vision verification code is: {code}\n\n"
        "This code expires in 10 minutes. If you did not request this, you can ignore this email.\n\n"
        "— Krishi-Vision Team"
    )
    _gmail_send_message(message)
    return True


def _send_contact_enquiry(name: str, email: str, subject: str, message: str) -> tuple[bool, str]:
    """Deliver a contact form enquiry through the authorized Gmail API account."""
    recipient = os.getenv("PROJECT_CONTACT_EMAIL", "").strip()
    if not recipient or not is_valid_email(recipient):
        return False, "Contact delivery is not configured. Set a valid PROJECT_CONTACT_EMAIL in .env."
    try:
        sender = _gmail_sender_email()
        email_message = EmailMessage()
        email_message["Subject"] = f"Krishi-Vision enquiry: {subject.strip() or 'Website contact'}"
        email_message["From"] = sender
        email_message["To"] = recipient
        email_message["Reply-To"] = email.strip()
        email_message.set_content(
            f"New enquiry from the Krishi-Vision website\n\nName: {name.strip()}\n"
            f"Email: {email.strip()}\nSubject: {subject.strip()}\n\nMessage:\n{message.strip()}"
        )
        _gmail_send_message(email_message)
        return True, "Your enquiry has been sent successfully."
    except Exception as exc:
        return False, f"We could not send your enquiry through Gmail API. Details: {type(exc).__name__}: {exc}"


def _render_gmail_connection(key_suffix: str) -> None:
    """Show local Gmail OAuth connection status and authorization control."""
    connected, address = _gmail_is_connected()
    if connected:
        st.success(f"Gmail connected: {address}")
        if st.button("Disconnect Gmail", key=f"gmail_disconnect_{key_suffix}"):
            try:
                GOOGLE_OAUTH_TOKEN_FILE.unlink(missing_ok=True)
            finally:
                st.session_state.pop("kv_gmail_connected", None)
                st.rerun()
    else:
        st.info(
            "Connect the Gmail account that will send verification codes. "
            "Google will open a sign-in and consent page in your browser."
        )
        if st.button("Connect Gmail with Google", type="primary", key=f"gmail_connect_{key_suffix}"):
            try:
                with st.spinner("Waiting for Google authorization..."):
                    address = _authorize_gmail_api()
                st.session_state["kv_gmail_connected"] = address
                st.success(f"Gmail connected successfully: {address}")
                st.rerun()
            except Exception as exc:
                st.error(f"Gmail connection failed: {type(exc).__name__}: {exc}")


def _register_account(name: str, email: str, password: str) -> tuple[bool, str]:
    """Create a pending account only after Gmail API accepts the verification email."""
    email = email.strip().lower()
    name = name.strip()
    if not name or not is_valid_email(email):
        return False, "Enter your name and a valid email address."
    if len(password) < 8:
        return False, "Use a password with at least 8 characters."

    conn = _auth_db()
    try:
        existing = conn.execute(
            "SELECT verified, otp_sent_at FROM users WHERE email=?", (email,)
        ).fetchone()
        if existing and existing[0]:
            return False, "An account with this email already exists. Please log in."
        if existing and existing[1]:
            last_sent = datetime.fromisoformat(existing[1])
            if datetime.now(timezone.utc) - last_sent < timedelta(seconds=60):
                return False, "A verification email was recently requested. Please wait one minute before trying again."

        # Do not create/update a pending account unless Gmail API accepts the OTP email.
        code = f"{secrets.randbelow(1000000):06d}"
        try:
            _send_verification_email(email, code)
        except Exception as exc:
            st.session_state.pop("kv_pending_email", None)
            safe_detail = f"{type(exc).__name__}: {exc}"
            return False, (
                "Verification email could not be sent. No account was created. "
                "Connect Gmail with Google OAuth and check the OAuth setup. "
                f"Technical detail: {safe_detail}"
            )

        import hashlib
        conn.execute(
            "INSERT INTO users(email,name,password_hash,verified,otp_hash,otp_expiry,created_at,otp_sent_at,otp_attempts) "
            "VALUES(?,?,?,?,?,?,?,?,0) "
            "ON CONFLICT(email) DO UPDATE SET name=excluded.name,"
            "password_hash=excluded.password_hash,verified=0,"
            "otp_hash=excluded.otp_hash,otp_expiry=excluded.otp_expiry,"
            "otp_sent_at=excluded.otp_sent_at,otp_attempts=0",
            (
                email, name, _password_hash(password), 0,
                hashlib.sha256(code.encode()).hexdigest(),
                (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat(),
                datetime.now(timezone.utc).isoformat(),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
        st.session_state["kv_pending_email"] = email
        return True, "Verification code sent to your email. Check your inbox and spam folder."
    except Exception as exc:
        return False, f"Could not create the pending account: {exc}"
    finally:
        conn.close()


def _resend_verification_email(email: str) -> tuple[bool, str]:
    """Generate and send a fresh OTP for an existing unverified registration."""
    email = email.strip().lower()
    conn = _auth_db()
    try:
        row = conn.execute(
            "SELECT verified, otp_sent_at FROM users WHERE email=?", (email,)
        ).fetchone()
        if not row:
            return False, "No pending registration was found. Please sign up again."
        if row[0]:
            return False, "This email is already verified. Please log in."
        if row[1]:
            last_sent = datetime.fromisoformat(row[1])
            if datetime.now(timezone.utc) - last_sent < timedelta(seconds=60):
                return False, "Please wait one minute before requesting another verification code."

        code = f"{secrets.randbelow(1000000):06d}"
        try:
            _send_verification_email(email, code)
        except Exception as exc:
            safe_detail = f"{type(exc).__name__}: {exc}"
            return False, f"Could not resend the verification email. Check the Gmail OAuth connection. Technical detail: {safe_detail}"

        import hashlib
        conn.execute(
            "UPDATE users SET otp_hash=?, otp_expiry=?, otp_sent_at=?, otp_attempts=0 "
            "WHERE email=? AND verified=0",
            (
                hashlib.sha256(code.encode()).hexdigest(),
                (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat(),
                datetime.now(timezone.utc).isoformat(),
                email,
            ),
        )
        conn.commit()
        st.session_state["kv_pending_email"] = email
        return True, "A new verification code has been sent. Check your inbox and spam folder."
    finally:
        conn.close()

def _verify_account(email: str, code: str) -> tuple[bool, str]:
    import hashlib
    conn = _auth_db()
    try:
        row = conn.execute(
            "SELECT otp_hash,otp_expiry,otp_attempts FROM users WHERE email=? AND verified=0",
            (email.strip().lower(),),
        ).fetchone()
        if not row:
            return False, "No pending registration was found. Please sign up again."
        if int(row[2] or 0) >= 5:
            return False, "Too many incorrect attempts. Request a new verification code after the cooldown."
        if not row[1] or datetime.now(timezone.utc) > datetime.fromisoformat(row[1]):
            return False, "The code has expired. Request a new verification code."
        if not secrets.compare_digest(row[0] or "", hashlib.sha256(code.strip().encode()).hexdigest()):
            conn.execute(
                "UPDATE users SET otp_attempts=otp_attempts+1 WHERE email=? AND verified=0",
                (email.strip().lower(),),
            )
            conn.commit()
            return False, "Incorrect verification code. Please try again."
        conn.execute(
            "UPDATE users SET verified=1,otp_hash=NULL,otp_expiry=NULL,otp_attempts=0 "
            "WHERE email=?",
            (email.strip().lower(),),
        ); conn.commit()
        user = conn.execute("SELECT name,email FROM users WHERE email=?", (email.strip().lower(),)).fetchone()
        st.session_state["kv_user"] = {"name": user[0], "email": user[1]}
        st.session_state["kv_redirect"] = "Dashboard"
        st.session_state.pop("kv_pending_email", None)
        return True, "Email verified. Your account is ready."
    finally:
        conn.close()

def _login_account(email: str, password: str) -> tuple[bool, str]:
    conn = _auth_db()
    try:
        row = conn.execute("SELECT name,password_hash,verified FROM users WHERE email=?", (email.strip().lower(),)).fetchone()
        if not row or not _password_ok(password, row[1]):
            return False, "Email or password is incorrect."
        if not row[2]:
            st.session_state["kv_pending_email"] = email.strip().lower()
            return False, "Please verify your email before logging in."
        st.session_state["kv_user"] = {"name": row[0], "email": email.strip().lower()}
        st.session_state["kv_redirect"] = "Dashboard"
        return True, "Welcome back!"
    finally:
        conn.close()

def _update_profile(email: str, new_name: str) -> tuple[bool, str]:
    new_name = new_name.strip()
    if not new_name:
        return False, "Name cannot be empty."
    conn = _auth_db()
    try:
        conn.execute("UPDATE users SET name=? WHERE email=? AND verified=1", (new_name, email.strip().lower()))
        conn.commit()
        if conn.total_changes == 0:
            return False, "The account could not be updated."
        st.session_state["kv_user"] = {"name": new_name, "email": email.strip().lower()}
        return True, "Profile updated successfully."
    finally:
        conn.close()


def _change_password(email: str, current_password: str, new_password: str) -> tuple[bool, str]:
    if len(new_password) < 8:
        return False, "Use a new password with at least 8 characters."
    conn = _auth_db()
    try:
        row = conn.execute(
            "SELECT password_hash FROM users WHERE email=? AND verified=1",
            (email.strip().lower(),),
        ).fetchone()
        if not row or not _password_ok(current_password, row[0]):
            return False, "Your current password is incorrect."
        conn.execute(
            "UPDATE users SET password_hash=? WHERE email=?",
            (_password_hash(new_password), email.strip().lower()),
        )
        conn.commit()
        return True, "Password changed successfully."
    finally:
        conn.close()


# =============================================================================
# Portal navigation
# =============================================================================

user = st.session_state.get("kv_user")
st.markdown(
    """
    <div class="kv-brandbar"><div class="kv-brand-left"><div class="kv-emblem"><svg viewBox="0 0 64 64" width="46" height="46" aria-label="Krishi-Vision leaf logo"><path d="M10 48C10 23 27 8 55 8C55 34 40 54 17 54" fill="#2d8a45"/><path d="M13 52C25 37 35 27 51 15" fill="none" stroke="#e7b34c" stroke-width="4" stroke-linecap="round"/><path d="M29 35C26 25 19 21 13 21C13 31 19 38 29 39" fill="#8dbb45"/><path d="M29 35C36 25 44 25 50 27C46 37 38 42 29 40" fill="#b6d66c"/></svg></div><div><div class="kv-brand-name">Krishi-Vision</div><div class="kv-brand-tag"> AI Advisory for Smart Agriculture</div></div></div><div class="kv-brand-right">🌾 Krishi-Vision</div></div>
    """, unsafe_allow_html=True)
# Site-wide search is intentionally retained as a first-class entry point.
# It searches the curated local agricultural knowledge records (not the open web).
search_col, search_button_col, _search_spacer = st.columns([5.4, 1.0, 3.0])
with search_col:
    header_query = st.text_input(
        "Search crops, diseases and symptoms",
        key="kv_header_search",
        label_visibility="collapsed",
        placeholder="Search crops, diseases, symptoms and agricultural knowledge...",
    )
with search_button_col:
    if st.button("Search", key="kv_header_search_btn", type="primary", use_container_width=True):
        st.session_state["kv_search_query"] = header_query.strip()
        st.session_state["kv_redirect"] = "Search"
        st.rerun()

def _on_navigation_change() -> None:
    """Persist a user-selected navigation page to the URL for browser history."""
    selected = st.session_state.get("kv_top_nav")
    if selected:
        try:
            st.query_params["page"] = selected
        except Exception:
            pass


# SPA-style in-app navigation. Streamlit reruns the Python script internally, but
# page state and query parameters preserve the current view and support browser history.
nav_options = get_navigation_options(bool(user))
try:
    query_page = st.query_params.get("page")
except Exception:
    query_page = None
redirect_target = st.session_state.pop("kv_redirect", None)
resolved_page = resolve_navigation_page(
    query_page, redirect_target, nav_options,
    st.session_state.get("kv_top_nav"), bool(user),
)
if st.session_state.get("kv_top_nav") != resolved_page:
    st.session_state["kv_top_nav"] = resolved_page

header_left, header_right = st.columns([7, 2], vertical_alignment="center")
with header_left:
    st.markdown('<div class="kv-nav-wrap">', unsafe_allow_html=True)
    page = st.radio(
        "Main navigation", nav_options, horizontal=True,
        label_visibility="collapsed", key="kv_top_nav",
        on_change=_on_navigation_change,
    )
    st.markdown('</div>', unsafe_allow_html=True)
with header_right:
    profile_col, language_col = st.columns([1.15, 1])
    with profile_col:
        if user:
            with st.popover("👤 Profile", use_container_width=True):
                st.markdown(f"**{user['name']}**")
                st.caption(user['email'])
                st.caption("Krishi-Vision account")
                with st.form("kv_profile_edit_form"):
                    edited_name = st.text_input("Display name", value=user["name"])
                    save_profile = st.form_submit_button("Save profile", use_container_width=True)
                if save_profile:
                    ok, message = _update_profile(user["email"], edited_name)
                    (st.success if ok else st.error)(message)
                with st.expander("Change password"):
                    with st.form("kv_change_password_form"):
                        current_password = st.text_input("Current password", type="password")
                        new_password = st.text_input("New password", type="password")
                        confirm_new_password = st.text_input("Confirm new password", type="password")
                        change_password = st.form_submit_button("Update password", use_container_width=True)
                    if change_password:
                        if new_password != confirm_new_password:
                            st.error("New passwords do not match.")
                        else:
                            ok, message = _change_password(user["email"], current_password, new_password)
                            (st.success if ok else st.error)(message)
                if st.button("Log out", key="kv_profile_logout", use_container_width=True):
                    st.session_state.pop("kv_user", None)
                    st.session_state["kv_redirect"] = "Home"
                    st.rerun()
        else:
            if st.button("👤 Log in", key="kv_profile_login", use_container_width=True):
                st.session_state["kv_redirect"] = "Login"
                st.rerun()
    with language_col:
        st.selectbox("Language", ["English", "हिन्दी"], key="kv_language", label_visibility="collapsed")

# Keep the selected page in the URL so Back/Forward can restore the prior page.
try:
    if st.query_params.get("page") != page:
        st.query_params["page"] = page
except Exception:
    pass

# =============================================================================
# Public portal pages
# =============================================================================

def portal_heading(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="kv-heading">{title}</div><div class="kv-underline"></div>'
        + (f'<p style="text-align:center;color:#68786e;margin-top:-1rem">{subtitle}</p>' if subtitle else ""),
        unsafe_allow_html=True,
    )


def _local_image_data_uri(filename: str) -> str:
    """Return a local project image as an embeddable data URI for HTML cards."""
    image_path = ROOT / "assets" / filename
    if not image_path.is_file():
        return ""
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


if page == "Login":
    portal_heading("Welcome Back", "Log in to access your personal crop-health workspace")
    _, mid, _ = st.columns([1, 1.15, 1])
    with mid:
        with st.container(border=True):
            with st.form("kv_login_form"):
                email = st.text_input("Email address", placeholder="you@example.com")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                submitted = st.form_submit_button("Log In", type="primary", use_container_width=True)
            if submitted:
                ok, msg = _login_account(email, password)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.rerun()
            if st.session_state.get("kv_pending_email"):
                st.info(f"Registration for {st.session_state['kv_pending_email']} is awaiting email verification. Open Sign Up to enter the code.")
            st.markdown("**New to Krishi-Vision?**")
            if st.button("Create a new account / Sign Up", key="login_to_signup", use_container_width=True):
                st.session_state["kv_redirect"] = "Sign Up"
                st.rerun()

elif page == "Sign Up":
    portal_heading("Create Your Krishi-Vision Account", "Register to access your personal crop-health workspace")
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        st.markdown("#### Email verification setup")
        _render_gmail_connection("signup")
        with st.container(border=True):
            if st.session_state.get("kv_pending_email"):
                pending = st.session_state["kv_pending_email"]
                st.info(f"Verification for: {pending}")
                st.caption("A verification code was sent to this email address. Check your inbox and spam folder.")
                with st.form("kv_verify_form"):
                    code = st.text_input("Enter the 6-digit verification code", max_chars=6, placeholder="000000")
                    verify = st.form_submit_button("Verify email and create account", type="primary", use_container_width=True)
                if verify:
                    ok, msg = _verify_account(pending, code)
                    (st.success if ok else st.error)(msg)
                    if ok:
                        st.rerun()
                resend_col, restart_col = st.columns(2)
                with resend_col:
                    if st.button("Resend verification code", key="kv_resend_otp", use_container_width=True):
                        ok, msg = _resend_verification_email(pending)
                        (st.success if ok else st.error)(msg)
                with restart_col:
                    if st.button("Use a different email / Start again", key="kv_restart_signup", use_container_width=True):
                        st.session_state.pop("kv_pending_email", None)
                        st.rerun()
            else:
                with st.form("kv_signup_form"):
                    name = st.text_input("Full name", placeholder="Your name")
                    email = st.text_input("Email address", placeholder="you@example.com")
                    password = st.text_input("Create password", type="password", help="At least 8 characters")
                    confirm = st.text_input("Confirm password", type="password")
                    submitted = st.form_submit_button("Create account", type="primary", use_container_width=True)
                if submitted:
                    if password != confirm:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = _register_account(name, email, password)
                        (st.success if ok else st.error)(msg)
                        if ok:
                            st.rerun()
            st.markdown("Already have an account?")
            if st.button("Back to Log In", key="signup_to_login", use_container_width=True):
                st.session_state["kv_redirect"] = "Login"
                st.rerun()

elif page == "Dashboard":
    if not user:
        st.session_state["kv_redirect"] = "Login"; st.rerun()
    portal_heading(f"Welcome, {user['name']}", "Your Krishi-Vision farmer workspace")
    st.markdown('<div class="kv-auth-banner"><h2 style="color:white;margin:0">Your crops. Your insights. Your workspace.</h2><p style="margin:.4rem 0 0;color:#eef8ef">Upload a crop image to begin an AI-assisted health screening supported by agricultural knowledge retrieval.</p></div>', unsafe_allow_html=True)
    c1,c2 = st.columns(2)
    with c1:
        st.markdown('<div class="kv-feature-card"><div class="kv-feature-icon">📷</div><h3>Crop Diagnosis</h3><p>Screen crop images for visible diseases, pests and other conditions.</p></div>', unsafe_allow_html=True)
        if st.button("Start diagnosis", type="primary", use_container_width=True, key="dash_diag"):
            st.session_state["kv_redirect"] = "Crop Diagnosis"; st.rerun()
    with c2:
        st.markdown('<div class="kv-feature-card"><div class="kv-feature-icon">🌐</div><h3>Language</h3><p>Switch between English and Hindi using the language selector above.</p></div>', unsafe_allow_html=True)

if page == "Home":
    slides = [
        ("AI FOR INDIAN AGRICULTURE", "Healthy Crops. Stronger Farmers. Smarter Agriculture.",
         "AI-powered crop-health screening and evidence-aware agricultural guidance for farmers across India."),
        ("SMART CROP HEALTH", "Identify Crop Problems Before They Spread",
         "Upload a crop photograph to screen for visible diseases, pests and other crop-health conditions."),
        ("KNOWLEDGE-DRIVEN ADVISORY", "Agricultural Knowledge You Can Explore",
         "Connect AI screening with crop-specific knowledge and source-aware recommendations."),
    ]
    st.session_state.setdefault("kv_slide", 0)
    st.session_state.kv_slide %= len(slides)
    tag, title, copy = slides[st.session_state.kv_slide]
    safe_video = HERO_VIDEO_URL.replace("&", "&amp;").replace('"', '&quot;')
    st.markdown(
        f'<div class="kv-hero"><video autoplay muted loop playsinline preload="metadata" poster="https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=1920&q=85" aria-label="Agricultural field video background">'
        f'<source src="{safe_video}" type="video/mp4"></video><div class="kv-hero-shade"></div>'
        f'<div class="kv-hero-copy"><div class="kv-hero-kicker">{tag}</div><h1>{title}</h1><p>{copy}</p></div></div>', 
        unsafe_allow_html=True,
    )
    a, b, c = st.columns([1, 8, 1])
    with a:
        if st.button("❮ Previous", key="kv_prev"):
            st.session_state.kv_slide = (st.session_state.kv_slide - 1) % len(slides)
            st.rerun()
    with b:
        st.markdown(
            f'<div style="text-align:center;padding:.6rem;color:#167440;font-weight:800">'
            f'{"　".join("●" if i == st.session_state.kv_slide else "○" for i in range(len(slides)))}'
            f'　 {st.session_state.kv_slide + 1} / {len(slides)}</div>',
            unsafe_allow_html=True,
        )
    with c:
        if st.button("Next ❯", key="kv_next"):
            st.session_state.kv_slide = (st.session_state.kv_slide + 1) % len(slides)
            st.rerun()
    hero_a, _ = st.columns([1.7, 6.3])
    with hero_a:
        if st.button("📷  Diagnose Crop Now", type="primary", use_container_width=True, key="hero_diagnose"):
            st.session_state["kv_redirect"] = "Crop Diagnosis" if st.session_state.get("kv_user") else "Login"
            st.rerun()

    st.markdown('<div class="kv-section soft"><div class="kv-heading">Agriculture Meets Intelligent Technology</div><div class="kv-underline"></div><p style="max-width:850px;margin:0 auto;text-align:center;color:#607064;line-height:1.8">Practical crop-health screening, accessible agricultural knowledge and clearer next steps — brought together in one farmer-focused platform.</p></div>', unsafe_allow_html=True)

    portal_heading("ABOUT KRISHI-VISION")
    img, txt = st.columns([1, 2], gap="large")
    with img:
        st.image("https://images.unsplash.com/photo-1464226184884-fa280b87c399?auto=format&fit=crop&w=900&q=80", use_container_width=True)
    with txt:
        st.markdown("""<div class="kv-about"><b>Krishi-Vision</b> is an AI-powered agricultural support platform designed to help farmers and agricultural learners understand visible crop-health problems. It combines image-based screening with a curated agricultural knowledge base to connect preliminary AI observations with relevant information.</div><div class="kv-about" style="margin-top:.8rem">Our India-first approach prioritizes Indian crops, agricultural institutions and locally relevant information, while keeping the knowledge architecture expandable for global use.</div>""", unsafe_allow_html=True)
        st.markdown("**Our mission:** Make agricultural knowledge easier to access, understand and use.")
        if st.button("Log in to Diagnose", type="primary", key="home_diagnosis"):
            st.session_state["kv_redirect"] = "Login" if not st.session_state.get("kv_user") else "Crop Diagnosis"
            st.rerun()

    portal_heading("A Smarter Way to Understand Crop Health", "Useful tools designed around farmers, crops and trusted agricultural information")
    feature_data = [
        ("📷", "AI Crop Screening", "Upload crop images for preliminary identification of crops and visible conditions."),
        ("🦠", "Disease & Pest Insights", "Screen for visible diseases, pests, nutrient deficiencies and abiotic disorders."),
        ("📚", "Agricultural Knowledge", "Connect crop observations with relevant, source-backed agricultural information."),
        ("🌐", "Multilingual Access", "Use the interface and generated advisory in English or Hindi."),
        ("🧭", "India-first Context", "Support region-aware knowledge selection for Indian states and union territories."),
        ("🛡️", "Evidence-aware Guidance", "Distinguish source-backed recommendations from preliminary AI suggestions."),
    ]
    cols = st.columns(3, gap="medium")
    for i, (icon, name, description) in enumerate(feature_data):
        with cols[i % 3]:
            st.markdown(f'<div class="kv-feature-card"><div class="kv-feature-icon">{icon}</div><h3>{name}</h3><p>{description}</p></div>', unsafe_allow_html=True)

    portal_heading("From Crop Photo to Clearer Guidance", "A simple journey from visual screening to useful agricultural information")
    workflow = [
        ("1", "Upload a crop image", "Choose a clear photograph of the affected leaf, stem, fruit or plant."),
        ("2", "AI visual screening", "The vision model proposes a likely crop, visible symptoms and possible condition."),
        ("3", "Knowledge matching", "The platform finds relevant crop-condition knowledge records."),
        ("4", "Understand the advisory", "View source-backed information when available, or clearly labelled preliminary guidance."),
    ]
    cols = st.columns(4, gap="medium")
    for i, (n, name, description) in enumerate(workflow):
        with cols[i]:
            st.markdown(f'<div class="kv-feature-card"><div class="kv-step-no">{n}</div><h3>{name}</h3><p>{description}</p></div>', unsafe_allow_html=True)

    portal_heading("Explore Crop Health Resources", "Start with common crop groups and learn what to look for")
    resource_cards = [
        ("tomato.jpg", "Tomato", "Explore leaf spots, blights and other visible tomato crop-health concerns."),
        ("maize.jpg", "Maize", "Understand common maize crop symptoms and field-level warning signs."),
        ("potato.jpg", "Potato", "Learn about visible potato leaf and plant-health conditions."),
    ]
    resource_cols = st.columns(3, gap="large")
    for col, (image_file, crop_name, description) in zip(resource_cols, resource_cards):
        with col:
            image_uri = _local_image_data_uri(image_file)
            if image_uri:
                st.markdown(
                    f'<div class="kv-resource-card"><img src="{image_uri}" alt="{crop_name} crop">'
                    f'<div class="kv-resource-copy"><h3>{crop_name}</h3><p>{description}</p></div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.warning(f"Image not found: assets/{image_file}")

    st.markdown(
        '<div class="kv-section soft" style="margin-top:3rem;border-radius:28px">'
        '<div class="kv-heading">Understand the Signs. Support Better Decisions.</div>'
        '<div class="kv-underline"></div>'
        '<p style="max-width:780px;margin:0 auto;text-align:center;color:#607064;line-height:1.8">'
        'Start with a clear crop photograph, review the screening observations and explore relevant agricultural information. '
        'Use the guidance as support—not as a substitute for local expert advice.</p></div>',
        unsafe_allow_html=True,
    )
    portal_heading("Explore the Platform", "Take the next step toward clearer crop-health insights")
    c1, c2, c3 = st.columns([1, 1.4, 1])
    with c2:
        if st.button("📷  Login to Crop Diagnosis", type="primary", use_container_width=True):
            st.session_state["kv_redirect"] = "Login" if not st.session_state.get("kv_user") else "Crop Diagnosis"
            st.rerun()

elif page == "About Us":
    portal_heading("About Krishi-Vision", "Technology and agricultural knowledge working together for healthier crops")
    tomato_uri = _local_image_data_uri("tomato.jpg")
    maize_uri = _local_image_data_uri("maize.jpg")
    potato_uri = _local_image_data_uri("potato.jpg")
    about_image = maize_uri or tomato_uri or potato_uri
    if about_image:
        st.markdown(
            '<div class="kv-about-hero"><div><div class="kv-about-kicker">OUR PURPOSE · OUR COMMITMENT</div>'
            '<h2>Making crop-health knowledge easier to understand and access.</h2>'
            '<p>Krishi-Vision is an AI-assisted agricultural support platform designed to help farmers and agricultural learners explore visible crop-health concerns through image-based screening and relevant agricultural information.</p>'
            '<p>Our India-first approach emphasizes accessible language, regional context and careful separation of preliminary AI observations from verified knowledge.</p></div>'
            f'<img src="{about_image}" alt="Healthy crop growing in a field"></div>',
            unsafe_allow_html=True,
        )
    else:
        st.info("Add tomato.jpg, maize.jpg and potato.jpg to the assets folder to display the crop photographs.")

    about_cols = st.columns(3, gap="large")
    about_panels = [
        ("🌱", "Our purpose", "Make crop-health information more accessible by connecting visual observations with understandable agricultural knowledge."),
        ("🌾", "Our vision", "A farmer-friendly digital platform where crop observations can lead to clearer, region-aware information and informed next steps."),
        ("🛡️", "Our approach", "Keep preliminary AI predictions distinct from verified knowledge, and avoid presenting uncertain results as confirmed diagnoses."),
    ]
    for col, (icon, heading, body) in zip(about_cols, about_panels):
        with col:
            st.markdown(f'<div class="kv-about-panel"><div class="kv-feature-icon">{icon}</div><h3>{heading}</h3><p>{body}</p></div>', unsafe_allow_html=True)

    portal_heading("The Crops We Start With", "A growing set of crop-health resources")
    crop_cols = st.columns(3, gap="large")
    for col, filename, crop_name in zip(crop_cols, ["tomato.jpg", "maize.jpg", "potato.jpg"], ["Tomato", "Maize", "Potato"]):
        with col:
            uri = _local_image_data_uri(filename)
            if uri:
                st.markdown(f'<div class="kv-resource-card"><img src="{uri}" alt="{crop_name}"><div class="kv-resource-copy"><h3>{crop_name}</h3><p>Explore visible crop-health signs and related agricultural information.</p></div></div>', unsafe_allow_html=True)

elif page == "Features":
    portal_heading("Salient Features", "A closer look at the Krishi-Vision platform")
    for title, body in [
        ("Image-based screening", "Analyze uploaded crop photographs using a vision model."),
        ("Open-world proposals", "The model can propose names beyond the initial catalogue; recognition is not guaranteed for every crop or disease."),
        ("Evidence-aware knowledge", "Retrieve relevant knowledge only for matching crop-condition pairs."),
        ("Regional context", "Use Indian state/UT context when filtering available knowledge."),
        ("English and Hindi", "Choose a language preference for interface and generated advisory."),
    ]:
        st.markdown(f'<div class="kv-feature-card"><h3>{title}</h3><p>{body}</p></div>', unsafe_allow_html=True)



elif page == "Contact":
    portal_heading("Contact Us", "Questions, feedback and collaboration")

    left_space, form_column, right_space = st.columns(
        [1.6, 1.35, 1.6],
        gap="large"
    )

    with form_column:
        with st.container(border=True):
            with st.form("kv_contact_form", clear_on_submit=True):
                name = st.text_input("Your name")
                email = st.text_input("Email address")
                subject = st.text_input("Subject")
                message = st.text_area("Message", height=120)

                submitted = st.form_submit_button(
                    "Submit enquiry",
                    type="primary",
                    use_container_width=True
                )

            if submitted:
                name = name.strip()
                email = email.strip().lower()
                subject = subject.strip()
                message = message.strip()

                if not name or not email or not message:
                    st.error("Please complete your name, email and message.")

                elif not is_valid_email(email):
                    st.error("Please enter a valid email address.")

                else:
                    with st.spinner("Sending your enquiry..."):
                        sent, delivery_message = _send_contact_enquiry(
                            name, email, subject, message
                        )

                    if sent:
                        st.success(delivery_message)
                    else:
                        st.error(delivery_message)



# Page 1: Disease Diagnosis
# =============================================================================

if page == "Crop Diagnosis" and not user:
    st.warning("Please log in or create an account to access Crop Diagnosis.")
    if st.button("Go to Login", type="primary", key="gate_login_diag"):
        st.session_state["kv_redirect"] = "Login"; st.rerun()

elif page == "Crop Diagnosis":
    render_header(
        "Open-world crop-health screening for a wide range of crops and visible conditions, with relevant agricultural knowledge whenever verified information is available."
    )

    left = st.container()
    with left:
        st.subheader(tr("upload"))
        selected_state = st.selectbox(
            tr("state"), INDIAN_STATES_AND_UTS, index=0, key="kv_state",
            help="Choose the state for regional knowledge filtering. All India records remain eligible.",
        )
        uploaded = st.file_uploader(
            "Choose a JPG, JPEG, or PNG image",
            type=["jpg", "jpeg", "png"],
            help="Use a clear image of one affected leaf. For evaluation, use held-out PlantVillage images.",
        )
        truth_choice = st.selectbox(
            "Ground-truth label (optional; for held-out evaluation)",
            [tr("not_recorded")] + GROUND_TRUTH_LABELS,
            help="Select the verified crop and disease label from the test dataset. Leave unselected for normal use.",
        )
        if uploaded:
            st.image(uploaded, caption=uploaded.name, use_container_width=True)
        diagnose = st.button(
            "Analyse image and generate advisory",
            type="primary",
            use_container_width=True,
            disabled=(uploaded is None),
        )
        if KB_ERROR:
            st.warning("The local verified knowledge base is unavailable. Image screening can still run, but source-backed advice will be unavailable until the knowledge base is restored.")

    

    if diagnose and uploaded is not None:
        try:
            with st.spinner("Analysing the plant image with the Groq vision model..."):
                image_data_url = prepare_image(uploaded)
                diagnosis, vision_latency = run_vision_diagnosis(image_data_url)

            crop = diagnosis["crop"]
            condition = diagnosis["condition"]
            condition_type = diagnosis["condition_type"]
            language = "Hindi" if st.session_state.get("kv_language") == "हिन्दी" else "English"

            retrieved: list[dict[str, Any]] = []
            embedding_latency = 0.0
            search_latency = 0.0
            retrieval_latency = 0.0
            generation_latency = 0.0

            # Only attempt Qdrant retrieval when the exact crop-condition pair is
            # represented in the curated JSON. The vision model is not restricted
            # to the taxonomy, but the local knowledge base remains evidence-limited.
            matching_kb = []
            try:
                knowledge_entries = load_knowledge_entries()
                matching_kb = [
                    item for item in knowledge_entries
                    if normalize_key(item["crop"]) == normalize_key(crop)
                    and normalize_key(item["disease"]) == normalize_key(condition)
                    and item.get("condition_type", "disease") == condition_type
                    and (selected_state == "All India" or item.get("state", "") in ("", "All India", selected_state))
                ]
            except Exception:
                matching_kb = []

            if condition_type == "healthy":
                advisory = (
                    "The plant appears healthy in the submitted image. This is only a visual screening; "
                    "continue routine monitoring for pests, disease symptoms and environmental stress."
                )
                if language == "Hindi":
                    advisory, generation_latency = translate_text(advisory, language)
            elif condition_type == "unknown" or crop == "Unknown":
                advisory, generation_latency = generate_general_advisory(diagnosis, language)
            elif matching_kb and condition_type in ALLOWED_KB_TYPES and not KB_ERROR:
                query_text = (
                    f"Crop: {crop}\nPredicted condition: {condition}\n"
                    f"Visible symptoms: {diagnosis['symptoms']}\n"
                    "Retrieve evidence for this exact crop and condition only."
                )
                retrieval_start = perf_counter()
                retrieved, embedding_latency, search_latency = retrieve_knowledge(
                    query_text=query_text, crop=crop, disease=condition, top_k=TOP_K_DEFAULT,
                    condition_type=condition_type, state=selected_state,
                )
                retrieval_latency = (perf_counter() - retrieval_start) * 1000
                if retrieved:
                    with st.spinner("Generating an advisory from the matching verified record..."):
                        advisory, generation_latency = generate_advisory(diagnosis, retrieved, language)
                else:
                    advisory, generation_latency = generate_general_advisory(diagnosis, language)
            else:
                advisory, generation_latency = generate_general_advisory(diagnosis, language)

            # Translate short diagnosis fields separately so the UI language preference
            # applies to the visible analysis while canonical English IDs remain stored.
            display_diagnosis = dict(diagnosis)
            if language == "Hindi":
                field_text = (
                    f"Crop: {crop}\nCondition: {condition}\nCategory: {condition_type}\n"
                    f"Symptoms: {diagnosis['symptoms']}\nUncertainty: {diagnosis['confidence_note']}"
                )
                translated_fields, field_translation_ms = translate_text(field_text, language)
                generation_latency += field_translation_ms
                display_diagnosis["translated_fields"] = translated_fields

            total_latency = (
                vision_latency + retrieval_latency + generation_latency
            )
            normalized_truth = "" if truth_choice == tr("not_recorded") else truth_choice
            predicted_label = f"{crop} - {condition}"
            correct = (
                predicted_label.casefold() == normalized_truth.casefold()
                if normalized_truth else ""
            )

            result = {
                "diagnosis": diagnosis,
                "display_diagnosis": display_diagnosis,
                "language": language,
                "retrieved": retrieved,
                "advisory": advisory,
                "vision_latency": vision_latency,
                "embedding_latency": embedding_latency,
                "search_latency": search_latency,
                "retrieval_latency": retrieval_latency,
                "generation_latency": generation_latency,
                "total_latency": total_latency,
            }
            st.session_state["last_result"] = result

            append_evaluation(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "image_name": uploaded.name,
                    "predicted_crop": crop,
                    "predicted_disease": condition,
                    "ground_truth_label": normalized_truth,
                    "correct_exact_match": correct,
                    "vision_api_latency_ms": round(vision_latency, 2),
                    "embedding_latency_ms": round(embedding_latency, 2),
                    "qdrant_search_latency_ms": round(search_latency, 2),
                    "retrieval_latency_ms": round(retrieval_latency, 2),
                    "generation_api_latency_ms": round(generation_latency, 2),
                    "total_latency_ms": round(total_latency, 2),
                    "retrieved_sources": source_reference_text(retrieved),
                }
            )

        except Exception as exc:
            st.error(f"The analysis could not be completed: {exc}")
            st.caption("Check the Groq API key, configured model IDs, Qdrant connection, taxonomy JSON, and local embedding-model download.")

    result = st.session_state.get("last_result")
    if result:
        st.divider()
        st.subheader(tr("analysis"))
        diagnosis = result["diagnosis"]
        display_diagnosis = result.get("display_diagnosis", diagnosis)
        c1, c2 = st.columns(2)
        c1.metric(tr("likely_crop"), str(diagnosis.get("crop", "Unknown")))
        c2.metric(tr("predicted_condition"), str(diagnosis.get("condition", diagnosis.get("disease", "Uncertain"))))
        st.write(f"**{tr('category')}:**", str(diagnosis.get("condition_type", "unknown")).replace("_", " ").title())
        translated = display_diagnosis.get("translated_fields", "")
        if translated:
            st.markdown(translated)
        else:
            st.write(f"**{tr('symptoms')}:**", diagnosis.get("symptoms", "Not provided"))
            st.write(f"**{tr('uncertainty')}:**", diagnosis.get("confidence_note", "Not provided"))
        st.caption(tr("unknown_notice"))

        if result["retrieved"]:
            st.subheader(tr("retrieved"))
            for item in result["retrieved"]:
                score = item["score"]
                title = f"{item['reference']} · {item['crop']} — {item['disease']}"
                if score is not None:
                    title += f" · similarity {score:.3f}"
                with st.expander(title, expanded=True):
                    st.write(f"**{tr('symptoms')}:**", item["symptoms"])
                    st.write(f"**{tr('cause')}:**", item["cause"])
                    st.write(f"**{tr('organic')}:**", item["organic_remedy"])
                    st.write(f"**{tr('chemical')}:**", item["chemical_remedy"])
                    st.write(f"**{tr('source')}:**", item["source"])
                    if item.get("source_url", "").startswith("https://"):
                        st.markdown(f"[Open source publication]({item['source_url']})")
                    if item.get("additional_source_url", "").startswith("https://"):
                        st.markdown(f"[Open additional source]({item['additional_source_url']})")
        else:
            st.info("No exact verified knowledge record was found for this crop-condition pair. The advisory below is general preliminary guidance, not a source-verified treatment recommendation.")

        st.subheader(tr("generated"))
        st.markdown(result["advisory"])



# =============================================================================
# Page 2: Read-only curated knowledge base and index status
# =============================================================================

elif page == "Search":
    portal_heading("Search Agricultural Knowledge", "Search crops, diseases, pests, symptoms and management information")
    with st.form("kv_public_search_form"):
        query = st.text_input("Search the knowledge base", value=st.session_state.get("kv_search_query", ""), placeholder="e.g. wheat rust, tomato blight, yellow leaves")
        submitted = st.form_submit_button("Search", type="primary", use_container_width=True)
    if submitted:
        st.session_state["kv_search_query"] = query.strip()
    query = st.session_state.get("kv_search_query", "").strip()
    if query:
        try:
            matches, _embedding_ms, _search_ms = semantic_search_knowledge(query, top_k=20)
            st.caption(f"{len(matches)} semantically relevant verified knowledge record(s)")
            if not matches:
                st.info("No relevant records were found in the current knowledge base. Try another crop, condition or symptom.")
            for record in matches:
                score = record.get("score")
                title = f"{record['crop']} — {record['disease']} · {record.get('condition_type', 'disease').replace('_', ' ').title()}"
                if score is not None:
                    title += f" · relevance {score:.3f}"
                with st.expander(title):
                    st.markdown(
                        f"**Symptoms:** {record['symptoms']}\\n\\n"
                        f"**Cause:** {record['cause']}\\n\\n"
                        f"**Organic / cultural management:** {record['organic_remedy']}\\n\\n"
                        f"**Chemical management:** {record['chemical_remedy']}\\n\\n"
                        f"**Source:** {record['source']}"
                    )
                    if record.get("source_url", "").startswith("https://"):
                        st.markdown(f"[Open source]({record['source_url']})")
                    if record.get("additional_source_url", "").startswith("https://"):
                        st.markdown(f"[Open additional source]({record['additional_source_url']})")
        except Exception as exc:
            st.error(f"Could not search the knowledge base: {exc}")
    else:
        st.info("Enter a crop, condition or symptom to search the available agricultural knowledge.")

elif page == "Knowledge Base" and not user:
    st.info("The public Knowledge Base overview is available to visitors. Log in to manage or import verified records.")
    portal_heading("Agricultural Knowledge Base", "Explore the principles behind source-grounded crop-health guidance")
    st.markdown("Krishi-Vision uses exact crop-condition matching and does not substitute unrelated records. Detailed record management is reserved for authenticated users.")

elif page == "Knowledge Base":
    render_header("Verified agricultural knowledge is loaded from the project JSON file and indexed automatically in Qdrant.")
    try:
        entries = load_knowledge_entries()
        st.success(f"Loaded {len(entries)} curated crop-condition knowledge records from agricultural_knowledge.json.")
        st.metric("Knowledge records", len(entries))
        st.caption("The JSON file is the source of truth. The original nine verified disease records are retained. The loader now accepts any crop and condition type, but a condition receives source-grounded advice only after a verified record is imported.")

        for entry in entries:
            with st.expander(f"{entry['crop']} — {entry['disease']}"):
                st.write("**Symptoms:**", entry["symptoms"])
                st.write("**Cause:**", entry["cause"])
                st.write("**Organic / cultural management:**", entry["organic_remedy"])
                st.write("**Chemical management:**", entry["chemical_remedy"])
                st.write("**Condition type:**", entry.get("condition_type", "disease"))
                st.write("**Region:**", entry.get("region", "India"))
                st.write("**Verification:**", entry.get("verification_status", "verified_source_record"))
                st.write("**Source:**", entry["source"])
                if entry.get("source_url", "").startswith(("https://", "http://")):
                    st.markdown(f"[Open source publication]({entry['source_url']})")
                if entry.get("additional_source_url", "").startswith("https://"):
                    st.markdown(f"[Open additional source]({entry['additional_source_url']})")

        st.subheader("Add verified Indian agricultural knowledge")
        st.caption("Import a JSON file containing source-backed crop-condition records. The importer requires a source URL and verification status; it does not create facts or treatments automatically.")
        import_file = st.file_uploader("Import verified knowledge JSON", type=["json"], key="kb_json_import")
        if import_file is not None and st.button("Validate and import records", type="secondary"):
            try:
                incoming = json.loads(import_file.getvalue().decode("utf-8"))
                incoming = incoming.get("entries", []) if isinstance(incoming, dict) else incoming
                if not isinstance(incoming, list) or not incoming:
                    raise ValueError("The import must contain a non-empty list of records.")
                current_raw = json.loads(KB_FILE.read_text(encoding="utf-8"))
                current_entries = current_raw.get("entries", []) if isinstance(current_raw, dict) else current_raw
                merged = current_entries + incoming
                # Validate the merged file through the same production loader before committing.
                backup_path = KB_FILE.with_name("agricultural_knowledge.backup.json")
                backup_path.write_text(json.dumps(current_raw, ensure_ascii=False, indent=2), encoding="utf-8")
                temp_path = KB_FILE.with_name("agricultural_knowledge.import_tmp.json")
                temp_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
                original_path = KB_FILE
                try:
                    temp_path.replace(original_path)
                    validated = load_knowledge_entries()
                except Exception:
                    backup_path.replace(original_path)
                    raise
                st.success(f"Imported and validated {len(incoming)} new records. Total records: {len(validated)}. Rebuild the Qdrant index below.")
                st.session_state.pop("kb_synced_fingerprint", None)
                st.rerun()
            except Exception as exc:
                st.error(f"Import rejected; existing knowledge base was preserved: {exc}")
        template = {
            "entries": [{
                "crop": "Example crop", "condition": "Example condition", "condition_type": "disease",
                "symptoms": "Evidence-backed symptom description", "cause": "Verified cause or 'not established'",
                "organic_remedy": "Source-backed non-chemical management", "chemical_remedy": "Source-backed chemical information with registration caveat, or 'No verified chemical recommendation in source'",
                "source": "Institution / publication title", "source_url": "https://example.org/source",
                "additional_source_url": "", "region": "India", "state": "All India or state name",
                "language": "English", "verification_status": "verified_source_record",
                "reviewed_by": "", "review_date": "YYYY-MM-DD", "source_published_date": "", "notes": ""
            }]
        }
        st.download_button("Download verified-record JSON template", data=json.dumps(template, ensure_ascii=False, indent=2), file_name="krishi_verified_knowledge_template.json", mime="application/json")

        st.subheader("Qdrant indexing status")
        current_count = get_collection_count()
        s1, s2 = st.columns(2)
        s1.metric("Indexed Qdrant points", current_count)
        s2.metric("Expected points", len(entries))
        if current_count == len(entries):
            st.success("The vector collection contains the expected number of knowledge records.")
        else:
            st.warning("The indexed count differs from the source file. Use Rebuild index to synchronize it.")

        if st.button("Rebuild Qdrant index from the bundled JSON", type="primary"):
            try:
                with st.spinner("Re-embedding all curated entries and rebuilding the app-managed Qdrant collection..."):
                    result = index_knowledge_base(entries, force=True)
                st.session_state["kb_synced_fingerprint"] = result["fingerprint"]
                st.success(f"Rebuilt Qdrant index with {result['count']} records.")
                st.rerun()
            except Exception as exc:
                st.error(f"Index rebuild failed: {exc}")
    except Exception as exc:
        st.error(f"Could not load the bundled knowledge base: {exc}")

# =============================================================================
# Page 3: Evaluation
# =============================================================================

elif page == "Evaluation" and not user:
    st.info("Please log in to access evaluation records.")
    if st.button("Go to Login", key="gate_login_eval"):
        st.session_state["kv_redirect"] = "Login"; st.rerun()

elif page == "Evaluation":
    render_header("Evaluate the original nine disease classes using held-out PlantVillage images.")
    frame = read_evaluations()
    if frame.empty:
        st.info("No test runs have been recorded yet. Run diagnosis on held-out images and select the verified ground-truth label before analysis.")
    else:
        if "ground_truth_label" not in frame.columns:
            frame["ground_truth_label"] = ""
        labelled = frame[frame["ground_truth_label"].fillna("").astype(str).str.strip() != ""].copy()
        if not labelled.empty:
            labelled["correct_bool"] = labelled["correct_exact_match"].astype(str).str.lower().isin(["true", "1"])
            accuracy = labelled["correct_bool"].mean() * 100
            st.metric("Exact-match accuracy on labelled runs", f"{accuracy:.1f}%")
            st.caption(f"Based on {len(labelled)} runs with a selected ground-truth label.")

            st.subheader("Class-wise results")
            rows = []
            for class_name in sorted(labelled["ground_truth_label"].dropna().unique()):
                subset = labelled[labelled["ground_truth_label"] == class_name]
                tp = int(subset["correct_bool"].sum())
                actual = len(subset)
                predicted_as_class = int((labelled["predicted_crop"].astype(str) + " - " + labelled["predicted_disease"].astype(str) == class_name).sum())
                precision = tp / predicted_as_class if predicted_as_class else 0.0
                recall = tp / actual if actual else 0.0
                f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
                rows.append({"Class": class_name, "Support": actual, "Precision": precision, "Recall": recall, "F1-score": f1})
            if rows:
                metric_frame = pd.DataFrame(rows)
                st.dataframe(
                    metric_frame.style.format({"Precision": "{:.2%}", "Recall": "{:.2%}", "F1-score": "{:.2%}"}),
                    use_container_width=True,
                    hide_index=True,
                )
                st.subheader("Confusion matrix")
                labelled["predicted_label"] = labelled["predicted_crop"].astype(str) + " - " + labelled["predicted_disease"].astype(str)
                confusion = pd.crosstab(
                    labelled["ground_truth_label"],
                    labelled["predicted_label"],
                    rownames=["Actual"],
                    colnames=["Predicted"],
                    dropna=False,
                )
                st.dataframe(confusion, use_container_width=True)
        else:
            st.info("No runs have ground-truth labels yet. Select a label when testing held-out images.")

        numeric_columns = [
            "vision_api_latency_ms",
            "embedding_latency_ms",
            "qdrant_search_latency_ms",
            "generation_api_latency_ms",
            "total_latency_ms",
        ]
        available = [col for col in numeric_columns if col in frame.columns]
        if available:
            st.subheader("Latency summary")
            latency_frame = frame[available].apply(pd.to_numeric, errors="coerce")
            st.dataframe(latency_frame.agg(["mean", "median"]).T.rename(columns={"mean": "Mean (ms)", "median": "Median (ms)"}), use_container_width=True)

        st.subheader("Recorded test runs")
        st.dataframe(frame.sort_values("timestamp_utc", ascending=False), use_container_width=True, hide_index=True)
        st.download_button(
            "Download evaluation results (CSV)",
            data=frame.to_csv(index=False).encode("utf-8"),
            file_name="krishi_vision_evaluations.csv",
            mime="text/csv",
        )
        st.caption("Use a fixed held-out dataset and consistent PlantVillage labels. Results from a small 20–30-image test set are preliminary.")


st.markdown(
    """
    <div class="kv-footer">
      <div><strong>🌾 Krishi-Vision</strong><br/>Helping people understand crop health through AI-assisted screening and accessible agricultural knowledge.<br/><span style="display:block;margin-top:.65rem;color:#b9d1bf;font-size:.82rem">For educational support. Always confirm important crop-treatment decisions with a qualified agricultural expert.</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)
