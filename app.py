# app.py
# Aplikasi utama Streamlit Chatbot Wisata Aceh
# Author: Kelompok 5 SINF6054 PBA USK

import streamlit as st
import json
import concurrent.futures
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
import plotly.express as px
import os
import time

# Import Module Lokal
from retriever import HybridRetriever
from qa_models import QAModelManager
from groq_polish import polish_answer
from utils import highlight_keywords

# Load Environment Variables
load_dotenv()

# [PAGE CONFIG]
st.set_page_config(
    page_title="Chatbot Wisata Aceh",
    page_icon="🕌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# [CUSTOM CSS]
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

    /* 1. RESET & BASE */
    #MainMenu, footer, header { visibility: hidden; }
    .stApp {
        background-color: #FDFAF5;
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #1C1917;
    }
    
    /* 2. HERO HEADER */
    .hero-header {
        background: linear-gradient(135deg, #0B4F4A 0%, #0D9488 60%, #059669 100%), 
                    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='40' height='40'%3E%3Cpath d='M20 2 L22 18 L38 20 L22 22 L20 38 L18 22 L2 20 L18 18 Z' fill='rgba(212,168,67,0.12)'/%3E%3Ccircle cx='20' cy='20' r='3' fill='rgba(212,168,67,0.15)'/%3E%3C/svg%3E");
        background-blend-mode: overlay;
        padding: 3rem 2.5rem;
        border-radius: 0 0 24px 24px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(11,79,74,0.25);
        color: white;
        position: relative;
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: white;
        letter-spacing: -0.5px;
        margin: 0 0 0.5rem 0;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: rgba(255,255,255,0.8);
        font-weight: 500;
        margin: 0;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(212,168,67,0.2);
        border: 1px solid rgba(212,168,67,0.5);
        color: #D4A843;
        font-size: 0.75rem;
        padding: 4px 12px;
        border-radius: 20px;
        margin-bottom: 1rem;
    }

    /* 3. SEARCH BOX */
    .search-wrapper {
        background: white;
        border: 2px solid #E8E2D9;
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.06);
        transition: 0.2s;
    }
    .search-wrapper:hover {
        border-color: #0D9488;
    }
    
    /* 4. TOMBOL UTAMA */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0B4F4A, #0D9488);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-size: 1rem;
        font-weight: 600;
        font-family: 'Plus Jakarta Sans';
        letter-spacing: 0.3px;
        box-shadow: 0 4px 14px rgba(13,148,136,0.35);
        transition: all 0.2s ease;
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(13,148,136,0.45);
        border: none;
    }
    .stButton > button[kind="primary"]:active {
        transform: translateY(0);
    }

    /* 5. MODEL COMPARISON CARDS */
    .model-card {
        background: white;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        transition: box-shadow 0.2s;
        height: 100%;
    }
    .model-card:hover {
        box-shadow: 0 4px 16px rgba(0,0,0,0.1);
    }
    .card-tfidf { border-left: 4px solid #6366F1; }
    .card-indobert { border-left: 4px solid #059669; }
    .card-xlmr { border-left: 4px solid #F59E0B; }
    
    .model-name {
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-bottom: 0.5rem;
    }
    .card-tfidf .model-name { color: #6366F1; }
    .card-indobert .model-name { color: #059669; }
    .card-xlmr .model-name { color: #F59E0B; }
    
    .model-answer {
        font-size: 1rem;
        color: #1C1917;
        line-height: 1.6;
        margin-bottom: 1rem;
    }
    .model-confidence {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        padding: 2px 8px;
        border-radius: 12px;
    }
    .card-tfidf .model-confidence { background: rgba(99,102,241,0.1); color: #6366F1; }
    .card-indobert .model-confidence { background: rgba(5,150,105,0.1); color: #059669; }
    .card-xlmr .model-confidence { background: rgba(245,158,11,0.1); color: #F59E0B; }

    /* 6. JAWABAN UTAMA */
    .main-answer-box {
        background: linear-gradient(135deg, #F0FDF4, #ECFDF5);
        border: 1.5px solid #6EE7B7;
        border-radius: 16px;
        padding: 1.75rem;
        margin-bottom: 2rem;
    }
    .main-answer-title {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #059669;
        font-weight: 700;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .main-answer-text {
        font-size: 1.1rem;
        color: #1C1917;
        font-weight: 500;
        line-height: 1.7;
    }
    .main-answer-source {
        margin-top: 1rem;
        font-size: 0.85rem;
        color: #059669;
        font-weight: 600;
    }

    /* 7. RETRIEVAL CARDS */
    .retrieval-card {
        background: white;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        border: 1px solid #E8E2D9;
        margin-bottom: 0.75rem;
    }
    .retrieval-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.5rem;
    }
    .retrieval-title {
        font-size: 0.9rem;
        font-weight: 600;
        color: #0B4F4A;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .retrieval-rank {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 24px;
        height: 24px;
        background: #0B4F4A;
        color: white;
        font-size: 0.8rem;
        font-weight: 700;
        border-radius: 50%;
    }
    .retrieval-score {
        font-family: 'JetBrains Mono', monospace;
        color: #D4A843;
        font-size: 0.8rem;
    }
    .retrieval-snippet {
        font-size: 0.85rem;
        color: #78716C;
        line-height: 1.5;
    }

    /* 8. TAB STYLING */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        color: #78716C;
        border-bottom-color: transparent !important;
        background-color: transparent !important;
        padding-bottom: 1rem;
    }
    .stTabs [aria-selected="true"] {
        color: #0B4F4A !important;
        border-bottom: 2px solid #0B4F4A !important;
        font-weight: 600;
    }

    /* 9. METRIC CARDS */
    [data-testid="stMetric"] {
        background: white;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        border: 1px solid #E8E2D9;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.75rem !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #78716C !important;
    }
    [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 1.8rem !important;
        color: #0B4F4A !important;
        font-weight: 600 !important;
    }

    /* 10. SIDEBAR */
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #E8E2D9;
    }
    .sidebar-header {
        background: #0B4F4A;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        color: white;
        margin-bottom: 1rem;
    }
    
    /* 11. HISTORY ITEMS */
    .history-item {
        background: white;
        border: 1px solid #E8E2D9;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        font-size: 0.875rem;
        cursor: pointer;
        margin-bottom: 0.5rem;
        transition: 0.2s;
    }
    .history-item:hover {
        background: #F0FDF4;
        border-color: #0D9488;
    }

    /* 12. DIVIDER ACEH */
    .aceh-divider {
        display: flex;
        align-items: center;
        margin: 2rem 0;
    }
    .divider-line {
        flex-grow: 1;
        height: 1px;
        background-color: #E8E2D9;
    }
    .divider-ornament {
        color: #D4A843;
        font-size: 0.6rem;
        margin: 0 1rem;
    }

    /* 13. LOADING / SPINNER */
    .stSpinner > div {
        border-top-color: #0D9488 !important;
    }
    @keyframes pulse-teal {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    .step-active {
        color: #0D9488;
        font-weight: 600;
        animation: pulse-teal 1.5s infinite;
        margin-bottom: 0.5rem;
    }
    .step-done {
        color: #059669;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }

    /* 14. DATAFRAME */
    [data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid #E8E2D9;
    }
    [data-testid="stDataFrame"] th {
        background-color: #0B4F4A !important;
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

# [STATE INITIALIZATION]
if 'input_question' not in st.session_state:
    st.session_state.input_question = ""
if 'history_qa' not in st.session_state:
    st.session_state.history_qa = []
if 'last_results' not in st.session_state:
    st.session_state.last_results = {}
if 'trigger_search' not in st.session_state:
    st.session_state.trigger_search = False
if 'page' not in st.session_state:
    st.session_state.page = 'landing'

# [LANDING PAGE]
if st.session_state.page == 'landing':
    st.markdown("""
    <video autoplay muted loop id="video-bg">
        <source src="app/static/Background%20landing%20page%20v2.mp4" type="video/mp4">
    </video>
    <div class="video-overlay"></div>
    
    <style>
        div[data-testid="stSidebar"] { display: none !important; }
        
        #video-bg {
            position: fixed;
            right: 0;
            bottom: 0;
            min-width: 100%;
            min-height: 100%;
            z-index: 0;
            object-fit: cover;
        }
        
        .video-overlay {
            position: fixed;
            top: 0; left: 0; right: 0; bottom: 0;
            background: rgba(11, 79, 74, 0.4); /* Overlay teal transparan */
            z-index: 0;
        }
        
        .stApp {
            background: transparent !important;
            overflow: hidden;
        }
        
        /* Motif pinto aceh samar di background */
        .stApp::before {
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0; bottom: 0;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='40' height='40'%3E%3Cpath d='M20 2 L22 18 L38 20 L22 22 L20 38 L18 22 L2 20 L18 18 Z' fill='rgba(212,168,67,0.05)'/%3E%3Ccircle cx='20' cy='20' r='3' fill='rgba(212,168,67,0.08)'/%3E%3C/svg%3E");
            pointer-events: none;
            z-index: 0;
        }
        
        .landing-title {
            font-size: 4.5rem;
            font-weight: 800;
            line-height: 1.1;
            margin-bottom: 1.5rem;
            color: white;
            text-transform: uppercase;
            letter-spacing: -1px;
            text-shadow: 0 4px 10px rgba(0,0,0,0.4);
            position: relative;
            z-index: 1;
        }
        .landing-quote {
            font-size: 1.3rem;
            font-style: italic;
            color: white;
            margin-bottom: 1.5rem;
            line-height: 1.5;
            text-shadow: 0 2px 5px rgba(0,0,0,0.4);
            position: relative;
            z-index: 1;
        }
        .landing-desc {
            font-size: 0.95rem;
            font-weight: 400;
            color: rgba(255,255,255,0.9);
            margin-bottom: 2.5rem;
            max-width: 85%;
            line-height: 1.6;
            text-shadow: 0 1px 3px rgba(0,0,0,0.5);
            position: relative;
            z-index: 1;
        }
        
        .image-gallery {
            position: relative;
            display: flex;
            gap: 15px;
            justify-content: flex-end;
            margin-top: 4rem;
            z-index: 1;
        }
        .gallery-card {
            position: relative;
            width: 180px;
            height: 280px;
            background-size: cover;
            background-position: center;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 10px 20px rgba(0,0,0,0.3);
            transition: 0.3s;
            cursor: pointer;
        }
        .gallery-card:hover {
            transform: translateY(-10px);
            box-shadow: 0 15px 30px rgba(0,0,0,0.4);
        }
        .gallery-card::after {
            content: "";
            position: absolute;
            bottom: 0; left: 0; right: 0;
            height: 50%;
            background: linear-gradient(to top, rgba(0,0,0,0.8), transparent);
            pointer-events: none;
        }
        .card-text {
            position: absolute;
            bottom: 15px;
            left: 15px;
            z-index: 2;
            color: white;
            pointer-events: none;
        }
        .card-category {
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 3px;
            opacity: 0.8;
        }
        .card-title {
            font-size: 1.1rem;
            font-weight: 800;
            line-height: 1.2;
            text-shadow: 0 2px 4px rgba(0,0,0,0.5);
        }
        
        .img-1 { background-image: url('app/static/card1.jpg'); }
        .img-2 { background-image: url('app/static/card2.jpg'); }
        .img-3 { background-image: url('app/static/card3.jpg'); }
        
        .landing-btn-container .stButton > button {
            background: white !important;
            color: #0B4F4A !important;
            border-radius: 50px !important;
            padding: 0.8rem 2.5rem !important;
            font-size: 1.1rem !important;
            font-weight: 800 !important;
            box-shadow: 0 8px 25px rgba(0,0,0,0.2) !important;
            border: 2px solid white !important;
            transition: 0.3s !important;
            position: relative;
            z-index: 1;
            width: auto !important;
            display: inline-block !important;
        }
        .landing-btn-container .stButton > button:hover {
            transform: translateY(-4px) !important;
            box-shadow: 0 15px 35px rgba(0,0,0,0.3) !important;
            background: #D4A843 !important;
            color: white !important;
            border-color: #D4A843 !important;
        }
        
        /* Ornamen titik */
        .dots {
            position: absolute;
            width: 80px;
            height: 80px;
            background-image: radial-gradient(rgba(255,255,255,0.3) 2px, transparent 2px);
            background-size: 10px 10px;
            z-index: 0;
        }
        .dots-1 { left: 5%; top: 20%; }
        .dots-2 { right: 45%; bottom: 15%; }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="dots dots-1"></div>', unsafe_allow_html=True)
    st.markdown('<div class="dots dots-2"></div>', unsafe_allow_html=True)
    
    st.markdown("<div style='height: 8vh;'></div>", unsafe_allow_html=True)
    c_left, c_right = st.columns([1.1, 1])
    
    with c_left:
        st.markdown('<div class="landing-title">JELAJAHI<br>PESONA ACEH</div>', unsafe_allow_html=True)
        st.markdown('<div class="landing-quote">"Temukan destinasi baru, pengalaman tak terlupakan & petualangan tanpa batas"</div>', unsafe_allow_html=True)
        st.markdown('<div class="landing-desc">Sistem Cerdas berbasis Natural Language Processing ini mengadopsi kemampuan AI untuk merekomendasikan tujuan wisata di Serambi Mekkah. Membandingkan performa 3 algoritma utama: IndoBERT, XLM-R, dan TF-IDF.</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="landing-btn-container">', unsafe_allow_html=True)
        if st.button("MULAI EKSPLORASI"):
            st.session_state.page = 'main'
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
        
    with c_right:
        st.markdown("""
        <div class="image-gallery">
            <div class="gallery-card img-1">
                <div class="card-text">
                    <div class="card-category">Wisata Alam</div>
                    <div class="card-title">PULAU<br>SABANG</div>
                </div>
            </div>
            <div class="gallery-card img-2">
                <div class="card-text">
                    <div class="card-category">Religi</div>
                    <div class="card-title">MESJID<br>RAYA</div>
                </div>
            </div>
            <div class="gallery-card img-3">
                <div class="card-text">
                    <div class="card-category">Sejarah</div>
                    <div class="card-title">MUSEUM<br>TSUNAMI</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    st.stop()

# [CACHING DATA & MODELS]
@st.cache_data(show_spinner=False)
def load_corpus():
    return HybridRetriever("data/konteks_wisata_aceh.json")

@st.cache_resource(show_spinner=False)
def load_qa_models():
    manager = QAModelManager()
    manager.load_models()
    return manager

retriever = load_corpus()
qa_manager = load_qa_models()

# Helper Models Ready
indobert_ready = Path("models/model_indobert").exists()
xlmr_ready = Path("models/model_xlmr").exists()


# [MAIN AREA]
st.markdown("""
<div class="hero-header">
    <div class="hero-badge">Kelompok 5 • USK</div>
    <h1 class="hero-title">🕌 Chatbot Wisata Aceh</h1>
    <p class="hero-subtitle">Sistem Tanya Jawab Otomatis • IndoBERT • XLM-R • TF-IDF+BM25</p>
</div>
""", unsafe_allow_html=True)

if not (indobert_ready and xlmr_ready):
    st.markdown("""
    <div style="background: #FEF3C7; border: 1px solid #F59E0B; border-radius: 10px; padding: 1rem; margin-bottom: 1rem; color: #92400E; display: flex; align-items: center; gap: 8px;">
        <span style="font-size: 1.2rem;">⚠️</span> Model AI belum tersedia. Menggunakan fallback baseline TF-IDF saja.
    </div>
    """, unsafe_allow_html=True)

tab1, tab2 = st.tabs(["💬  Tanya Jawab", "📊  Analisis & Evaluasi"])

with tab1:
    col_input, col_btn = st.columns([5, 1])
    
    with col_input:
        st.markdown('<div class="search-wrapper">', unsafe_allow_html=True)
        user_q = st.text_input(
            "Tanya tentang Wisata Aceh:", 
            value=st.session_state.input_question,
            placeholder="Contoh: Di mana Masjid Raya Baiturrahman terletak?",
            label_visibility="collapsed",
            key="user_query_input"
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        if not st.session_state.user_query_input and not st.session_state.history_qa:
            st.markdown("""
            <style>
            .sug-container .stButton > button {
                background: transparent !important;
                border: none !important;
                box-shadow: none !important;
                color: #4B5563 !important;
                text-align: left !important;
                justify-content: flex-start !important;
                padding: 8px 12px !important;
                font-size: 0.95rem !important;
                border-radius: 8px !important;
                transition: 0.2s;
            }
            .sug-container .stButton > button:hover {
                background: #F3F4F6 !important;
                color: #0B4F4A !important;
            }
            .sug-wrapper {
                background: white;
                border: 1px solid #E5E7EB;
                border-radius: 12px;
                padding: 8px;
                margin-top: -10px;
                margin-bottom: 20px;
                box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
            }
            </style>
            """, unsafe_allow_html=True)
            
            st.markdown('<div class="sug-wrapper sug-container">', unsafe_allow_html=True)
            if st.button("🔍 Di mana Masjid Raya Baiturrahman terletak?", use_container_width=True):
                st.session_state.input_question = "Di mana Masjid Raya Baiturrahman terletak?"
                st.session_state.trigger_search = True
                st.rerun()
            if st.button("🔍 Kapan Museum Tsunami Aceh diresmikan?", use_container_width=True):
                st.session_state.input_question = "Kapan Museum Tsunami Aceh diresmikan?"
                st.session_state.trigger_search = True
                st.rerun()
            if st.button("🔍 Apa yang terkenal dari Kopi Gayo?", use_container_width=True):
                st.session_state.input_question = "Apa yang terkenal dari Kopi Gayo?"
                st.session_state.trigger_search = True
                st.rerun()
            if st.button("🔍 Bagaimana cara menuju Pulau Weh?", use_container_width=True):
                st.session_state.input_question = "Bagaimana cara menuju Pulau Weh?"
                st.session_state.trigger_search = True
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)
        
    with col_btn:
        st.markdown('<div style="height: 1.5rem;"></div>', unsafe_allow_html=True)
        search_clicked = st.button("🔍 Cari", type="primary", use_container_width=True)
        
    if search_clicked or st.session_state.trigger_search:
        pertanyaan = st.session_state.user_query_input if search_clicked else st.session_state.input_question
        
        if pertanyaan:
            st.session_state.input_question = pertanyaan
            st.session_state.trigger_search = False
            
            progress_placeholder = st.empty()
            
            # Step 1: Retrieval
            progress_placeholder.markdown('<div class="step-active">[⟳] Mencari paragraf relevan...</div>', unsafe_allow_html=True)
            hasil_retrieval = retriever.retrieve(pertanyaan, k=5)
            
            if not hasil_retrieval:
                st.warning("Tidak ditemukan informasi yang relevan.")
                progress_placeholder.empty()
            else:
                progress_placeholder.markdown('<div class="step-done">[✓] Pencarian paragraf selesai.</div><div class="step-active">[⟳] Model sedang menganalisis (IndoBERT & XLM-R)...</div>', unsafe_allow_html=True)
                
                with st.expander("📚 Sumber Pengetahuan Ditemukan", expanded=True):
                    for i in range(min(3, len(hasil_retrieval))):
                        score, ctx = hasil_retrieval[i]
                        judul = ctx.get('nama', ctx.get('judul', 'Tanpa Judul'))
                        kabupaten = ctx.get('daerah', ctx.get('kabupaten', 'Aceh'))
                        cuplikan = ctx.get('konteks_asli', ctx.get('konteks', ''))[:120] + "..."
                        
                        st.markdown(f"""
                        <div class="retrieval-card">
                            <div class="retrieval-header">
                                <div class="retrieval-title">
                                    <span class="retrieval-rank">{i+1}</span> {judul} • {kabupaten}
                                </div>
                                <div class="retrieval-score">Skor: {score:.3f}</div>
                            </div>
                            <div class="retrieval-snippet">{cuplikan}</div>
                        </div>
                        """, unsafe_allow_html=True)
                
                st.markdown("""
                <div class="aceh-divider">
                  <span class="divider-line"></span>
                  <span class="divider-ornament">◆</span>
                  <span class="divider-line"></span>
                </div>
                """, unsafe_allow_html=True)
                
                best_ctx_dict = hasil_retrieval[0][1]
                best_context = best_ctx_dict.get('konteks_asli', best_ctx_dict.get('konteks', ''))
                
                def run_indobert(): return qa_manager.answer_indobert(pertanyaan, best_context)
                def run_xlmr(): return qa_manager.answer_xlmr(pertanyaan, best_context)
                def run_tfidf(): return qa_manager.answer_tfidf(pertanyaan, retriever)
                
                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                    f_indo = executor.submit(run_indobert)
                    f_xlm = executor.submit(run_xlmr)
                    f_tf = executor.submit(run_tfidf)
                    
                    ans_indobert = f_indo.result()
                    ans_xlmr = f_xlm.result()
                    ans_tfidf = f_tf.result()
                    
                progress_placeholder.markdown('<div class="step-done">[✓] Analisis model selesai.</div><div class="step-active">[⟳] Menyempurnakan jawaban dengan AI...</div>', unsafe_allow_html=True)
                
                raw_ans = ans_indobert['answer']
                polished_ans = polish_answer(raw_ans, pertanyaan, best_context)
                
                progress_placeholder.empty()
                
                judul_sumber = best_ctx_dict.get('nama', best_ctx_dict.get('judul', 'Sumber Teratas'))
                kab_sumber = best_ctx_dict.get('daerah', best_ctx_dict.get('kabupaten', 'Aceh'))
                
                st.markdown(f"""
                <div class="main-answer-box">
                    <div class="main-answer-title"><span style="font-size:1.5rem;">✨</span> JAWABAN TERBAIK</div>
                    <div class="main-answer-text">{polished_ans}</div>
                    <div class="main-answer-source">Sumber: {judul_sumber} • {kab_sumber}</div>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("#### ⚖️ Perbandingan Jawaban Model")
                c1, c2, c3 = st.columns(3)
                
                with c1:
                    st.markdown(f"""
                    <div class="model-card card-tfidf">
                        <div class="model-name">🔵 TF-IDF + BM25 (Baseline)</div>
                        <div class="model-answer">{ans_tfidf['answer']}</div>
                        <div class="model-confidence">Relevansi: {ans_tfidf['score']:.4f}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                with c2:
                    st.markdown(f"""
                    <div class="model-card card-indobert">
                        <div class="model-name">🟢 IndoBERT (Fine-Tuned)</div>
                        <div class="model-answer">{ans_indobert['answer']}</div>
                        <div class="model-confidence">Confidence: {ans_indobert['score']:.4f}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                with c3:
                    st.markdown(f"""
                    <div class="model-card card-xlmr">
                        <div class="model-name">🟠 XLM-R (Fine-Tuned)</div>
                        <div class="model-answer">{ans_xlmr['answer']}</div>
                        <div class="model-confidence">Confidence: {ans_xlmr['score']:.4f}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                st.markdown("<br>", unsafe_allow_html=True)
                
                with st.expander("📖 Lihat Konteks Lengkap"):
                    hl_context = highlight_keywords(best_context, pertanyaan)
                    kategori = ", ".join(best_ctx_dict.get('kategori', []))
                    st.markdown(f"**Metadata:** {judul_sumber} | {kab_sumber} | {kategori}")
                    st.markdown(f"<div style='line-height:1.6; color:#1C1917;'>{hl_context}</div>", unsafe_allow_html=True)
                    
                st.session_state.history_qa.insert(0, pertanyaan)
                st.session_state.history_qa = list(dict.fromkeys(st.session_state.history_qa))
                if len(st.session_state.history_qa) > 5:
                    st.session_state.history_qa = st.session_state.history_qa[:5]
        
    elif not st.session_state.input_question:
        st.markdown("""
        <div style="text-align: center; padding: 4rem 2rem; color: #78716C;">
            <div style="font-size: 4rem; margin-bottom: 1rem;">🗺️</div>
            <h3 style="font-weight: 600; color: #1C1917;">Ketik pertanyaan wisata Aceh di atas untuk memulai</h3>
            <p>Atau pilih dari contoh pertanyaan di panel sebelah kiri.</p>
        </div>
        """, unsafe_allow_html=True)

    if st.session_state.history_qa:
        st.markdown("""
        <div class="aceh-divider">
          <span class="divider-line"></span>
          <span class="divider-ornament">◆</span>
          <span class="divider-line"></span>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("#### 🕐 Riwayat Pencarian")
        for h_q in st.session_state.history_qa:
            if st.button(h_q, key=f"hist_{h_q}", help="Klik untuk mencari lagi", use_container_width=True):
                st.session_state.input_question = h_q
                st.session_state.trigger_search = True
                st.rerun()

with tab2:
    st.markdown("### 📊 Perbandingan Performa Model")
    st.caption("Evaluasi pada data test corpus Wisata Aceh • Metrik: Exact Match & F1-Score")
    
    eval_path = Path("results/evaluasi_final.json")
    if eval_path.exists():
        try:
            with open(eval_path, "r", encoding="utf-8") as f:
                eval_data = json.load(f)
            
            if "results" in eval_data:
                df_eval = pd.DataFrame(eval_data["results"])
                df_eval["EM (%)"] = df_eval["em"] * 100
                df_eval["F1 (%)"] = df_eval["f1"] * 100
                
                m_cols = st.columns(len(df_eval))
                for i, row in df_eval.iterrows():
                    with m_cols[i]:
                        st.metric(f"Model {row['model'].upper()} EM", f"{row['EM (%)']:.2f}%", f"F1: {row['F1 (%)']:.2f}%")
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                df_melt = pd.melt(df_eval, id_vars=['model'], value_vars=['EM (%)', 'F1 (%)'], var_name='Metric', value_name='Score')
                fig = px.bar(
                    df_melt, x='model', y='Score', color='Metric', barmode='group',
                    text_auto='.1f',
                    color_discrete_map={'EM (%)': '#0B4F4A', 'F1 (%)': '#D4A843'},
                    title="Exact Match & F1-Score per Model",
                    template="plotly_white"
                )
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)', 
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_family="Plus Jakarta Sans",
                    title_font_family="Plus Jakarta Sans",
                    title_font_weight="bold"
                )
                fig.update_traces(textfont_size=12, textangle=0, textposition="outside", cliponaxis=False)
                st.plotly_chart(fig, use_container_width=True)
                
        except Exception as e:
            st.warning(f"Gagal load visualisasi evaluasi: {e}")
    else:
        st.info("File hasil evaluasi belum tersedia.")
        
    st.markdown("""
    <div class="aceh-divider">
      <span class="divider-line"></span>
      <span class="divider-ornament">◆</span>
      <span class="divider-line"></span>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📚 Statistik Corpus Wisata Aceh")
    corpus_path = Path("data/konteks_wisata_aceh.json")
    if corpus_path.exists():
        try:
            with open(corpus_path, "r", encoding="utf-8") as f:
                corpus = json.load(f)
            
            df_c = pd.DataFrame(corpus)
            
            total_paragraf = len(corpus)
            total_destinasi = df_c['nama'].nunique() if 'nama' in df_c else len(corpus)
            total_kab = df_c['daerah'].nunique() if 'daerah' in df_c else 0
            
            kategori_list = []
            if 'kategori' in df_c.columns:
                for k in df_c['kategori']:
                    if isinstance(k, list):
                        kategori_list.extend(k)
                    elif isinstance(k, str):
                        kategori_list.append(k)
            total_kategori = len(set(kategori_list))
            
            cc1, cc2, cc3, cc4 = st.columns(4)
            cc1.metric("Total Paragraf", total_paragraf)
            cc2.metric("Destinasi Unik", total_destinasi)
            cc3.metric("Kabupaten Tercakup", total_kab)
            cc4.metric("Kategori Wisata", total_kategori)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            ch1, ch2 = st.columns(2)
            with ch1:
                if kategori_list:
                    kat_counts = pd.Series(kategori_list).value_counts().reset_index()
                    kat_counts.columns = ['Kategori', 'Jumlah']
                    fig_pie = px.pie(
                        kat_counts.head(8), names='Kategori', values='Jumlah',
                        title='Distribusi Top 8 Kategori Wisata',
                        color_discrete_sequence=['#0B4F4A','#0D9488','#059669','#D4A843','#6366F1','#F59E0B'],
                        hole=0.4
                    )
                    fig_pie.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_family="Plus Jakarta Sans")
                    st.plotly_chart(fig_pie, use_container_width=True)
            
            with ch2:
                if 'daerah' in df_c.columns:
                    daerah_counts = df_c['daerah'].value_counts().head(10).reset_index()
                    daerah_counts.columns = ['Kabupaten', 'Jumlah']
                    fig_bar = px.bar(
                        daerah_counts, y='Kabupaten', x='Jumlah', orientation='h',
                        title='Top 10 Daerah/Kabupaten Terbanyak',
                        color_discrete_sequence=['#0D9488']
                    )
                    fig_bar.update_layout(yaxis={'categoryorder':'total ascending'}, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_family="Plus Jakarta Sans")
                    st.plotly_chart(fig_bar, use_container_width=True)
                    
        except Exception as e:
            st.warning("Gagal load corpus stats.")
            
    st.markdown("### 🔍 Detail Prediksi Model")
    model_tabs = st.tabs(["IndoBERT", "XLM-R", "TF-IDF"])
    
    paths = [
        ("IndoBERT", "results/predictions_indobert.json", model_tabs[0]),
        ("XLM-R", "results/predictions_xlmr.json", model_tabs[1]),
        ("TF-IDF", "results/predictions_tfidf.json", model_tabs[2])
    ]
    
    for m_name, path, tab_obj in paths:
        with tab_obj:
            p = Path(path)
            if p.exists():
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        preds = json.load(f)
                    df_p = pd.DataFrame(preds)
                    st.dataframe(
                        df_p.style.apply(lambda x: ['background: #D1FAE5' if v == 1 else '' for v in x], subset=['em']),
                        use_container_width=True,
                        hide_index=True
                    )
                except Exception:
                    st.info(f"Data prediksi {m_name} gagal diload.")
            else:
                st.info(f"File {path} belum ada.")
