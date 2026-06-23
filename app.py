# app.py
# Aplikasi utama Streamlit Loka & Go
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

from datetime import datetime
# Import Module Lokal
from retriever import HybridRetriever
from qa_models import QAModelManager
from groq_polish import polish_answer
from utils import highlight_keywords

# Load Environment Variables
load_dotenv()

# [PAGE CONFIG]
st.set_page_config(
    page_title="Loka & Go",
    page_icon="static/Logo.png",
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
        
        div[data-testid="stButton"] > button {
            background: linear-gradient(135deg, #0B4F4A, #0D9488) !important;
            color: white !important;
            border-radius: 50px !important;
            padding: 0.8rem 2.5rem !important;
            font-size: 1.1rem !important;
            font-weight: 800 !important;
            box-shadow: 0 8px 25px rgba(11,79,74,0.3) !important;
            border: 2px solid #0D9488 !important;
            transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275) !important;
            position: relative;
            z-index: 1;
            width: auto !important;
            display: inline-block !important;
        }
        div[data-testid="stButton"] > button:hover {
            transform: translateY(-6px) scale(1.03) !important;
            box-shadow: 0 20px 40px rgba(11,79,74,0.6) !important;
            background: linear-gradient(135deg, #0D9488, #0B4F4A) !important;
            color: white !important;
            border-color: #0D9488 !important;
        }
        
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div style="display: flex; align-items: center; margin-top: -2rem; margin-bottom: 2rem;">
        <img src="app/static/Logo.png" style="width: 50px; height: 50px; margin-right: 15px; border-radius: 50%;">
        <span style="font-size: 1.5rem; font-weight: 800; color: white; letter-spacing: 1px;">Loka & Go</span>
    </div>

    <div style='height: 4vh;'></div>""", unsafe_allow_html=True)
    c_left, c_right = st.columns([1.1, 1])
    
    with c_left:
        st.markdown('<div class="landing-title">JELAJAHI<br>PESONA ACEH</div>', unsafe_allow_html=True)
        st.markdown('<div class="landing-quote">"Temukan destinasi baru, pengalaman tak terlupakan & petualangan tanpa batas"</div>', unsafe_allow_html=True)
        st.markdown('<div class="landing-desc">Chatbot berbasis NLP yang membantu menemukan informasi dan rekomendasi destinasi wisata di Aceh secara cepat dan interaktif.</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="landing-btn-container">', unsafe_allow_html=True)
        if st.button("MULAI EKSPLORASI"):
            st.session_state.page = 'chat'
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



def render_eval_page():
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

def render_chat_page():
    import os
    print(f"[DEBUG] GROQ_API_KEY ada: {'GROQ_API_KEY' in os.environ}")
    print(f"[DEBUG] GROQ_API_KEY value: {os.environ.get('GROQ_API_KEY','KOSONG')[:10]}...")
    if 'messages' not in st.session_state:
        st.session_state.messages = [{
            "role": "assistant",
            "content": (
                "Halo! 👋 Saya **Loka & Go**.\n\n"
                "Tanyakan apa saja seputar destinasi wisata di Aceh — "
                "pantai, gunung, kuliner, sejarah, hingga rute perjalanan. "
                "Saya akan menjawab menggunakan tiga model sekaligus dan "
                "membandingkan hasilnya untuk kamu.\n\n"
                "Mau mulai dari mana? 🗺️"
            ),
            "timestamp": datetime.now().strftime("%H:%M"),
            "details": None
        }]
    if 'is_processing' not in st.session_state:
        st.session_state.is_processing = False
    if 'suggested_q' not in st.session_state:
        st.session_state.suggested_q = ""

    st.markdown('''
    <style>
    .chat-page-wrapper {
        max-width: 820px;
        margin: 0 auto;
        display: flex;
        flex-direction: column;
        height: calc(100vh - 80px);
        padding: 0 1rem;
    }
    .chat-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.85rem 1.25rem;
        background: white;
        border: 1px solid #E8E2D9;
        border-radius: 16px;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    .btn-back {
        background: transparent !important;
        border: 1.5px solid #E8E2D9 !important;
        border-radius: 8px !important;
        padding: 6px 14px !important;
        font-size: 0.85rem !important;
        color: #1C1917 !important;
        cursor: pointer !important;
        min-height: 0 !important;
        height: auto !important;
        line-height: normal !important;
        transition: all 0.2s !important;
    }
    .btn-back:hover { background: #FDFAF5 !important; }
    
    .btn-clear {
        background: transparent !important;
        border: 1.5px solid #E8E2D9 !important;
        border-radius: 8px !important;
        padding: 6px 10px !important;
        font-size: 0.85rem !important;
        color: #1C1917 !important;
        cursor: pointer !important;
        min-height: 0 !important;
        height: auto !important;
        line-height: normal !important;
        transition: all 0.2s !important;
    }
    .btn-clear:hover { background: #FEF2F2 !important; border-color: #FCA5A5 !important; }
    
    .bot-identity {
        flex: 1;
        text-align: center;
    }
    .bot-name {
        font-weight: 700;
        color: #0B4F4A;
        font-size: 1rem;
    }
    .bot-status {
        font-size: 0.72rem;
        color: #059669;
    }
    .bot-status span { color: #78716C; }
    
    .chat-area {
        flex: 1;
        overflow-y: auto;
        padding: 1rem 0.5rem;
        display: flex;
        flex-direction: column;
        gap: 1rem;
        background: #FDFAF5;
        border: 1px solid #E8E2D9;
        border-radius: 16px;
        margin-bottom: 0.75rem;
        min-height: 400px;
    }
    .chat-area::-webkit-scrollbar { width: 3px; }
    .chat-area::-webkit-scrollbar-thumb { background: #D4A843; border-radius: 4px; }
    .chat-area::-webkit-scrollbar-track { background: transparent; }
    
    .bubble-system {
        background: #F3F4F6;
        border-radius: 20px;
        padding: 0.45rem 1rem;
        font-size: 0.78rem;
        color: #78716C;
        text-align: center;
        margin: 0 auto;
        max-width: 60%;
    }
    
    .row-user {
        display: flex;
        justify-content: flex-end;
        align-items: flex-end;
        gap: 8px;
    }
    .bubble-user {
        background: linear-gradient(135deg, #0B4F4A, #0D9488);
        color: white;
        border-radius: 18px 18px 4px 18px;
        padding: 0.7rem 1.1rem;
        width: fit-content;
        max-width: 100%;
        font-size: 0.93rem;
        line-height: 1.55;
        box-shadow: 0 2px 10px rgba(11,79,74,0.22);
    }
    .avatar-user {
        width: 30px;
        height: 30px;
        border-radius: 50%;
        background: #E8E2D9;
        font-size: 0.9rem;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .bubble-time {
        font-size: 0.62rem;
        color: #78716C;
        text-align: right;
        margin-top: 3px;
    }
    
    .row-bot {
        display: flex;
        justify-content: flex-start;
        align-items: flex-start;
        gap: 8px;
    }
    .avatar-bot {
        width: 36px;
        height: 36px;
        border-radius: 50%;
        background: transparent;
        font-size: 1rem;
        border: none;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .bubble-bot {
        background: white;
        border: 1px solid #E8E2D9;
        border-radius: 4px 18px 18px 18px;
        padding: 0.9rem 1.15rem;
        max-width: 78%;
        font-size: 0.93rem;
        line-height: 1.65;
        color: #1C1917;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    .bubble-bot p { margin-top:0; margin-bottom: 0.5rem; }
    .bubble-bot p:first-child { font-weight: 500; }
    .bubble-bot p:last-child { margin-bottom: 0; }
    .bubble-bot strong { color: #0D9488; }
    
    .source-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 5px;
        margin-top: 10px;
        padding-top: 10px;
        border-top: 1px solid #F0F0F0;
    }
    .source-chip {
        background: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-radius: 20px;
        padding: 2px 9px;
        font-size: 0.7rem;
        color: #16A34A;
        display: inline-flex;
        align-items: center;
        gap: 3px;
    }
    
    .model-panel {
        background: #F8FFFE;
        border: 1px solid #E0F2F1;
        border-radius: 10px;
        padding: 0.75rem;
        margin-top: 0.75rem;
        font-size: 0.82rem;
    }
    .model-row {
        display: flex;
        align-items: flex-start;
        gap: 8px;
        padding: 5px 0;
        border-bottom: 1px solid #F5F5F5;
    }
    .model-row:last-child { border-bottom: none; }
    .pill-tfidf { background: #EEF2FF; color: #4F46E5; }
    .pill-indobert { background: #F0FDF4; color: #16A34A; }
    .pill-xlmr { background: #FFFBEB; color: #D97706; }
    .pill-tfidf, .pill-indobert, .pill-xlmr {
        border-radius: 6px;
        padding: 2px 7px;
        font-size: 0.7rem;
        font-weight: 600;
        flex-shrink: 0;
    }
    .model-ans-text { flex: 1; color: #1C1917; line-height: 1.4; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; text-overflow: ellipsis; }
    .model-score { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #78716C; flex-shrink: 0; }
    
    .typing-bubble {
        background: white;
        border: 1px solid #E8E2D9;
        border-radius: 4px 18px 18px 18px;
        padding: 0.9rem 1.15rem;
        display: flex;
        align-items: center;
        gap: 4px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    .typing-bubble .dot {
        width: 8px; height: 8px; border-radius: 50%; background: #0D9488;
        animation: bounce 1.4s infinite ease-in-out both;
    }
    .typing-bubble .dot:nth-child(1) { animation-delay: 0s; }
    .typing-bubble .dot:nth-child(2) { animation-delay: 0.18s; }
    .typing-bubble .dot:nth-child(3) { animation-delay: 0.36s; }
    @keyframes bounce {
        0%, 60%, 100% { transform: translateY(0); opacity: 1; }
        30% { transform: translateY(-6px); opacity: 0.6; }
    }
    
    .quick-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-bottom: 0.6rem;
    }
    .quick-chips .stButton > button {
        background: white !important;
        border: 1.5px solid #E8E2D9 !important;
        border-radius: 20px !important;
        padding: 5px 13px !important;
        font-size: 0.8rem !important;
        color: #1C1917 !important;
        cursor: pointer !important;
        transition: all 0.15s !important;
        min-height: 0 !important;
        height: auto !important;
        line-height: normal !important;
    }
    .quick-chips .stButton > button:hover {
        background: #F0FDF4 !important;
        border-color: #0D9488 !important;
        color: #0B4F4A !important;
    }
    
  [data-testid="stChatInput"] > div {
      border: 1.5px solid #E8E2D9 !important;
      border-radius: 14px !important;
      background: white !important;
  }
  [data-testid="stChatInput"] > div:focus-within {
      border-color: #0D9488 !important;
      box-shadow: 0 0 0 3px rgba(13,148,136,0.1) !important;
  }
  /* Hapus border merah bawaan Streamlit */
  [data-testid="stChatInput"] > div[data-focus="true"] {
      border-color: #0D9488 !important;
  }
  [data-baseweb="textarea"] {
      border-color: #E8E2D9 !important;
  }
  [data-baseweb="textarea"]:focus-within {
      border-color: #0D9488 !important;
  }
  div.bubble-bot {
      box-sizing: border-box !important;
      max-width: 100% !important;
  }
  div.bubble-bot.has-table {
      min-width: 450px;
  }
    </style>
    ''', unsafe_allow_html=True)

    st.markdown('<div class="chat-page-wrapper">', unsafe_allow_html=True)
    
    st.markdown('<div class="chat-topbar">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 4, 1])
    with c1:
        if st.button("← Kembali", key="btn_back"):
            st.session_state.page = "landing"
            st.rerun()
    with c2:
        st.markdown('''
        <div class="bot-identity">
            <div class="bot-name"><img src="app/static/Logo.png" style="width: 24px; height: 24px; vertical-align: middle; margin-right: 6px; margin-top: -3px;"> Loka & Go</div>
            <div class="bot-status">● Online <span>• Siap menjawab pertanyaan wisata Aceh</span></div>
        </div>
        ''', unsafe_allow_html=True)
    with c3:
        if st.button("🗑️", key="btn_clear"):
            st.session_state.messages = [{
                "role": "assistant",
                "content": (
                    "Halo! 👋 Saya **Loka & Go**.\n\n"
                    "Tanyakan apa saja seputar destinasi wisata di Aceh — "
                    "pantai, gunung, kuliner, sejarah, hingga rute perjalanan. "
                    "Saya akan menjawab menggunakan tiga model sekaligus dan "
                    "membandingkan hasilnya untuk kamu.\n\n"
                    "Mau mulai dari mana? 🗺️"
                ),
                "timestamp": datetime.now().strftime("%H:%M"),
                "details": None
            }]
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)
    
    import re
    chat_html = '<div class="chat-area">'
    for msg in st.session_state.messages:
        if msg["role"] == "system":
            chat_html += f'<div class="bubble-system">{msg["content"]}</div>'
        elif msg["role"] == "user":
            chat_html += f'''<div class="row-user">
    <div style="max-width: 75%; display: flex; flex-direction: column; align-items: flex-end;">
        <div class="bubble-user">{msg["content"]}</div>
        <div class="bubble-time">{msg["timestamp"]}</div>
    </div>
    <div class="avatar-user">👤</div>
</div>'''
        elif msg["role"] == "assistant":
            content = re.sub(r'\*\*(.*?)\*\*', r'<strong style="color:#0D9488">\1</strong>', msg["content"])
            content = content.replace('\n\n', '</p><p>').replace('\n', '<br>')
            content = f'<p>{content}</p>'
            
            details_html = ""
            if msg.get("details"):
                det = msg["details"]
                semua_sources = det.get("sources", [])
                sources_filtered = [
                    s for s in semua_sources
                    if s.get("ret_score", 0) > 0.15
                ]
                seen = set()
                sources_unique = []
                for s in sources_filtered:
                    judul = s.get("judul", s.get("nama", "Sumber"))
                    if judul not in seen:
                        seen.add(judul)
                        sources_unique.append(s)
                
                sources = sources_unique[:3] if sources_unique else semua_sources[:1]

                if sources:
                    details_html += '<div class="source-chips">'
                    for s in sources:
                        judul = s.get('nama', s.get('judul', 'Sumber'))
                        if len(judul) > 25:
                            judul = judul[:25] + "..."
                        safe_title = s.get('nama', s.get('judul', 'Sumber')).replace('"', '&quot;')
                        details_html += f'<div class="source-chip" title="{safe_title}">📑 {judul}</div>'
                    details_html += '</div>'
                
                if "tfidf" in det and "indobert" in det and "xlmr" in det:
                    ans_tf = det["tfidf"]["answer"]
                    ans_ib = det["indobert"]["answer"]
                    ans_xl = det["xlmr"]["answer"]
                    
                    if len(ans_ib) > 80: ans_ib = ans_ib[:80] + "..."
                    if len(ans_xl) > 80: ans_xl = ans_xl[:80] + "..."
                    
                    details_html += f'''
<table style="min-width:450px; width:100%; border-collapse:collapse; font-size:0.82rem; margin-top:0.75rem; background:#F8FFFE; border-radius:10px; overflow:hidden; border:1px solid #E0F2F1">
  <colgroup>
    <col style="width:80px">
    <col style="width:auto">
    <col style="width:55px">
  </colgroup>
  <tr style="border-bottom:1px solid #EEF2F0">
    <td style="padding:8px 10px; vertical-align:top">
      <span style="background:#EEF2FF; color:#4F46E5; border-radius:5px; padding:2px 7px; font-size:0.7rem; font-weight:600; white-space:nowrap">TF-IDF</span>
    </td>
    <td style="padding:8px 10px; color:#1C1917; line-height:1.45; vertical-align:top; word-break:break-word; max-width:0">
      {ans_tf}
    </td>
    <td style="padding:8px 10px; color:#78716C; font-family:'JetBrains Mono',monospace; font-size:0.72rem; text-align:right; vertical-align:top; white-space:nowrap">
      {det["tfidf"]["score"]:.3f}
    </td>
  </tr>
  <tr style="border-bottom:1px solid #EEF2F0">
    <td style="padding:8px 10px; vertical-align:top">
      <span style="background:#F0FDF4; color:#16A34A; border-radius:5px; padding:2px 7px; font-size:0.7rem; font-weight:600; white-space:nowrap">IndoBERT</span>
    </td>
    <td style="padding:8px 10px; color:#1C1917; line-height:1.45; vertical-align:top; word-break:break-word; max-width:0">
      {ans_ib}
    </td>
    <td style="padding:8px 10px; color:#78716C; font-family:'JetBrains Mono',monospace; font-size:0.72rem; text-align:right; vertical-align:top; white-space:nowrap">
      {det["indobert"]["score"]:.3f}
    </td>
  </tr>
  <tr>
    <td style="padding:8px 10px; vertical-align:top">
      <span style="background:#FFFBEB; color:#D97706; border-radius:5px; padding:2px 7px; font-size:0.7rem; font-weight:600; white-space:nowrap">XLM-R</span>
    </td>
    <td style="padding:8px 10px; color:#1C1917; line-height:1.45; vertical-align:top; word-break:break-word; max-width:0">
      {ans_xl}
    </td>
    <td style="padding:8px 10px; color:#78716C; font-family:'JetBrains Mono',monospace; font-size:0.72rem; text-align:right; vertical-align:top; white-space:nowrap">
      {det["xlmr"]["score"]:.3f}
    </td>
  </tr>
</table>'''

            bubble_class = "bubble-bot"
            if msg.get("details") and "tfidf" in msg.get("details", {}):
                bubble_class += " has-table"
                
            chat_html += f'''<div class="row-bot">
    <div class="avatar-bot" style="overflow:hidden; padding:2px;"><img src="app/static/Logo.png" style="width:100%; height:100%; object-fit:contain;"></div>
    <div style="max-width: 85%;">
        <div class="{bubble_class}">{content}{details_html}</div>
        <div class="bubble-time" style="text-align:left;">{msg["timestamp"]}</div>
    </div>
</div>'''

    if st.session_state.is_processing:
        chat_html += '''<div class="row-bot">
    <div class="avatar-bot" style="overflow:hidden; padding:2px;"><img src="app/static/Logo.png" style="width:100%; height:100%; object-fit:contain;"></div>
    <div class="typing-bubble">
        <span class="dot"></span>
        <span class="dot"></span>
        <span class="dot"></span>
    </div>
</div>'''
        
    chat_html += '</div>'
    
    st.markdown(chat_html, unsafe_allow_html=True)
    
    st.markdown('''
    <script>
      const chatArea = document.querySelector('.chat-area');
      if (chatArea) chatArea.scrollTop = chatArea.scrollHeight;
    </script>
    ''', unsafe_allow_html=True)
    
    if len(st.session_state.messages) <= 2:
        st.markdown('<div class="quick-chips">', unsafe_allow_html=True)
        q_cols = st.columns([1,1,1,1,1])
        chips = ["Pantai terbaik di Sabang?", "Apa itu Kopi Gayo?", "Lokasi Mesjid Raya Baiturrahman?", "Wisata alam Aceh Tengah?", "Makanan khas Aceh?"]
        for col, chip in zip(q_cols, chips):
            with col:
                if st.button(chip, use_container_width=True):
                    st.session_state.suggested_q = chip
                    st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)
    
    user_input = st.chat_input("Tanyakan tentang wisata Aceh...")
    pertanyaan = user_input or st.session_state.suggested_q
    
    if pertanyaan and not st.session_state.is_processing:
        st.session_state.suggested_q = ""
        st.session_state.messages.append({"role": "user", "content": pertanyaan, "timestamp": datetime.now().strftime("%H:%M")})
        st.session_state.is_processing = True
        st.rerun()
        
    if st.session_state.is_processing:
        pertanyaan_terakhir = st.session_state.messages[-1]["content"]
        try:
            top_docs = retriever.retrieve(pertanyaan_terakhir, k=5)
            if not top_docs:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "Maaf, saya tidak menemukan informasi yang relevan di basis data saya.",
                    "timestamp": datetime.now().strftime("%H:%M"),
                    "details": None
                })
            else:
                best_ctx_dict = top_docs[0][1]
                best_context = best_ctx_dict.get('konteks_asli', best_ctx_dict.get('konteks', ''))
                
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                    fut_ib   = ex.submit(qa_manager.answer_indobert,
                                         pertanyaan_terakhir,
                                         best_context)
                    fut_xlmr = ex.submit(qa_manager.answer_xlmr,
                                         pertanyaan_terakhir,
                                         best_context)
                    fut_tf   = ex.submit(qa_manager.answer_tfidf,
                                         pertanyaan_terakhir, retriever)
                    hasil_ib   = fut_ib.result()
                    hasil_xlmr = fut_xlmr.result()
                    hasil_tf   = fut_tf.result()
                  
                print(f"[DEBUG] Memanggil Groq untuk merapikan jawaban IndoBERT: '{hasil_ib['answer']}'")
                jawaban_polish = polish_answer(
                      hasil_ib['answer'],
                      pertanyaan_terakhir,
                      best_context
                )
                print(f"[DEBUG] Hasil Groq: '{jawaban_polish}'")
                
                if (jawaban_polish == hasil_ib['answer'] and len(jawaban_polish.split()) <= 4) or not jawaban_polish:
                    jawaban_polish = f"Berdasarkan informasi yang tersedia: {hasil_xlmr['answer']}"
                    print(f"[DEBUG] Fallback ke XLM-R: '{jawaban_polish}'")
                
                for score, para in top_docs:
                    para['ret_score'] = score
                  
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": jawaban_polish,
                    "timestamp": datetime.now().strftime("%H:%M"),
                    "details": {
                      "tfidf"   : hasil_tf,
                      "indobert": hasil_ib,
                      "xlmr"    : hasil_xlmr,
                      "sources" : [para for _, para in top_docs],
                      "raw_indobert": hasil_ib['answer']
                    }
                })
        except Exception as e:
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"Maaf, model sedang tidak tersedia. (Error: {str(e)})",
                "timestamp": datetime.now().strftime("%H:%M"),
                "details": None
            })
            
        st.session_state.is_processing = False
        st.rerun()

# [MAIN AREA]
if st.session_state.page == 'chat':
    render_chat_page()
elif st.session_state.page == 'evaluasi':
    render_eval_page()
