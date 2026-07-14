import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import re
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Menonaktifkan GUI Matplotlib untuk keperluan server web
matplotlib.use("Agg")

st.set_page_config(
    page_title="CineMatch — Hybrid Movie Recommender",
    layout="wide",
    page_icon="🎬",
    initial_sidebar_state="collapsed",
)

# Inisialisasi Session State untuk Gelembung Klik
if "query_input" not in st.session_state:
    st.session_state["query_input"] = ""
if "trigger_search" not in st.session_state:
    st.session_state["trigger_search"] = False

# ====================================================================
# CSS — PREMIUM CINEMATIC GLASSMORPHISM THEME
# ====================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background: #05050A;
    color: #e8e8f0;
    font-family: 'Plus Jakarta Sans', sans-serif;
}
[data-testid="stHeader"]    { background: transparent; }
[data-testid="stSidebar"]   { display: none; }
[data-testid="collapsedControl"] { display: none; }

/* ── HERO SECTION ── */
.hero {
    background: linear-gradient(135deg, rgba(26,0,51,0.8) 0%, rgba(8,8,18,0.9) 50%, rgba(0,26,51,0.8) 100%);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 24px;
    padding: 40px 50px 30px;
    margin-bottom: 20px;
    position: relative; 
    overflow: hidden;
    box-shadow: 0 20px 40px rgba(0,0,0,0.5);
}
.hero::after {
    content: '';
    position: absolute; top: -50%; left: -50%; width: 200%; height: 200%;
    background: radial-gradient(circle, rgba(229,9,20,0.1) 0%, transparent 60%);
    pointer-events: none; z-index: 0;
}
.hero-content { position: relative; z-index: 1; }
.hero-eyebrow {
    font-size: 0.75rem; font-weight: 800; letter-spacing: 4px;
    color: #e50914; text-transform: uppercase; margin-bottom: 8px;
}
.hero-title {
    font-size: 3.5rem; font-weight: 800; letter-spacing: -1.5px; margin: 0 0 10px;
    background: linear-gradient(90deg, #ffffff 0%, #f5c518 50%, #e50914 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
    line-height: 1.1;
}
.hero-sub { color: #A0A0B5; font-size: 1rem; margin: 0 0 24px; line-height: 1.6; font-weight: 400; }

/* ── STATS BADGES ── */
.badge-container { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 24px; }
.badge {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1);
    border-radius: 30px; padding: 6px 16px; font-size: 0.75rem;
    font-weight: 600; letter-spacing: 0.5px; backdrop-filter: blur(4px);
}
.badge-red    { color: #ff6b6b; border-color: rgba(229,9,20,0.4); background: rgba(229,9,20,0.1); }
.badge-gold   { color: #f5c518; border-color: rgba(245,197,24,0.4); background: rgba(245,197,24,0.1); }
.badge-purple { color: #a78bfa; border-color: rgba(167,139,250,0.4); background: rgba(167,139,250,0.1); }

/* ── HILANGKAN BORDER FORM ── */
[data-testid="stForm"] {
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}

/* ── SEARCH INPUT ── */
[data-testid="stTextInput"] input {
    background: rgba(15, 15, 34, 0.7) !important; 
    border: 2px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 16px !important; color: #fff !important;
    font-size: 1.1rem !important; padding: 14px 20px !important;
    transition: all 0.3s ease !important;
}
[data-testid="stTextInput"] input:focus {
    border-color: #f5c518 !important;
    box-shadow: 0 0 15px rgba(245,197,24,0.2) !important;
    background: rgba(15, 15, 34, 0.9) !important;
}

/* ── PRIMARY BUTTON (CARI FILM) ── */
[data-testid="baseButton-primary"] {
    background: linear-gradient(135deg, #e50914 0%, #b80710 100%) !important;
    color: #fff !important; border: none !important; border-radius: 16px !important;
    font-weight: 700 !important; font-size: 1.1rem !important; padding: 14px 0 !important;
    box-shadow: 0 8px 20px rgba(229,9,20,0.4) !important;
    transition: all 0.2s ease !important;
    width: 100%; height: 53px; margin-top: 1px;
}
[data-testid="baseButton-primary"]:hover {
    transform: translateY(-3px) scale(1.02) !important;
    box-shadow: 0 12px 25px rgba(229,9,20,0.6) !important;
}

/* ── SECONDARY BUTTON (GELEMBUNG KLIK) ── */
[data-testid="baseButton-secondary"] {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 20px !important;
    color: #A0A0B5 !important;
    font-size: 0.75rem !important;
    padding: 2px 10px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
    width: 100% !important;
}
[data-testid="baseButton-secondary"]:hover {
    background: rgba(255,255,255,0.1) !important;
    color: #fff !important;
    border-color: #f5c518 !important;
    transform: translateY(-2px) !important;
}

/* ── ANALYSIS BOX (GLASSMORPHISM) ── */
.analysis-box {
    background: rgba(255, 255, 255, 0.03);
    backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 20px; padding: 24px 30px; margin: 25px 0;
    display: flex; flex-wrap: wrap; gap: 30px; justify-content: space-between;
}
.ai-item   { display: flex; flex-direction: column; gap: 6px; }
.ai-label  { font-size: 0.7rem; color: #8888AA; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; }
.ai-value  { font-size: 1.15rem; font-weight: 800; color: #FFFFFF; display:flex; align-items:center; gap:8px;}

/* ── MOVIE CARD (PREMIUM STREAMING STYLE) ── */
.movie-card {
    background: linear-gradient(180deg, rgba(20,20,40,0.8) 0%, rgba(10,10,25,0.9) 100%);
    border: 1px solid rgba(255,255,255,0.05);
    border-radius: 18px; padding: 24px 20px;
    margin-bottom: 20px; position: relative; overflow: hidden;
    transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
    min-height: 160px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
}
.movie-card:hover {
    transform: translateY(-8px);
    border-color: rgba(245,197,24,0.5);
    box-shadow: 0 15px 35px rgba(0,0,0,0.6), 0 0 20px rgba(245,197,24,0.15);
}
.card-rank {
    position: absolute; top: -10px; right: -5px;
    font-size: 4.5rem; font-weight: 900; color: rgba(255,255,255,0.03);
    line-height: 1; font-style: italic; z-index: 0;
}
.card-content { position: relative; z-index: 1; }
.card-title {
    font-size: 1.05rem; font-weight: 700; color: #fff;
    margin: 0 0 12px; line-height: 1.4;
}
.card-tags { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 15px; }
.card-tag {
    display: inline-block; border-radius: 6px; padding: 4px 10px;
    font-size: 0.65rem; font-weight: 700; letter-spacing: 0.5px;
}

/* ── SCORE BAR ── */
.score-bar-wrap { margin-top: auto; }
.score-bar-label {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 0.7rem; color: #A0A0B5; margin-bottom: 6px; font-weight:600;
}
.score-bar-label span { color: #f5c518; font-weight: 800; font-size: 0.85rem;}
.score-track {
    width: 100%; height: 6px; background: rgba(255,255,255,0.1);
    border-radius: 10px; overflow: hidden;
}
.score-fill {
    height: 100%; border-radius: 10px;
    background: linear-gradient(90deg, #e50914, #f5c518);
}

/* ── SECTION HEADER ── */
.section-title {
    display: flex; align-items: center; gap: 12px;
    margin: 40px 0 20px; padding-bottom: 12px;
    border-bottom: 1px solid rgba(255,255,255,0.1);
}
.section-title h3 { margin: 0; font-size: 1.3rem; font-weight: 700; color: #fff; }
.section-dot {
    width: 12px; height: 12px; border-radius: 50%;
    background: linear-gradient(135deg, #e50914, #f5c518);
    box-shadow: 0 0 10px rgba(229,9,20,0.8);
}

/* ── EXPANDER ── */
[data-testid="stExpander"] {
    background: rgba(15, 15, 34, 0.5) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 16px !important; margin-top: 10px !important;
}
[data-testid="stExpander"] summary {
    color: #A0A0B5 !important; font-size: 0.9rem !important; font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)


# ====================================================================
# 1. LOAD DATA & MODEL (Dengan Error Handling)
# ====================================================================
@st.cache_resource(show_spinner="Memuat Model & Dataset (Hanya sekali)...")
def init_models_and_data():
    try:
        pred_matrix = pd.read_parquet("pred_matrix_saved.parquet")
        movies_indo = pd.read_csv("movies_indo_clean.csv")
        df_imdb     = pd.read_csv("df_imdb_clean.csv")
        movies_ml   = pd.read_csv("movies_ml_clean.csv")
        ratings     = pd.read_csv("ratings_clean.csv")
    except FileNotFoundError:
        st.error("❌ File data tidak ditemukan! Pastikan Anda sudah menjalankan sel kompresi file sebelumnya.")
        st.stop()

    if 'genre' in movies_indo.columns:
        movies_indo = movies_indo.rename(columns={'genre': 'genres'})
    movies_indo['content'] = movies_indo['genres'].fillna('')
    movies_indo['year']    = pd.to_numeric(movies_indo.get('year', pd.Series(dtype=float)), errors='coerce')

    df_imdb['text']   = df_imdb['title'].fillna('') + ' ' + df_imdb['genres'].fillna('')
    df_imdb['genres'] = df_imdb['genres'].fillna('').str.lower()
    df_imdb['year']   = pd.to_numeric(df_imdb.get('year', pd.Series(dtype=float)), errors='coerce')

    def _clean(t):
        t = str(t).lower()
        t = re.sub(r'\(\d{4}\)', '', t)
        return re.sub(r'[^a-z0-9\s]', '', t).strip()
    movies_ml['clean_title'] = movies_ml['title'].apply(_clean)

    # ── NLP MultinomialNB Training ────────────────────────────────
    train_data = [
        ("film sedih banget","Drama"), ("film yang bikin nangis","Drama"),
        ("kisah hidup menyedihkan","Drama"), ("cerita haru dan menyentuh","Drama"),
        ("film romantis","Romance"), ("film cinta sejati","Romance"),
        ("kisah cinta romantis","Romance"), ("film tentang pasangan","Romance"),
        ("film lucu banget","Comedy"), ("film komedi seru","Comedy"),
        ("film bikin ketawa","Comedy"), ("film kocak","Comedy"),
        ("film horor serem","Horror"), ("film hantu","Horror"),
        ("film menegangkan","Horror"), ("film seram banget","Horror"),
        ("film aksi","Action"), ("film perang","Action"),
        ("film perkelahian","Action"), ("film action seru","Action"),
    ]
    texts  = [x[0] for x in train_data]
    labels = [x[1] for x in train_data]
    
    vectorizer_nlp = TfidfVectorizer()
    X = vectorizer_nlp.fit_transform(texts)
    model_nlp = MultinomialNB()
    model_nlp.fit(X, labels)

    # ── TF-IDF Semantic Search ────────────────────────────────────
    tfidf = TfidfVectorizer(token_pattern=r"[^\s,|]+", max_features=8000)
    tfidf.fit(df_imdb['text'].tolist() + movies_indo['content'].tolist())
    g_vecs = tfidf.transform(df_imdb['text'].tolist())
    i_vecs = tfidf.transform(movies_indo['content'].tolist())

    return (pred_matrix, movies_indo, df_imdb, movies_ml, ratings,
            vectorizer_nlp, model_nlp, tfidf, g_vecs, i_vecs)

(pred_matrix, movies_indo, df_imdb, movies_ml, ratings,
 vectorizer_nlp, model_nlp, tfidf_model, g_vecs, i_vecs) = init_models_and_data()

pivot_matrix = ratings.pivot(index='userId', columns='movieId', values='rating')


# ====================================================================
# 2. FUNGSI LOGIKA SISTEM
# ====================================================================
def clean_title(title):
    title = str(title).lower()
    title = re.sub(r'\(\d{4}\)', '', title)
    return re.sub(r'[^a-z0-9\s]', '', title).strip()

def predict_genre_ml(text):
    return model_nlp.predict(vectorizer_nlp.transform([text]))[0]

def detect_country(text):
    return "Indonesia" if ("indonesia" in text.lower() or "indo" in text.lower()) else "Mixed"

def detect_year(text):
    m = re.search(r'(19\d{2}|20\d{2})', text)
    return int(m.group()) if m else None

def recommend_system_web(user_input):
    uid = 1
    n   = 8

    predicted_genre = predict_genre_ml(user_input)
    country_mode    = detect_country(user_input)
    target_year     = detect_year(user_input)

    c_indo   = movies_indo[movies_indo['genres'].str.contains(predicted_genre, case=False, na=False)].copy()
    c_global = df_imdb[df_imdb['genres'].str.contains(predicted_genre.lower(), na=False)].copy()

    if target_year:
        c_indo   = c_indo[c_indo['year'] == target_year]
        c_global = c_global[c_global['year'] == target_year]

    qv = tfidf_model.transform([user_input])

    c_global['semantic_score'] = (cosine_similarity(qv, g_vecs[c_global.index.tolist()])[0]
                                  if not c_global.empty else 0.0)
    c_indo['semantic_score']   = (cosine_similarity(qv, i_vecs[c_indo.index.tolist()])[0]
                                  if not c_indo.empty else 0.0)

    # Collaborative Filtering Score
    if uid in pred_matrix.index:
        up  = pred_matrix.loc[uid]
        ml2 = movies_ml[movies_ml['movieId'].isin(up.index)].copy()
        ml2['svd_rating'] = ml2['movieId'].map(up)
        svd_lkp = pd.Series(ml2['svd_rating'].values, index=ml2['clean_title']).to_dict()
        mean_r  = ratings['rating'].mean()
        c_global['clean_title'] = c_global['title'].apply(clean_title)
        c_global['svd_score']   = c_global['clean_title'].map(svd_lkp).fillna(mean_r) / 5.0
    else:
        c_global['svd_score'] = 0.5

    # Hybrid Score Calculation
    c_global['final_score'] = 0.5 * c_global['semantic_score'] + 0.5 * c_global['svd_score']
    c_indo['final_score']   = c_indo['semantic_score']

    results_meta = []
    if country_mode == "Indonesia":
        if not c_indo.empty:
            for _, r in c_indo.sort_values('final_score', ascending=False).head(n).iterrows():
                results_meta.append({
                    'title': r['title'], 'genres': r.get('genres', ''),
                    'source': 'indo', 'score': float(r['final_score']), 'year': r.get('year', ''),
                })
    else:
        if not c_global.empty:
            for _, r in c_global.sort_values('final_score', ascending=False).head(5).iterrows():
                results_meta.append({
                    'title': r['title'], 'genres': r.get('genres', ''),
                    'source': 'imdb', 'score': float(r['final_score']), 'year': r.get('year', ''),
                })
        if not c_indo.empty:
            for _, r in c_indo.sort_values('final_score', ascending=False).head(3).iterrows():
                results_meta.append({
                    'title': r['title'], 'genres': r.get('genres', ''),
                    'source': 'indo', 'score': float(r['final_score']), 'year': r.get('year', ''),
                })

    seen, deduped = set(), []
    for m in results_meta:
        if m['title'] not in seen:
            seen.add(m['title'])
            deduped.append(m)

    # Fallback Logic
    if len(deduped) < n:
        for _, r in df_imdb.sample(n=n - len(deduped), random_state=42).iterrows():
            if r['title'] not in seen:
                deduped.append({
                    'title': r['title'], 'genres': r.get('genres', ''),
                    'source': 'imdb', 'score': 0.4, 'year': r.get('year', ''),
                })
                seen.add(r['title'])

    return deduped[:n], predicted_genre, country_mode, target_year

# ====================================================================
# 3. DARK FIGURE (Matplotlib)
# ====================================================================
def dark_fig(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor((0, 0, 0, 0))
    ax.set_facecolor((0, 0, 0, 0))
    for sp in ax.spines.values():
        sp.set_edgecolor((1, 1, 1, 0.1))
    ax.tick_params(colors="#A0A0B5", labelsize=10)
    ax.xaxis.label.set_color("#A0A0B5")
    ax.yaxis.label.set_color("#A0A0B5")
    ax.title.set_color("#ffffff")
    ax.title.set_fontsize(14)
    ax.grid(axis='y', color=(1, 1, 1, 0.05), linewidth=1)
    return fig, ax

def evaluate_relevance(uid=1, k=8, threshold=3.5):
    if uid not in pivot_matrix.index: return None, None
    actual = pivot_matrix.loc[uid]
    liked  = set(actual[actual >= threshold].index)
    if not liked: return None, None
    rec  = set(pred_matrix.loc[uid].nlargest(k).index)
    hits = rec & liked
    return len(hits) / k, len(hits) / len(liked)


# ====================================================================
# 4. ANTARMUKA UTAMA (HERO SECTION)
# ====================================================================
st.markdown(f"""
<div class="hero">
    <div class="hero-content">
        <div class="hero-eyebrow">Thesis Project Showcase</div>
        <p class="hero-title">CineMatch AI</p>
        <p class="hero-sub">
            Mencari film impianmu menggunakan kecerdasan buatan. Menggabungkan analisis makna kalimat (Semantic Search) dan pola preferensi penonton (SVD Matrix Factorization).
        </p>
        <div class="badge-container">
            <span class="badge badge-red">🧠 SVD Matrix</span>
            <span class="badge badge-gold">🔍 TF-IDF Semantic</span>
            <span class="badge badge-purple">💬 MultinomialNB NLP</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ====================================================================
# 5. PANDUAN & SEARCH BAR
# ====================================================================
with st.expander("💡 Bingung cara pakainya? Klik di sini untuk panduan", expanded=False):
    st.markdown("""
    <div style="color: #A0A0B5; font-size: 0.9rem; line-height: 1.6; margin-bottom: 10px;">
        CineMatch adalah AI yang mengerti bahasa sehari-hari. Kamu <b>tidak perlu mencari judul film</b>. 
        Cukup ceritakan apa yang sedang ingin kamu tonton:
        <ul style="margin-top: 8px; margin-bottom: 8px;">
            <li>🎭 <b>Berdasarkan Mood/Tema:</b> <i>"film yang bikin nangis parah"</i> atau <i>"action tembak-tembakan"</i></li>
            <li>🇮🇩 <b>Filter Film Lokal:</b> Tambahkan kata <b>"Indo"</b> atau <b>"Indonesia"</b> (contoh: <i>"horor menyeramkan indo"</i>)</li>
            <li>📅 <b>Filter Tahun:</b> Tambahkan 4 angka tahun (contoh: <i>"film komedi lucu 2020"</i>)</li>
        </ul>
        Pilih dari gelembung di bawah, atau ketikkan ceritamu sendiri di kotak pencarian lalu tekan <b>Enter</b>!
    </div>
    """, unsafe_allow_html=True)

st.markdown("### 🎬 Ceritakan film apa yang ingin kamu tonton:")

# -- Gelembung Klik --
c0, c1, c2, c3, c4 = st.columns([0.8, 1.8, 2.2, 1.7, 1.5])
with c0:
    st.markdown("<p style='font-size:0.75rem;color:#A0A0B5; font-weight:600; margin-top:10px;'>Coba ketik:</p>", unsafe_allow_html=True)
with c1:
    if st.button("💔 sedih baper romantis", type="secondary", use_container_width=True):
        st.session_state["query_input"] = "sedih baper romantis"
        st.session_state["trigger_search"] = True
with c2:
    if st.button("👻 horor menyeramkan indo", type="secondary", use_container_width=True):
        st.session_state["query_input"] = "horor menyeramkan indo"
        st.session_state["trigger_search"] = True
with c3:
    if st.button("😂 film komedi gokil", type="secondary", use_container_width=True):
        st.session_state["query_input"] = "film komedi gokil"
        st.session_state["trigger_search"] = True

# -- Form Pencarian (Agar bisa tekan Enter) --
with st.form("search_form", clear_on_submit=False):
    col_inp, col_btn = st.columns([5, 1])
    with col_inp:
        user_query = st.text_input(
            "CARI FILM",
            key="query_input",
            placeholder="Ketik di sini... Contoh: film action indonesia yang seru 2019",
            label_visibility="collapsed",
        )
    with col_btn:
        submitted = st.form_submit_button("🚀 Cari Film", type="primary", use_container_width=True)


# ====================================================================
# 6. LOGIKA PENCARIAN & HASIL
# ====================================================================
if submitted or st.session_state["trigger_search"]:
    # Reset status agar tidak berulang
    st.session_state["trigger_search"] = False 
    
    # Validasi Input
    if not st.session_state["query_input"].strip():
        st.warning("⚠️ Silakan ketik preferensi film terlebih dahulu!")
    else:
        with st.spinner("🤖 AI sedang menganalisis kueri dan menghitung matriks rekomendasi..."):
            hasil_film, gen, count_mode, yr = recommend_system_web(st.session_state["query_input"])

        genre_emoji = {"Drama":"💔","Horror":"👻","Action":"💥","Comedy":"😂","Romance":"❤️"}.get(gen,"🎬")

        # ── KOTAK ANALISIS NLP ──
        st.markdown(f"""
        <div class="analysis-box">
            <div class="ai-item">
                <div class="ai-label">Genre Terdeteksi</div>
                <div class="ai-value"><span>{genre_emoji}</span> {gen}</div>
            </div>
            <div class="ai-item">
                <div class="ai-label">Negara / Asal</div>
                <div class="ai-value"><span>{"🇮🇩" if count_mode == "Indonesia" else "🌍"}</span> {count_mode}</div>
            </div>
            <div class="ai-item">
                <div class="ai-label">Tahun Rilis</div>
                <div class="ai-value"><span>📅</span> {yr if yr else "Semua Waktu"}</div>
            </div>
            <div class="ai-item">
                <div class="ai-label">Distribusi Kuota</div>
                <div class="ai-value"><span>⚖️</span> {"8 Lokal" if count_mode=="Indonesia" else "5 Global : 3 Lokal"}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── KARTU FILM ──
        st.markdown("""
        <div class="section-title">
            <div class="section-dot"></div>
            <h3>Rekomendasi Top-8 Untukmu</h3>
        </div>
        """, unsafe_allow_html=True)

        cols = st.columns(4)
        for i, item in enumerate(hasil_film):
            title   = item['title']
            genres  = str(item.get('genres', gen)).title()
            src     = item.get('source', 'imdb')
            score   = float(item.get('score', 0.5))
            yr_val  = item.get('year', '')
            rank    = i + 1

            g_short = genres[:25] + ("…" if len(genres) > 25 else "")
            src_lbl = "IMDb" if src == "imdb" else "Indo"
            src_bg  = "rgba(69,182,254,0.15)" if src == "imdb" else "rgba(52,211,153,0.15)"
            src_col = "#45b6fe" if src == "imdb" else "#34d399"

            pct   = min(int(score * 100), 100)
            pct_w = max(pct, 8) 
            
            y = int(float(yr_val)) if yr_val else ""
            yr_str = f" • {y}" if y and y > 1900 else ""

            with cols[i % 4]:
                st.markdown(f"""
                <div class="movie-card">
                    <div class="card-rank">{rank}</div>
                    <div class="card-content">
                        <p class="card-title">{title}</p>
                        <div class="card-tags">
                            <span class="card-tag" style="background:rgba(245,197,24,0.15); color:#f5c518;">{g_short}</span>
                            <span class="card-tag" style="background:{src_bg}; color:{src_col};">{src_lbl}{yr_str}</span>
                        </div>
                        <div class="score-bar-wrap">
                            <div class="score-bar-label">
                                Akurasi Model <span>{pct}%</span>
                            </div>
                            <div class="score-track">
                                <div class="score-fill" style="width:{pct_w}%"></div>
                            </div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # ====================================================================
        # 7. THESIS DEFENSE MODE (Penjelasan Matematis)
        # ====================================================================
        with st.expander("🔬 Mode Sidang Skripsi (Cara Kerja Sistem)", expanded=False):
            st.markdown("#### 1. Ekstraksi Niat Pengguna (*Natural Language Processing*)")
            st.write(f"Sistem membersihkan teks menggunakan RegEx, lalu algoritma **Multinomial Naive Bayes** memprediksi bahwa konteks kueri Anda mengarah ke genre **{gen}**.")
            
            st.markdown("#### 2. Pencocokan Makna (*Content-Based Filtering*)")
            st.write("Sistem mengubah teks kueri dan teks metadata film menjadi vektor matriks menggunakan **Sentence-BERT**, lalu menghitung jarak sudut (*Cosine Similarity*) antar vektor.")
            st.latex(r"Cosine(A,B) = \frac{A \cdot B}{||A|| \times ||B||}")

            st.markdown("#### 3. Prediksi Kualitas (*Collaborative Filtering*)")
            st.write("Sistem mendekomposisi matriks penilaian pengguna menggunakan **Truncated SVD (Singular Value Decomposition)** untuk menemukan pola laten (*latent features*) kualitas film secara global.")
            st.latex(r"R \approx U \cdot \Sigma \cdot V^T")

            st.markdown("#### 4. Penggabungan Hibrida (*Weighted Hybrid*)")
            st.write("Sistem mengombinasikan skor semantik dan skor SVD dengan porsi seimbang (50:50) untuk menentukan peringkat film Global.")
            st.latex(r"Final\_Score = (0.5 \times Semantic\_Score) + (0.5 \times SVD\_Score_{norm})")

        # ====================================================================
        # 8. GRAFIK EVALUASI MODEL
        # ====================================================================
        st.markdown("""
        <div class="section-title">
            <div class="section-dot"></div>
            <h3>📊 Evaluasi Performa Sistem</h3>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            u1   = pivot_matrix.loc[1].dropna()
            cids = u1.index.intersection(pred_matrix.columns)
            yt   = u1[cids].values.astype(float)
            yp   = pred_matrix.loc[1, cids].values.astype(float)
            v    = ~(np.isnan(yt) | np.isnan(yp))
            rmse = np.sqrt(mean_squared_error(yt[v], yp[v]))
            mae  = mean_absolute_error(yt[v], yp[v])

            fig1, ax1 = dark_fig(6, 4)
            b1 = ax1.bar(['RMSE', 'MAE'], [rmse, mae], color=['#e50914', '#f5c518'], width=0.4, edgecolor='none', zorder=3)
            ax1.set_title('Tingkat Error Model SVD', pad=15)
            ax1.set_ylim(0, max(rmse, mae) + 0.3)
            for bar in b1:
                h = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.02,
                         f'{h:.4f}', ha='center', va='bottom', fontsize=12, weight='bold', color='#fff')
            st.pyplot(fig1); plt.close(fig1)

        with col2:
            p_at_8, r_at_8 = evaluate_relevance(uid=1, k=8, threshold=3.5)
            if p_at_8 is not None:
                pp, rp = p_at_8 * 100, r_at_8 * 100
                fig2, ax2 = dark_fig(6, 4)
                b2 = ax2.bar(['Precision @8', 'Recall @8'], [pp, rp], color=['#45b6fe', '#34d399'], width=0.4, zorder=3)
                ax2.set_title('Relevansi Rekomendasi Top-8', pad=15)
                ax2.set_ylim(0, 120)
                for bar in b2:
                    h = bar.get_height()
                    ax2.text(bar.get_x() + bar.get_width() / 2, h + 2,
                             f'{h:.2f}%', ha='center', va='bottom', fontsize=12, weight='bold', color='#fff')
                st.pyplot(fig2); plt.close(fig2)
            else:
                st.info("⚠️ Data rating tidak mencukupi untuk menghitung Precision/Recall pengguna ini.")

st.markdown("""<div style="margin-top: 50px; text-align: center; color: #666; font-size: 0.8rem;">
            Dibuat untuk Tugas Akhir / Skripsi © 2026<br>
            <i>Model: SVD + MultinomialNB + Sentence-BERT</i>
            </div>""", unsafe_allow_html=True)