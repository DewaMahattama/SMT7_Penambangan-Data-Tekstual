import re
from pathlib import Path

import joblib
import nltk
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

st.set_page_config(page_title="ABSA", layout="wide")

# ================================================================ KONFIGURASI
BASE_DIR = Path(__file__).resolve().parent
ART_DIR = BASE_DIR / "artifacts"
LDA_PATH = ART_DIR / "lda_artifacts.joblib"
DF_PATH = ART_DIR / "df_lda.pkl"
MAX_LEN = 128

MODELS = {
    "3 kelas": {"dir": ART_DIR / "bert_final", "tag": "3kelas"},
    "2 kelas": {"dir": BASE_DIR / "artifacts2nd" / "bert_final", "tag": "2kelas"},
}

SENT_ORDER = ["negatif", "netral", "positif"]
SENT_COLORS = {"negatif": "#EF4444", "netral": "#F59E0B", "positif": "#10B981"}
INDIGO = "#4F46E5"

# Hasil evaluasi data uji. Isi model 2 kelas dari output Sel 8 (classification report dan confusion matrix)
METRICS_ALL = {
    "3 kelas": {
        "labels": ["negatif", "netral", "positif"],
        "accuracy": 0.7029, "macro_f1": 0.6799, "n_test": 1013,
        "per_class": {  # precision, recall, f1, support
            "negatif": (0.6797, 0.7982, 0.7342, 327),
            "netral": (0.5401, 0.4414, 0.4858, 290),
            "positif": (0.8240, 0.8157, 0.8198, 396),
        },
        "confusion": [[261, 54, 12], [105, 128, 57], [18, 55, 323]],
    },
    "2 kelas": {
        "labels": ["negatif", "positif"],
        "accuracy": 0.9046 , "macro_f1": 0.9033, "n_test": 723,      # ISI dari output
        "per_class": {
            "negatif": (0.9108, 0.8746 , 0.8924, 327),                  # ISI: precision, recall, f1, support
            "positif": (0.8998, 0.9293, 0.9143, 396),
        },
        "confusion": [[286, 41], [ 28, 368]],                                        # ISI: [[TN, FP], [FN, TP]]
    },
}

EXAMPLES = {
    "Bug setelah update": "The app keeps crashing every time I open it after the latest update. Please fix this problem.",
    "Harga dan langganan": "Most features are locked behind the premium subscription. You have to pay every year, which is a cash grab.",
    "Pengingat": "The reminders work perfectly. I get a notification every day on time and it helps me build a daily habit.",
    "Kalender": "Google Calendar sync works great and all my events show up in the calendar view.",
    "Campuran": "The reminders are great, but the premium subscription is way too expensive for what it offers.",
    "Netral": "It's okay. Does what I need but nothing special.",
}

# ================================================================ STYLE
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp li, .stApp td, .stApp th,
.stApp input, .stApp textarea, .stApp button { font-family: 'Inter', system-ui, 'Segoe UI', sans-serif !important; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.5rem; max-width: 1180px; }

.app-title { font-size: 26px; font-weight: 700; color: #111827; letter-spacing: -0.02em; margin-bottom: 2px; }
.app-sub { font-size: 14px; color: #6B7280; margin-bottom: 20px; }

div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 12px; }
.card-title { font-size: 16px; font-weight: 600; color: #111827; margin-bottom: 2px; }
.card-sub { font-size: 13px; color: #6B7280; margin-bottom: 8px; }
.lbl { font-size: 12px; color: #6B7280; font-weight: 500; text-transform: uppercase; letter-spacing: .05em; margin-bottom: 6px; }
.big { font-size: 24px; font-weight: 700; color: #111827; letter-spacing: -0.01em; }
.badge { display: inline-block; padding: 5px 14px; border-radius: 999px; font-size: 14px; font-weight: 600; }
.empty { color: #9CA3AF; text-align: center; padding: 70px 10px; font-size: 14px; }

.step { border: 1px solid #E5E7EB; border-radius: 12px; padding: 16px; height: 100%; background: #fff; }
.step .n { color: #4F46E5; font-size: 12px; font-weight: 700; }
.step b { display: block; color: #111827; font-size: 14px; margin: 4px 0; }
.step span { color: #6B7280; font-size: 12.5px; line-height: 1.5; }
</style>
""",
    unsafe_allow_html=True,
)

# ================================================================ PREPROCESSING (sama dengan Cell 6 notebook)
sentiment_words = {
    "good", "great", "nice", "best", "better", "awesome", "amazing", "excellent", "perfect",
    "love", "like", "liked", "loved", "enjoy", "fantastic", "wonderful", "bad", "worst",
    "terrible", "horrible", "awful", "hate", "super", "cool", "fine", "happy", "thank", "thanks",
}
generic_words = {
    "use", "used", "using", "make", "made", "want", "need", "try", "tried", "give", "gave",
    "go", "going", "know", "think", "say", "see", "look", "thing", "things", "lot", "much",
    "many", "really", "very", "just", "still", "also", "even", "ever", "always", "never",
    "would", "could", "should", "might", "get", "got", "getting", "let", "put", "take", "took",
    "come", "came", "way", "well", "back", "bit", "pretty", "quite", "actually", "definitely",
    "everything", "something", "anything", "nothing", "everyone", "someone", "please", "pls",
    "plz", "ok", "okay", "yes", "yeah", "hey", "hi", "hello", "etc", "since", "ive", "im",
    "dont", "cant", "didnt", "doesnt", "isnt", "wasnt", "wont", "youre", "thats", "theres",
    "one", "two", "first", "last", "new", "old", "every", "another", "may", "else", "though",
}
app_words = {"app", "apps", "application", "android", "ios", "google play", "play", "store",
             "developer", "dev", "devs", "star", "stars", "review", "rating", "rate", "rated"}
KEEP = {"work", "working", "fix", "update", "problem", "time", "day", "phone"}


@st.cache_resource
def get_nlp():
    for pkg in ["stopwords", "wordnet", "omw-1.4"]:
        nltk.download(pkg, quiet=True)
    stop = (set(stopwords.words("english")) | sentiment_words | generic_words | app_words) - KEEP
    return stop, WordNetLemmatizer()


STOP, LEMMA = get_nlp()


def noise_norm(text):
    t = re.sub(r"http\S+|www\.\S+", " ", str(text).lower())
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return re.sub(r"(.)\1{2,}", r"\1\1", t)


def preprocess_for_bert(text):
    return noise_norm(text)


def preprocess_for_lda(text):
    tokens = [w for w in noise_norm(text).split() if w not in STOP and len(w) > 2]
    tokens = [LEMMA.lemmatize(w) for w in tokens]
    return [w for w in tokens if w not in STOP and len(w) > 2]


# ================================================================ MODEL
@st.cache_resource(show_spinner="Memuat model LDA...")
def load_lda():
    if not LDA_PATH.exists():
        st.error(f"File LDA tidak ditemukan: {LDA_PATH}")
        st.stop()
    return joblib.load(LDA_PATH)


@st.cache_resource(show_spinner="Memuat model BERT...")
def load_bert(model_key):
    path = MODELS[model_key]["dir"]
    if not (path / "config.json").exists():
        return None                      # model belum tersedia, aplikasi tetap jalan
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(path), local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return tok, model, device


@st.cache_data
def load_df():
    return pd.read_pickle(DF_PATH)


def get_aspects(reviews):
    """Aspek ditentukan sekali oleh LDA dan dipakai bersama oleh kedua model."""
    art = load_lda()
    vec, lda, names = art["vectorizer"], art["lda"], art["ASPECT_NAMES"]
    cleaned = [preprocess_for_lda(r) for r in reviews]
    X = vec.transform([" ".join(t) for t in cleaned])
    empty = np.asarray(X.sum(axis=1)).ravel() == 0
    topic = lda.transform(X)
    aspects = ["Tidak teridentifikasi" if e else names[int(i)] for e, i in zip(empty, topic.argmax(1))]
    return aspects, topic, cleaned, names


def predict_sentiment(reviews, aspects, model_key, batch_size=32):
    bundle = load_bert(model_key)
    if bundle is None:
        return None
    tok, model, device = bundle
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    bert_txt = [preprocess_for_bert(r) for r in reviews]

    probs = []
    for s in range(0, len(reviews), batch_size):
        enc = tok(aspects[s:s + batch_size], bert_txt[s:s + batch_size], truncation=True,
                  max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            probs.append(torch.softmax(model(**enc).logits, dim=-1).cpu().numpy())
    probs = np.vstack(probs)

    labels = [id2label[i] for i in probs.argmax(1)]
    prob_df = pd.DataFrame(probs, columns=[id2label[i] for i in range(probs.shape[1])])
    return labels, probs.max(1), prob_df


# ================================================================ KOMPONEN UI
def badge(text, color):
    return f'<span class="badge" style="background:{color}1A;color:{color}">{text}</span>'


def card_head(title, sub=""):
    st.markdown(f'<div class="card-title">{title}</div><div class="card-sub">{sub}</div>', unsafe_allow_html=True)


def style_fig(fig, height=320):
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color="#374151"),
        legend_title_text="",
    )
    fig.update_xaxes(gridcolor="#F3F4F6", zeroline=False)
    fig.update_yaxes(gridcolor="#F3F4F6", zeroline=False)
    return fig


def sentiment_bar(probs):
    keys = list(probs.keys())                      # 2 atau 3 kelas, mengikuti model
    fig = go.Figure(go.Bar(
        x=[probs[s] for s in keys], y=[s.capitalize() for s in keys], orientation="h",
        marker_color=[SENT_COLORS[s] for s in keys],
        text=[f"{probs[s]:.0%}" for s in keys], textposition="outside", cliponaxis=False,
    ))
    fig.update_xaxes(range=[0, 1.15], showticklabels=False, showgrid=False)
    fig.update_yaxes(autorange="reversed")
    return style_fig(fig, 50 * len(keys) + 40)


def show_metrics(key):
    m = METRICS_ALL[key]
    if m["accuracy"] is None:
        st.info("Hasil evaluasi model ini belum diisi pada METRICS_ALL di app.py.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{m['accuracy']:.1%}")
    c2.metric("Macro F1", f"{m['macro_f1']:.3f}")
    c3.metric("Data uji", f"{m['n_test']:,}")

    rows = [{"Kelas": c.capitalize(), "Precision": p, "Recall": r, "F1": f, "Jumlah": n}
            for c, (p, r, f, n) in m["per_class"].items()]
    st.dataframe(pd.DataFrame(rows).style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}),
                 hide_index=True, use_container_width=True)

    labels = [s.capitalize() for s in m["labels"]]
    cm = np.array(m["confusion"], dtype=float)
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    n = len(labels)
    fig = go.Figure(go.Heatmap(
        z=pct, x=labels, y=labels, colorscale=[[0, "#EEF2FF"], [1, INDIGO]], showscale=False,
        text=[[f"{pct[i][j]:.0f}%<br>({int(cm[i][j])})" for j in range(n)] for i in range(n)],
        texttemplate="%{text}", textfont=dict(size=13)))
    fig.update_yaxes(autorange="reversed", title="Sebenarnya")
    fig.update_xaxes(title="Prediksi")
    st.plotly_chart(style_fig(fig, 300), use_container_width=True,
                    config={"displayModeBar": False}, key=f"cm_{key}")
    
# ================================================================ HEADER
st.markdown('<div class="app-title">ABSA</div>'
            '<div class="app-sub">Analisis sentimen berbasis aspek pada Google Play App Reviews aplikasi produktivitas · LDA + BERT</div>',
            unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Analisis", "Unggah CSV", "Dashboard", "Tentang"])

# ================================================================ TAB 1: ANALISIS
with tab1:
    with st.container(border=True):
        card_head("Masukkan ulasan", "Tulis atau tempel ulasan dalam bahasa Inggris. Aspek ditentukan otomatis.")
        text = st.text_area("Ulasan", height=150, key="review_text",
                            placeholder="Contoh: The reminders work perfectly, but the premium price is too high.",
                            label_visibility="collapsed")
        run = st.button("Analisis ulasan", type="primary", use_container_width=True)

    if run:
        if not text.strip():
            st.session_state["single"] = None
            st.warning("Ulasan tidak boleh kosong.")
        else:
            with st.spinner("Menganalisis..."):
                aspects, topic, cleaned, names = get_aspects([text])
                results = {k: predict_sentiment([text], aspects, k) for k in MODELS}
            st.session_state["single"] = dict(aspect=aspects[0], topic=topic, cleaned=cleaned,
                                              names=names, results=results, text=text)

    state = st.session_state.get("single")
    with st.container(border=True):
        card_head("Hasil", "Aspek ditentukan oleh LDA, sentimen oleh dua model BERT untuk dibandingkan.")
        if not state:
            st.markdown('<div class="empty">Hasil akan tampil di sini setelah ulasan dianalisis.</div>',
                        unsafe_allow_html=True)
        else:
            if not state["cleaned"][0]:
                st.warning("Ulasan tidak memuat kata yang dapat dianalisis, sehingga aspek tidak dapat ditentukan.")
            st.markdown(f'<div class="lbl">Aspek</div><div class="big">{state["aspect"]}</div>',
                        unsafe_allow_html=True)

            cols = st.columns(len(MODELS), gap="large")
            for col, (key, res) in zip(cols, state["results"].items()):
                with col:
                    st.markdown(f'<div class="lbl" style="margin-top:16px">Model {key}</div>',
                                unsafe_allow_html=True)
                    if res is None:
                        st.info(f"Model {key} belum tersedia di folder artefak.")
                        continue
                    labels, conf, prob_df = res
                    sent = labels[0]
                    st.markdown(badge(sent.capitalize(), SENT_COLORS[sent]) +
                                f' <span style="color:#6B7280;font-size:13px">keyakinan {conf[0]:.0%}</span>',
                                unsafe_allow_html=True)
                    probs = {lab: float(prob_df.iloc[0][lab]) for lab in prob_df.columns}
                    st.plotly_chart(sentiment_bar(probs), use_container_width=True,
                                    config={"displayModeBar": False}, key=f"bar_{key}")

            done = {k: r[0][0] for k, r in state["results"].items() if r is not None}
            if len(done) == len(MODELS):
                if len(set(done.values())) == 1:
                    st.success("Kedua model memberi sentimen yang sama.")
                else:
                    st.info("Kedua model berbeda: " + ", ".join(f"{k} → {v}" for k, v in done.items()) +
                            ". Model 2 kelas tidak memiliki kelas netral, sehingga ulasan yang bernada netral dipaksa "
                            "masuk ke negatif atau positif.")

    if state:
        with st.expander("Lihat proses di balik hasil"):
            st.markdown("**Teks untuk BERT:** " + (preprocess_for_bert(state["text"]) or "(kosong)"))
            st.markdown("**Token untuk LDA:** " + (", ".join(state["cleaned"][0]) or "(kosong)"))
            names = state["names"]
            adf = pd.DataFrame({"aspek": [names[i] for i in range(len(names))], "probabilitas": state["topic"][0]})
            fig = px.bar(adf.sort_values("probabilitas"), x="probabilitas", y="aspek", orientation="h",
                         color_discrete_sequence=[INDIGO])
            fig.update_xaxes(range=[0, 1], title="")
            fig.update_yaxes(title="")
            st.plotly_chart(style_fig(fig, 260), use_container_width=True, config={"displayModeBar": False})

# ================================================================ TAB 2: UNGGAH CSV
with tab2:
    with st.container(border=True):
        card_head("Analisis banyak ulasan", "Unggah berkas CSV, pilih kolom teks, lalu proses.")
        up = st.file_uploader("CSV", type="csv", label_visibility="collapsed")
        dfu = None
        if up is not None:
            try:
                dfu = pd.read_csv(up)
            except Exception:
                st.error("Berkas tidak dapat dibaca sebagai CSV.")
        if dfu is not None and len(dfu) > 0:
            guess = next((c for c in dfu.columns if str(c).lower() in ["content", "review", "text", "review_text"]),
                         dfu.columns[0])
            c1, c2 = st.columns(2)
            col = c1.selectbox("Kolom teks ulasan", dfu.columns, index=list(dfu.columns).index(guess))
            if len(dfu) <= 10:
                n = len(dfu)
                c2.markdown(f'<div class="lbl">Jumlah ulasan</div><div class="big">{n}</div>', unsafe_allow_html=True)
            else:
                n = c2.slider("Jumlah ulasan yang diproses", 10, min(1000, len(dfu)), min(200, len(dfu)))
            if st.button("Proses CSV", type="primary"):
                texts = dfu[col].dropna().astype(str).head(n).tolist()
                with st.spinner(f"Menganalisis {len(texts)} ulasan..."):
                    aspects, _, _, _ = get_aspects(texts)
                    out = pd.DataFrame({"ulasan": texts, "aspek": aspects})
                    for k, cfg in MODELS.items():
                        r = predict_sentiment(texts, aspects, k)
                        if r is not None:
                            out[f"sentimen_{cfg['tag']}"] = r[0]
                            out[f"confidence_{cfg['tag']}"] = np.round(r[1], 3)
                    st.session_state["batch"] = out

    if "batch" in st.session_state:
        res = st.session_state["batch"]
        avail = [k for k, cfg in MODELS.items() if f"sentimen_{cfg['tag']}" in res.columns]

        k = st.columns(3)
        k[0].metric("Total ulasan", f"{len(res):,}")
        if len(avail) == 2:
            a, b = (f"sentimen_{MODELS[x]['tag']}" for x in avail)
            k[1].metric("Kedua model sepakat", f"{(res[a] == res[b]).mean():.0%}")
        k[2].metric("Model tersedia", ", ".join(avail) or "-")

        view = st.radio("Tampilkan grafik untuk model", avail, horizontal=True) if avail else None
        g1, g2 = st.columns(2, gap="large")
        with g1:
            with st.container(border=True):
                card_head("Sentimen per aspek", f"Model {view}" if view else "")
                if view:
                    scol = f"sentimen_{MODELS[view]['tag']}"
                    ct = pd.crosstab(res["aspek"], res[scol])
                    ct = ct.reindex(columns=[s for s in SENT_ORDER if s in ct.columns])
                    fig = px.bar(ct, barmode="stack", orientation="h", color_discrete_map=SENT_COLORS)
                    fig.update_xaxes(title="")
                    fig.update_yaxes(title="")
                    st.plotly_chart(style_fig(fig, 300), use_container_width=True,
                                    config={"displayModeBar": False})
        with g2:
            with st.container(border=True):
                card_head("Hasil analisis")
                st.dataframe(res, use_container_width=True, height=300, hide_index=True)
                st.download_button("Unduh hasil (CSV)", res.to_csv(index=False).encode("utf-8"),
                                   "hasil_absa.csv", "text/csv")

# ================================================================ TAB 3: DASHBOARD
with tab3:
    try:
        df = load_df()
        art = load_lda()
    except Exception as e:
        st.error(f"Dashboard tidak dapat dimuat: {e}")
        st.stop()

    top_sent = df["sentiment"].value_counts().idxmax()
    k = st.columns(3)
    k[0].metric("Jumlah ulasan", f"{len(df):,}")
    k[1].metric("Jumlah aspek", df["aspect"].nunique())
    k[2].metric("Sentimen terbanyak", top_sent.capitalize())

    g1, g2 = st.columns(2, gap="large")
    with g1:
        with st.container(border=True):
            card_head("Aspek yang paling banyak dibahas")
            ac = df["aspect"].value_counts().sort_values().reset_index()
            ac.columns = ["aspek", "jumlah"]
            fig = px.bar(ac, x="jumlah", y="aspek", orientation="h", color_discrete_sequence=[INDIGO])
            fig.update_xaxes(title="")
            fig.update_yaxes(title="")
            st.plotly_chart(style_fig(fig, 320), use_container_width=True, config={"displayModeBar": False})
    with g2:
        with st.container(border=True):
            card_head("Proporsi sentimen")
            sc = df["sentiment"].value_counts().reindex(SENT_ORDER).reset_index()
            sc.columns = ["sentimen", "jumlah"]
            fig = px.pie(sc, names="sentimen", values="jumlah", hole=0.6, color="sentimen",
                         color_discrete_map=SENT_COLORS)
            fig.update_traces(textinfo="percent", textfont_size=13)
            st.plotly_chart(style_fig(fig, 320), use_container_width=True, config={"displayModeBar": False})

    with st.container(border=True):
        card_head("Sentimen pada tiap aspek", "Persentase ulasan per aspek. Aspek dengan batang merah paling banyak dikeluhkan.")
        ct = pd.crosstab(df["aspect"], df["sentiment"]).reindex(columns=SENT_ORDER, fill_value=0)
        pct = ct.div(ct.sum(axis=1), axis=0) * 100
        pct = pct.sort_values("negatif")
        fig = px.bar(pct, barmode="stack", orientation="h", color_discrete_map=SENT_COLORS, text_auto=".0f")
        fig.update_xaxes(title="", range=[0, 100])
        fig.update_yaxes(title="")
        st.plotly_chart(style_fig(fig, 340), use_container_width=True, config={"displayModeBar": False})
        st.caption("Sentimen pada dashboard ini adalah label hasil konversi rating (1–2 negatif, 3 netral, 4–5 positif).")

    with st.expander("Kata kunci tiap aspek"):
        fn = art["vectorizer"].get_feature_names_out()
        for i, comp in enumerate(art["lda"].components_):
            words = [fn[j] for j in comp.argsort()[::-1][:10]]
            st.markdown(f"**{art['ASPECT_NAMES'][i]}**: {', '.join(words)}")

# ================================================================ TAB 4: TENTANG
with tab4:
    with st.container(border=True):
        card_head("Cara kerja sistem")
        s = st.columns(4)
        steps = [
            ("1", "Preprocessing", "Huruf kecil, buang simbol dan URL, stopword, lemmatisasi."),
            ("2", "Ekstraksi aspek", "Bag-of-Words dan LDA menentukan aspek dominan ulasan."),
            ("3", "Klasifikasi sentimen", "BERT membaca pasangan aspek dan ulasan."),
            ("4", "Hasil", "Aspek, sentimen, dan tingkat keyakinan model."),
        ]
        for col, (n, title, desc) in zip(s, steps):
            col.markdown(f'<div class="step"><div class="n">LANGKAH {n}</div><b>{title}</b><span>{desc}</span></div>',
                         unsafe_allow_html=True)

    g1, g2 = st.columns(2, gap="large")
    with g1:
        with st.container(border=True):
            params = pd.DataFrame({
                "Komponen": ["Model", "3 kelas: rating 1–2, 3, 4–5  |  2 kelas: rating 1–2 dan 4–5 (rating 3 dibuang)", "Panjang maksimum", "Batch size", "Epoch",
                             "Learning rate", "Pembagian data", "Ekstraksi aspek"],
                "Nilai": ["bert-base-uncased", "3 (rating 1–2, 3, 4–5)", "128 token", "16", "5",
                          "2e-5", "80 / 10 / 10 (berstrata)", "BoW (1–2 gram) + LDA"],
            })
            st.dataframe(params, hide_index=True, use_container_width=True)

with g2:
    with st.container(border=True):
        card_head(
            "Kinerja pada data uji",
            "Perbandingan hasil evaluasi model 3 kelas dan 2 kelas."
        )

        # Dua tab untuk menampilkan hasil kedua model
        mt = st.tabs(["Model 3 Kelas", "Model 2 Kelas"])

        for t, key in zip(mt, ["3 kelas", "2 kelas"]):
            with t:
                metrics = METRICS_ALL[key]

                # Tampilkan metrik utama
                m1, m2 = st.columns(2)

                m1.metric(
                    "Accuracy",
                    f"{metrics['accuracy']:.1%}"
                )

                m2.metric(
                    "Macro F1",
                    f"{metrics['macro_f1']:.3f}"
                )

                # Tabel evaluasi per kelas
                rows = [
                    {
                        "Kelas": c.capitalize(),
                        "Precision": p,
                        "Recall": r,
                        "F1": f,
                        "Jumlah": n
                    }
                    for c, (p, r, f, n)
                    in metrics["per_class"].items()
                ]

                st.dataframe(
                    pd.DataFrame(rows).style.format({
                        "Precision": "{:.3f}",
                        "Recall": "{:.3f}",
                        "F1": "{:.3f}"
                    }),
                    hide_index=True,
                    use_container_width=True
                )

    with st.container(border=True):
        card_head(
            "Kinerja pada data uji",
            "Perbandingan model 3 kelas dan 2 kelas."
        )

        mt = st.tabs(["Model 3 Kelas", "Model 2 Kelas"])

        for t, key in zip(mt, ["3 kelas", "2 kelas"]):
            with t:
                metrics = METRICS_ALL[key]

                # Tampilkan metrik evaluasi
                show_metrics(key)

                # Ambil confusion matrix sesuai model
                cm = np.array(metrics["confusion"], dtype=float)

                # Normalisasi confusion matrix
                cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

                # Label kelas sesuai model
                labels = [s.capitalize() for s in metrics["labels"]]

                # Buat heatmap
                fig = go.Figure(go.Heatmap(
                    z=cm_pct,
                    x=labels,
                    y=labels,
                    colorscale=[
                        [0, "#EEF2FF"],
                        [1, INDIGO]
                    ],
                    showscale=False,
                    text=[
                        [
                            f"{cm_pct[i][j]:.0f}%<br>({int(cm[i][j])})"
                            for j in range(len(labels))
                        ]
                        for i in range(len(labels))
                    ],
                    texttemplate="%{text}",
                    textfont=dict(size=13),
                ))

                fig.update_yaxes(
                    autorange="reversed",
                    title="Sebenarnya"
                )

                fig.update_xaxes(title="Prediksi")

                st.plotly_chart(
                    style_fig(fig, 340),
                    use_container_width=True,
                    config={"displayModeBar": False}
                )

                st.caption(
                    "Confusion matrix menunjukkan perbandingan "
                    "antara label sebenarnya dan hasil prediksi model."
                )
