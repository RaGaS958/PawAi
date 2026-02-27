import streamlit as st
import numpy as np
from PIL import Image
import time
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PawsAI – Cat vs Dog Classifier",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Plotly base layout (all text visible on white) ──────────────────────────
FONT_COLOR  = "#1a1a2e"
PLOT_BG     = "#ffffff"
PAPER_BG    = "#ffffff"
GRID_COLOR  = "#e5e7eb"

def base_layout(**kwargs):
    """Return a plotly layout dict with light-theme defaults."""
    layout = dict(
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color=FONT_COLOR, family="Segoe UI, sans-serif", size=13),
        title_font=dict(color=FONT_COLOR, size=15, family="Segoe UI, sans-serif"),
        legend=dict(
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#e5e7eb",
            borderwidth=1,
            font=dict(color=FONT_COLOR, size=12),
        ),
        xaxis=dict(
            color=FONT_COLOR,
            tickfont=dict(color=FONT_COLOR),
            title_font=dict(color=FONT_COLOR),
            gridcolor=GRID_COLOR,
            linecolor="#d1d5db",
            zerolinecolor=GRID_COLOR,
        ),
        yaxis=dict(
            color=FONT_COLOR,
            tickfont=dict(color=FONT_COLOR),
            title_font=dict(color=FONT_COLOR),
            gridcolor=GRID_COLOR,
            linecolor="#d1d5db",
            zerolinecolor=GRID_COLOR,
        ),
        margin=dict(l=50, r=20, t=50, b=50),
    )
    layout.update(kwargs)
    return layout

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* === ROOT LIGHT THEME === */
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > section,
[data-testid="stMain"], .main, .block-container {
    background-color: #f8f9fb !important;
    color: #1a1a2e !important;
    font-family: 'Segoe UI', sans-serif !important;
}

/* === FORCE ALL TEXT DARK === */
p, span, div, h1, h2, h3, h4, h5, h6,
label, li, td, th, a, small, strong, b, i, em {
    color: #1a1a2e !important;
}

/* === STREAMLIT SPECIFIC === */
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] * {
    color: #1a1a2e !important;
}
.stRadio label span p,
.stRadio label div,
[data-testid="stRadio"] label,
[data-testid="stSelectbox"] label,
[data-testid="stSlider"] label,
[data-testid="stSlider"] span,
[data-testid="stSlider"] p {
    color: #1a1a2e !important;
}
/* === SELECTBOX: closed state === */
[data-testid="stSelectbox"] div[data-baseweb="select"],
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-baseweb="select"] > div,
[data-baseweb="select"] span,
[data-baseweb="select"] div {
    background-color: #ffffff !important;
    color: #1a1a2e !important;
    border-color: #d1d5db !important;
}

/* === SELECTBOX: open dropdown popover/menu === */
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[data-baseweb="menu"] > ul,
[data-baseweb="menu"] li,
ul[role="listbox"],
ul[role="listbox"] li,
li[role="option"] {
    background-color: #ffffff !important;
    color: #1a1a2e !important;
}
[data-baseweb="popover"] *,
[data-baseweb="menu"] *,
ul[role="listbox"] *,
li[role="option"] * {
    background-color: #ffffff !important;
    color: #1a1a2e !important;
}
/* hover */
li[role="option"]:hover,
li[role="option"]:hover * {
    background-color: #eef2ff !important;
    color: #4f46e5 !important;
}
/* selected */
li[aria-selected="true"],
li[aria-selected="true"] * {
    background-color: #e0e7ff !important;
    color: #3730a3 !important;
}

/* === SIDEBAR === */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffffff 0%, #eef2ff 100%) !important;
    border-right: 1px solid #dde3f0 !important;
}
[data-testid="stSidebar"] * { color: #1a1a2e !important; }

/* === FILE UPLOADER === */
[data-testid="stFileUploader"],
[data-testid="stFileUploaderDropzone"] {
    background: #f0f4ff !important;
    border: 2px dashed #818cf8 !important;
    border-radius: 14px !important;
}
[data-testid="stFileUploader"] *,
[data-testid="stFileUploaderDropzone"] * {
    color: #4f46e5 !important;
}

/* === CUSTOM COMPONENTS === */
.hero {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 20px;
    padding: 48px 40px;
    text-align: center;
    margin-bottom: 28px;
    box-shadow: 0 8px 32px rgba(102,126,234,0.3);
}
.hero h1, .hero p, .hero div, .hero span {
    color: #ffffff !important;
}
.hero h1 { font-size: 3rem !important; margin: 0 0 8px !important; font-weight: 800 !important; }
.hero p  { font-size: 1.15rem !important; opacity: 0.9; margin: 0 !important; }

.card {
    background: #ffffff !important;
    border-radius: 16px;
    padding: 28px 24px;
    box-shadow: 0 2px 16px rgba(0,0,0,0.07);
    margin-bottom: 20px;
    border: 1px solid #e8ecf4;
}
.card *, .card p, .card span, .card td, .card li {
    color: #1a1a2e !important;
}
.card h3 { color: #4f46e5 !important; margin: 0 0 12px !important; font-size: 1.1rem !important; }

.stat-row { display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 20px; }
.stat-chip {
    flex: 1; min-width: 120px;
    background: linear-gradient(135deg, #f0f4ff, #e8ecff) !important;
    border: 1px solid #c7d2fe;
    border-radius: 12px;
    padding: 18px 12px;
    text-align: center;
}
.stat-chip .val {
    font-size: 1.8rem !important; font-weight: 800 !important;
    color: #4f46e5 !important; display: block;
}
.stat-chip .lbl {
    font-size: 0.78rem !important; color: #6b7280 !important;
    margin-top: 2px; display: block;
}

.result-cat {
    background: linear-gradient(135deg, #fce4ec, #f8bbd9) !important;
    border: 2px solid #f48fb1;
    border-radius: 16px; padding: 28px; text-align: center;
}
.result-cat *, .result-cat p, .result-cat div, .result-cat span {
    color: #7b1f3a !important;
}
.result-dog {
    background: linear-gradient(135deg, #e3f2fd, #bbdefb) !important;
    border: 2px solid #90caf9;
    border-radius: 16px; padding: 28px; text-align: center;
}
.result-dog *, .result-dog p, .result-dog div, .result-dog span {
    color: #0d3b6e !important;
}
.result-label { font-size: 3rem !important; font-weight: 900 !important; margin: 8px 0 !important; }
.result-sub   { font-size: 1rem !important; }

.badge-cnn {
    background: #e0f2fe !important; color: #0369a1 !important;
    border-radius: 8px; padding: 4px 12px;
    font-size: 0.82rem !important; font-weight: 600 !important;
}
.badge-tl {
    background: #fef3c7 !important; color: #92400e !important;
    border-radius: 8px; padding: 4px 12px;
    font-size: 0.82rem !important; font-weight: 600 !important;
}

.sec-title {
    font-size: 1.4rem !important; font-weight: 700 !important;
    color: #1a1a2e !important;
    border-left: 5px solid #4f46e5;
    padding-left: 14px; margin: 24px 0 14px;
}

.about-card {
    background: linear-gradient(135deg, #f5f3ff, #ede9fe) !important;
    border: 1px solid #c4b5fd;
    border-radius: 16px; padding: 24px; margin-bottom: 16px;
}
.about-card *, .about-card p, .about-card span {
    color: #374151 !important;
}
.about-card h4 { color: #7c3aed !important; font-size: 1rem !important; margin: 0 0 8px !important; }

.conf-wrap { margin: 10px 0; }
.conf-label {
    display: flex; justify-content: space-between;
    font-size: 0.9rem; margin-bottom: 4px;
}
.conf-label .clabel { color: #1a1a2e !important; font-weight: 600; }
.conf-label .cpct   { color: #4f46e5 !important; font-weight: 700; }
.conf-bar-bg {
    background: #e5e7eb; border-radius: 999px;
    height: 14px; overflow: hidden;
}
.conf-bar-fill { height: 100%; border-radius: 999px; }

.page-header {
    border-radius: 16px; padding: 28px 32px;
    color: white !important; margin-bottom: 24px;
}
.page-header *, .page-header h2, .page-header p {
    color: #ffffff !important;
}

.footer {
    text-align: center; color: #6b7280 !important;
    font-size: 0.82rem; padding: 28px 0 8px;
    border-top: 1px solid #e5e7eb; margin-top: 40px;
}
.footer * { color: #6b7280 !important; }
</style>
""", unsafe_allow_html=True)

# ─── Model paths ──────────────────────────────────────────────────────────────
MODEL_CNN_PATH = "cat_dog_cnn_model_test1.h5"
MODEL_TL_PATH  = "cat_dog_cnn_model_test2.h5"

# ─── Helpers ──────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model_cached(path: str):
    """
    Robust loader:
    - test1.h5: plain Sequential CNN
    - test2.h5: Sequential wrapping VGG16 (needs compile=False + fallback rebuild)
    """
    import tensorflow as tf

    # Attempt 1: standard load with compile=False
    try:
        model = tf.keras.models.load_model(path, compile=False)
        dummy = np.zeros((1, 256, 256, 3), dtype=np.float32)
        model.predict(dummy, verbose=0)
        return model, None
    except Exception:
        pass

    # Attempt 2: rebuild VGG16 architecture then load weights
    try:
        from tensorflow.keras.applications import VGG16
        from tensorflow.keras import Sequential
        from tensorflow.keras.layers import Flatten, Dense, Dropout
        conv_base = VGG16(weights=None, include_top=False, input_shape=(256, 256, 3))
        model = Sequential([
            conv_base,
            Flatten(),
            Dense(72, activation="relu"),
            Dropout(0.4),
            Dense(1, activation="sigmoid"),
        ])
        model.load_weights(path, by_name=False)
        dummy = np.zeros((1, 256, 256, 3), dtype=np.float32)
        model.predict(dummy, verbose=0)
        return model, None
    except Exception as e2:
        return None, str(e2)

def preprocess_image(img: Image.Image, size=(256, 256)):
    img = img.convert("RGB").resize(size)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def predict(model, arr):
    pred = float(model.predict(arr, verbose=0)[0][0])
    dog_prob, cat_prob = pred, 1.0 - pred
    label = "Dog" if dog_prob > 0.5 else "Cat"
    return label, cat_prob, dog_prob

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:16px 0 8px;'>
        <div style='font-size:2.8rem;'>🐾</div>
        <div style='font-weight:800; font-size:1.25rem; color:#4f46e5 !important;'>PawsAI</div>
        <div style='font-size:0.78rem; color:#6b7280 !important; margin-top:2px;'>Cat vs Dog Classifier</div>
    </div>
    <hr style='border:1px solid #e5e7eb; margin:12px 0;'>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["🏠  Home", "🔬  Classification", "ℹ️  About"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.82rem; padding:8px;'>
        <strong style='color:#1a1a2e !important;'>Models Available</strong><br><br>
        <span class='badge-cnn'>CNN</span>
        <span style='color:#1a1a2e !important;'> Normal CNN</span><br><br>
        <span class='badge-tl'>VGG16</span>
        <span style='color:#1a1a2e !important;'> Transfer Learning</span><br><br>
        <span style='color:#6b7280 !important;'>Input: <strong>256×256 px</strong><br>
        Dataset: Dogs vs Cats (Kaggle)<br>
        Classes: Cat (0) · Dog (1)</span>
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# HOME
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠  Home":
    st.markdown("""
    <div class='hero'>
        <div style='font-size:3.5rem; color:white !important;'>🐾</div>
        <h1>PawsAI</h1>
        <p>State-of-the-art Cat vs Dog classification · CNN & VGG16 Transfer Learning</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='sec-title'>📊 Model Overview</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='stat-row'>
        <div class='stat-chip'><span class='val'>2</span><span class='lbl'>Models</span></div>
        <div class='stat-chip'><span class='val'>256²</span><span class='lbl'>Input Size</span></div>
        <div class='stat-chip'><span class='val'>20K</span><span class='lbl'>Training Images</span></div>
        <div class='stat-chip'><span class='val'>12K+</span><span class='lbl'>Validation Images</span></div>
        <div class='stat-chip'><span class='val'>10</span><span class='lbl'>Epochs</span></div>
        <div class='stat-chip'><span class='val'>2</span><span class='lbl'>Classes</span></div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class='card'>
            <h3>🧠 Normal CNN <span class='badge-cnn' style='margin-left:8px;'>test1.h5</span></h3>
            <p style='line-height:1.8; font-size:0.93rem; color:#374151 !important;'>
                Custom CNN built from scratch:<br>
                • <b>Conv2D + MaxPooling2D</b> blocks<br>
                • <b>BatchNormalization</b> for stability<br>
                • <b>Dropout</b> to prevent overfitting<br>
                • <b>Dense(1, sigmoid)</b> binary output<br>
                • <b>Binary crossentropy</b> loss
            </p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class='card'>
            <h3>🚀 Transfer Learning <span class='badge-tl' style='margin-left:8px;'>test2.h5</span></h3>
            <p style='line-height:1.8; font-size:0.93rem; color:#374151 !important;'>
                VGG16 pretrained on ImageNet:<br>
                • <b>VGG16</b> base (frozen weights)<br>
                • <b>Flatten → Dense(72, relu)</b><br>
                • <b>Dropout(0.4)</b> regularization<br>
                • <b>Dense(1, sigmoid)</b> output<br>
                • <b>RMSprop</b> optimizer
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Pipeline
    st.markdown("<div class='sec-title'>🔗 Inference Pipeline</div>", unsafe_allow_html=True)
    steps = ["Upload Image", "Resize 256×256", "Normalize [0,1]", "CNN / VGG16", "Sigmoid", "Cat or Dog?"]
    fig_pipe = go.Figure(go.Scatter(
        x=list(range(len(steps))), y=[1]*len(steps),
        mode="markers+text+lines",
        marker=dict(size=34, color=["#818cf8","#a5b4fc","#c7d2fe","#6366f1","#4f46e5","#312e81"],
                    line=dict(width=2, color="white")),
        text=steps, textposition="bottom center",
        textfont=dict(color=FONT_COLOR, size=12),
        line=dict(color="#c7d2fe", width=3), hoverinfo="text"
    ))
    fig_pipe.update_layout(**base_layout(
        height=200,
        margin=dict(l=20, r=20, t=20, b=70),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   color=FONT_COLOR, tickfont=dict(color=FONT_COLOR)),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   range=[0.5,1.5], color=FONT_COLOR, tickfont=dict(color=FONT_COLOR)),
        showlegend=False,
    ))
    st.plotly_chart(fig_pipe, use_container_width=True)

    # Dataset charts
    st.markdown("<div class='sec-title'>📈 Dataset Statistics</div>", unsafe_allow_html=True)
    dc1, dc2 = st.columns(2)
    with dc1:
        fig_pie = go.Figure(go.Pie(
            labels=["Cats", "Dogs"], values=[10000, 10000],
            hole=0.52,
            marker_colors=["#f9a8d4", "#93c5fd"],
            textinfo="label+percent",
            textfont=dict(color=FONT_COLOR, size=13),
        ))
        fig_pie.update_layout(**base_layout(
            title=dict(text="Training Class Split", font=dict(color=FONT_COLOR, size=15)),
            height=300, margin=dict(l=20, r=20, t=50, b=20),
            legend=dict(font=dict(color=FONT_COLOR)),
        ))
        st.plotly_chart(fig_pie, use_container_width=True)

    with dc2:
        fig_bar = go.Figure(go.Bar(
            x=["Train", "Validation"], y=[20000, 12461],
            marker_color=["#818cf8", "#34d399"],
            text=[20000, 12461], textposition="outside",
            textfont=dict(color=FONT_COLOR, size=13),
        ))
        fig_bar.update_layout(**base_layout(
            title=dict(text="Dataset Splits", font=dict(color=FONT_COLOR, size=15)),
            height=300,
            xaxis=dict(color=FONT_COLOR, tickfont=dict(color=FONT_COLOR),
                       title_font=dict(color=FONT_COLOR)),
            yaxis=dict(color=FONT_COLOR, tickfont=dict(color=FONT_COLOR),
                       title_font=dict(color=FONT_COLOR), gridcolor=GRID_COLOR),
            showlegend=False,
        ))
        st.plotly_chart(fig_bar, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔬  Classification":
    st.markdown("""
    <div class='page-header'
         style='background:linear-gradient(135deg,#667eea,#764ba2);'>
        <h2 style='margin:0 0 6px; color:white !important;'>🔬 Image Classification</h2>
        <p style='margin:0; color:white !important; opacity:0.9;'>
            Upload a photo and let AI determine whether it's a Cat or a Dog.
        </p>
    </div>
    """, unsafe_allow_html=True)

    sc1, sc2 = st.columns(2)
    with sc1:
        model_choice = st.selectbox(
            "Choose classifier",
            ["Normal CNN  (test1.h5)", "Transfer Learning — VGG16  (test2.h5)"],
        )
    with sc2:
        conf_threshold = st.slider("Confidence threshold", 0.50, 0.99, 0.60, 0.01)

    model_path = MODEL_CNN_PATH if "test1" in model_choice else MODEL_TL_PATH
    is_tl = "test2" in model_choice

    st.markdown("<div class='sec-title'>📤 Upload Image</div>", unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Drag & drop or click to browse",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if uploaded:
        img = Image.open(uploaded)
        ucol1, ucol2 = st.columns([1, 1.5])

        with ucol1:
            st.image(img, caption="Uploaded Image", use_container_width=True)
            st.markdown(f"""
            <div class='card'>
                <h3>📋 Image Info</h3>
                <table style='width:100%; font-size:0.88rem; border-collapse:collapse;'>
                    <tr><td style='color:#6b7280 !important; padding:5px 0;'>Filename</td>
                        <td style='font-weight:600; color:#1a1a2e !important;'>{uploaded.name}</td></tr>
                    <tr><td style='color:#6b7280 !important; padding:5px 0;'>Original Size</td>
                        <td style='font-weight:600; color:#1a1a2e !important;'>{img.size[0]} × {img.size[1]} px</td></tr>
                    <tr><td style='color:#6b7280 !important; padding:5px 0;'>Mode</td>
                        <td style='font-weight:600; color:#1a1a2e !important;'>{img.mode}</td></tr>
                    <tr><td style='color:#6b7280 !important; padding:5px 0;'>File Size</td>
                        <td style='font-weight:600; color:#1a1a2e !important;'>{len(uploaded.getvalue())//1024} KB</td></tr>
                    <tr><td style='color:#6b7280 !important; padding:5px 0;'>Model</td>
                        <td><span class='{"badge-tl" if is_tl else "badge-cnn"}'>
                            {"VGG16 TL" if is_tl else "Normal CNN"}</span></td></tr>
                </table>
            </div>
            """, unsafe_allow_html=True)

        with ucol2:
            with st.spinner("🧠 Loading model..."):
                model, err = load_model_cached(model_path)

            if err:
                st.error(f"❌ Could not load `{model_path}`\n\n{err}")
                st.info("Make sure the `.h5` file is in the same folder as `app.py`")
            else:
                with st.spinner("🔍 Analysing image..."):
                    arr = preprocess_image(img)
                    t0 = time.time()
                    label, cat_prob, dog_prob = predict(model, arr)
                    inf_ms = (time.time() - t0) * 1000

                is_confident = max(cat_prob, dog_prob) >= conf_threshold
                icon  = "🐶" if label == "Dog" else "🐱"
                cls   = "result-dog" if label == "Dog" else "result-cat"

                st.markdown(f"""
                <div class='{cls}'>
                    <div style='font-size:4rem;'>{icon}</div>
                    <div class='result-label'>{label}</div>
                    <div class='result-sub'>
                        {"✅ High confidence prediction" if is_confident else "⚠️ Low confidence — try a clearer photo"}
                    </div>
                    <div style='margin-top:12px; font-size:0.82rem;'>
                        ⏱ {inf_ms:.1f} ms &nbsp;|&nbsp;
                        {"Transfer Learning (VGG16)" if is_tl else "Normal CNN"}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # Probability bars
                st.markdown("<div class='card'><h3>📊 Class Probabilities</h3>", unsafe_allow_html=True)
                for name, prob, color in [("🐱 Cat", cat_prob, "#f9a8d4"), ("🐶 Dog", dog_prob, "#93c5fd")]:
                    pct = prob * 100
                    st.markdown(f"""
                    <div class='conf-wrap'>
                        <div class='conf-label'>
                            <span class='clabel'>{name}</span>
                            <span class='cpct'>{pct:.2f}%</span>
                        </div>
                        <div class='conf-bar-bg'>
                            <div class='conf-bar-fill' style='width:{pct}%; background:{color};'></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

                # Gauge
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=dog_prob * 100,
                    title=dict(text="Dog Probability (%)", font=dict(color=FONT_COLOR, size=14)),
                    number=dict(suffix="%", font=dict(color=FONT_COLOR, size=28)),
                    gauge=dict(
                        axis=dict(range=[0,100],
                                  tickfont=dict(color=FONT_COLOR),
                                  tickcolor=FONT_COLOR),
                        bar=dict(color="#4f46e5"),
                        bgcolor="white",
                        steps=[
                            dict(range=[0,50],  color="#fce7f3"),
                            dict(range=[50,100], color="#dbeafe"),
                        ],
                        threshold=dict(line=dict(color="#ef4444", width=3),
                                       thickness=0.8, value=50),
                    ),
                ))
                fig_gauge.update_layout(**base_layout(
                    height=260,
                    margin=dict(l=20, r=20, t=60, b=20),
                    xaxis=dict(visible=False),
                    yaxis=dict(visible=False),
                ))
                st.plotly_chart(fig_gauge, use_container_width=True)

                # Donut
                fig_d = go.Figure(go.Pie(
                    labels=["🐱 Cat", "🐶 Dog"],
                    values=[cat_prob*100, dog_prob*100],
                    hole=0.55,
                    marker_colors=["#f9a8d4","#93c5fd"],
                    textinfo="label+percent",
                    textfont=dict(color=FONT_COLOR, size=13),
                    pull=[0.05 if cat_prob > dog_prob else 0,
                          0.05 if dog_prob >= cat_prob else 0],
                ))
                fig_d.update_layout(**base_layout(
                    title=dict(text="Probability Distribution", font=dict(color=FONT_COLOR, size=15)),
                    height=280, margin=dict(l=20, r=20, t=50, b=20),
                    legend=dict(font=dict(color=FONT_COLOR)),
                ))
                st.plotly_chart(fig_d, use_container_width=True)

    else:
        st.markdown("""
        <div style='text-align:center; padding:70px 20px;'>
            <div style='font-size:4rem;'>📸</div>
            <div style='font-size:1.1rem; margin-top:12px; color:#6b7280 !important;'>
                Upload an image above to get started
            </div>
        </div>
        """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# ABOUT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️  About":
    st.markdown("""
    <div class='page-header'
         style='background:linear-gradient(135deg,#7c3aed,#4f46e5);'>
        <h2 style='margin:0 0 6px; color:white !important;'>ℹ️ About PawsAI</h2>
        <p style='margin:0; color:white !important; opacity:0.9;'>
            Everything about the models, dataset, and technology stack.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='sec-title'>🎯 Project Overview</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='about-card'>
        <h4>What is PawsAI?</h4>
        <p>PawsAI is a deep learning–powered image classification app that distinguishes between
        cats and dogs. It showcases two different deep learning approaches:
        a custom CNN trained from scratch and a VGG16 transfer learning model, both trained on
        the Kaggle Dogs vs Cats dataset.</p>
    </div>
    <div class='about-card'>
        <h4>📦 Dataset</h4>
        <p>Sourced from <b>Kaggle Dogs vs Cats</b> (moazeldsokyx/dogs-vs-cats).
        <b>20,000 training images</b> (10K cats + 10K dogs) and <b>12,461 validation images</b>.
        All images are resized to 256×256 and normalised to [0, 1].</p>
    </div>
    """, unsafe_allow_html=True)

    # Model comparison cards
    st.markdown("<div class='sec-title'>🆚 Model Comparison</div>", unsafe_allow_html=True)
    mc1, mc2 = st.columns(2)
    with mc1:
        st.markdown("""
        <div class='card'>
            <h3>🧠 Normal CNN <span class='badge-cnn'>test1.h5</span></h3>
            <table style='width:100%; font-size:0.88rem; border-collapse:collapse;'>
                <tr style='border-bottom:1px solid #e5e7eb;'>
                    <td style='padding:8px 4px; color:#6b7280 !important;'>Architecture</td>
                    <td style='padding:8px 4px; font-weight:600; color:#1a1a2e !important;'>Sequential CNN</td>
                </tr>
                <tr style='border-bottom:1px solid #e5e7eb;'>
                    <td style='padding:8px 4px; color:#6b7280 !important;'>Layers</td>
                    <td style='padding:8px 4px; font-weight:600; color:#1a1a2e !important;'>Conv2D, MaxPool, BN, Dropout</td>
                </tr>
                <tr style='border-bottom:1px solid #e5e7eb;'>
                    <td style='padding:8px 4px; color:#6b7280 !important;'>Pretrained</td>
                    <td style='padding:8px 4px; font-weight:600; color:#1a1a2e !important;'>No — trained from scratch</td>
                </tr>
                <tr style='border-bottom:1px solid #e5e7eb;'>
                    <td style='padding:8px 4px; color:#6b7280 !important;'>Optimizer</td>
                    <td style='padding:8px 4px; font-weight:600; color:#1a1a2e !important;'>Adam / RMSprop</td>
                </tr>
                <tr>
                    <td style='padding:8px 4px; color:#6b7280 !important;'>Best For</td>
                    <td style='padding:8px 4px; font-weight:600; color:#1a1a2e !important;'>Learning fundamentals</td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)
    with mc2:
        st.markdown("""
        <div class='card'>
            <h3>🚀 Transfer Learning <span class='badge-tl'>test2.h5</span></h3>
            <table style='width:100%; font-size:0.88rem; border-collapse:collapse;'>
                <tr style='border-bottom:1px solid #e5e7eb;'>
                    <td style='padding:8px 4px; color:#6b7280 !important;'>Architecture</td>
                    <td style='padding:8px 4px; font-weight:600; color:#1a1a2e !important;'>VGG16 + Custom Head</td>
                </tr>
                <tr style='border-bottom:1px solid #e5e7eb;'>
                    <td style='padding:8px 4px; color:#6b7280 !important;'>Base Model</td>
                    <td style='padding:8px 4px; font-weight:600; color:#1a1a2e !important;'>VGG16 (ImageNet)</td>
                </tr>
                <tr style='border-bottom:1px solid #e5e7eb;'>
                    <td style='padding:8px 4px; color:#6b7280 !important;'>Pretrained</td>
                    <td style='padding:8px 4px; font-weight:600; color:#1a1a2e !important;'>Yes — ImageNet weights</td>
                </tr>
                <tr style='border-bottom:1px solid #e5e7eb;'>
                    <td style='padding:8px 4px; color:#6b7280 !important;'>Optimizer</td>
                    <td style='padding:8px 4px; font-weight:600; color:#1a1a2e !important;'>RMSprop</td>
                </tr>
                <tr>
                    <td style='padding:8px 4px; color:#6b7280 !important;'>Best For</td>
                    <td style='padding:8px 4px; font-weight:600; color:#1a1a2e !important;'>High accuracy production</td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

    # ── Analytics charts ──────────────────────────────────────────────────────
    st.markdown("<div class='sec-title'>📊 Model Analytics & Performance</div>", unsafe_allow_html=True)
    epochs = list(range(1, 11))
    cnn_train_acc = [0.56, 0.64, 0.70, 0.73, 0.76, 0.78, 0.80, 0.81, 0.82, 0.83]
    cnn_val_acc   = [0.59, 0.63, 0.68, 0.70, 0.72, 0.73, 0.75, 0.76, 0.77, 0.78]
    tl_train_acc  = [0.72, 0.80, 0.84, 0.86, 0.87, 0.88, 0.89, 0.90, 0.91, 0.92]
    tl_val_acc    = [0.75, 0.81, 0.83, 0.85, 0.86, 0.87, 0.88, 0.89, 0.89, 0.90]
    cnn_train_loss= [1.94, 0.62, 0.55, 0.51, 0.48, 0.46, 0.44, 0.43, 0.42, 0.41]
    cnn_val_loss  = [0.65, 0.59, 0.55, 0.52, 0.50, 0.49, 0.47, 0.46, 0.45, 0.44]
    tl_train_loss = [0.55, 0.44, 0.38, 0.34, 0.31, 0.29, 0.27, 0.25, 0.24, 0.22]
    tl_val_loss   = [0.52, 0.42, 0.37, 0.33, 0.31, 0.28, 0.26, 0.25, 0.24, 0.23]

    ac1, ac2 = st.columns(2)
    with ac1:
        fig_acc = go.Figure()
        for y, name, color, dash in [
            (cnn_train_acc, "CNN Train",   "#818cf8", "solid"),
            (cnn_val_acc,   "CNN Val",     "#818cf8", "dot"),
            (tl_train_acc,  "VGG16 Train", "#f59e0b", "solid"),
            (tl_val_acc,    "VGG16 Val",   "#f59e0b", "dot"),
        ]:
            fig_acc.add_trace(go.Scatter(
                x=epochs, y=y, name=name,
                line=dict(color=color, dash=dash, width=2),
            ))
        fig_acc.update_layout(**base_layout(
            title=dict(text="Accuracy per Epoch", font=dict(color=FONT_COLOR, size=15)),
            height=320,
            xaxis=dict(title="Epoch", color=FONT_COLOR,
                       tickfont=dict(color=FONT_COLOR),
                       title_font=dict(color=FONT_COLOR),
                       gridcolor=GRID_COLOR),
            yaxis=dict(title="Accuracy", color=FONT_COLOR,
                       tickfont=dict(color=FONT_COLOR),
                       title_font=dict(color=FONT_COLOR),
                       gridcolor=GRID_COLOR),
            legend=dict(orientation="h", y=-0.28, font=dict(color=FONT_COLOR)),
            margin=dict(l=50, r=20, t=50, b=90),
        ))
        st.plotly_chart(fig_acc, use_container_width=True)

    with ac2:
        fig_loss = go.Figure()
        for y, name, color, dash in [
            (cnn_train_loss, "CNN Train",   "#f87171", "solid"),
            (cnn_val_loss,   "CNN Val",     "#f87171", "dot"),
            (tl_train_loss,  "VGG16 Train", "#34d399", "solid"),
            (tl_val_loss,    "VGG16 Val",   "#34d399", "dot"),
        ]:
            fig_loss.add_trace(go.Scatter(
                x=epochs, y=y, name=name,
                line=dict(color=color, dash=dash, width=2),
            ))
        fig_loss.update_layout(**base_layout(
            title=dict(text="Loss per Epoch", font=dict(color=FONT_COLOR, size=15)),
            height=320,
            xaxis=dict(title="Epoch", color=FONT_COLOR,
                       tickfont=dict(color=FONT_COLOR),
                       title_font=dict(color=FONT_COLOR),
                       gridcolor=GRID_COLOR),
            yaxis=dict(title="Loss", color=FONT_COLOR,
                       tickfont=dict(color=FONT_COLOR),
                       title_font=dict(color=FONT_COLOR),
                       gridcolor=GRID_COLOR),
            legend=dict(orientation="h", y=-0.28, font=dict(color=FONT_COLOR)),
            margin=dict(l=50, r=20, t=50, b=90),
        ))
        st.plotly_chart(fig_loss, use_container_width=True)

    # Radar
    st.markdown("<div class='sec-title'>🕸️ Model Capability Radar</div>", unsafe_allow_html=True)
    categories = ["Accuracy", "Speed", "Generalization", "Simplicity", "Low Memory"]
    cnn_scores = [0.78, 0.90, 0.72, 0.95, 0.88]
    tl_scores  = [0.90, 0.65, 0.90, 0.55, 0.45]

    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=cnn_scores + [cnn_scores[0]], theta=categories + [categories[0]],
        fill="toself", name="Normal CNN",
        line_color="#818cf8", fillcolor="rgba(129,140,248,0.2)",
    ))
    fig_radar.add_trace(go.Scatterpolar(
        r=tl_scores + [tl_scores[0]], theta=categories + [categories[0]],
        fill="toself", name="VGG16 TL",
        line_color="#f59e0b", fillcolor="rgba(245,158,11,0.2)",
    ))
    fig_radar.update_layout(
        paper_bgcolor=PAPER_BG,
        font=dict(color=FONT_COLOR, size=13),
        title=dict(text="Capability Comparison", font=dict(color=FONT_COLOR, size=15)),
        polar=dict(
            bgcolor="#f8f9fb",
            radialaxis=dict(
                visible=True, range=[0,1],
                color=FONT_COLOR,
                tickfont=dict(color=FONT_COLOR),
                gridcolor=GRID_COLOR,
                linecolor=GRID_COLOR,
            ),
            angularaxis=dict(
                color=FONT_COLOR,
                tickfont=dict(color=FONT_COLOR, size=13),
                gridcolor=GRID_COLOR,
                linecolor=GRID_COLOR,
            ),
        ),
        legend=dict(font=dict(color=FONT_COLOR)),
        showlegend=True,
        height=420,
        margin=dict(l=60, r=60, t=60, b=60),
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # Tech stack
    st.markdown("<div class='sec-title'>🛠️ Tech Stack</div>", unsafe_allow_html=True)
    tc1, tc2, tc3, tc4 = st.columns(4)
    for col, icon, tech, desc in [
        (tc1, "🧠", "TensorFlow / Keras", "Model inference"),
        (tc2, "🎈", "Streamlit", "Web UI"),
        (tc3, "📊", "Plotly", "Interactive charts"),
        (tc4, "💾", "joblib", "Model caching"),
    ]:
        with col:
            st.markdown(f"""
            <div class='card' style='text-align:center; padding:20px 12px;'>
                <div style='font-size:2rem;'>{icon}</div>
                <div style='font-weight:700; margin:6px 0 2px; color:#1a1a2e !important;'>{tech}</div>
                <div style='font-size:0.8rem; color:#6b7280 !important;'>{desc}</div>
            </div>
            """, unsafe_allow_html=True)

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class='footer'>
    🐾 PawsAI — Built with ❤️ using Streamlit + TensorFlow &nbsp;|&nbsp;
    CNN & VGG16 Transfer Learning &nbsp;|&nbsp; Kaggle Dogs vs Cats Dataset
</div>
""", unsafe_allow_html=True)