"""
Demo ACV — detector de objeto em frame de telescópio (CNN-B, treinada do zero).

IMPORTANTE: o modelo foi treinado em frames SINTÉTICOS do tipo SpotGEO. Para vê-lo
classificar corretamente, use os botões "Gerar exemplo..." (frames sintéticos, o domínio
do modelo). Frames REAIS do SpotGEO tendem a "limpo" — é o domain shift documentado no
RELATORIO.md §5.1 (o objeto real tem SNR~1, quase invisível num frame isolado), não um bug.
"""
import streamlit as st, numpy as np, tensorflow as tf
from tensorflow import keras
from PIL import Image

st.set_page_config(page_title="Detector de objeto orbital — ACV", layout="centered")

@st.cache_resource
def load():
    m = keras.models.load_model("cnn_b_debris.keras", compile=False)
    MEAN, STD, SIZE = open("meta.txt").read().split(",")
    return m, float(MEAN), float(STD), int(SIZE)

m, MEAN, STD, SIZE = load()
NAMES = ["limpo", "objeto"]


def make_frame(size=64, rng=None, with_object=True,
               n_streaks=(4, 10), streak_len=(8, 22), streak_amp=(0.08, 0.25),
               psf_streak=0.70, psf_obj=2.2, obj_peak=(0.30, 0.90),
               sky_bg=(0.18, 0.28), noise_sigma=0.018):
    """Mesmo gerador físico do notebook (estrelas = rastros; objeto GEO = ponto)."""
    if rng is None:
        rng = np.random.default_rng()
    sky = float(rng.uniform(*sky_bg)); grad = rng.uniform(-0.02, 0.02, 2)
    yy, xx = np.mgrid[0:size, 0:size]
    img = (sky + grad[0]*(xx-size/2)/size + grad[1]*(yy-size/2)/size).astype(np.float32)
    img += rng.normal(0.0, noise_sigma, (size, size)).astype(np.float32)
    ang = rng.uniform(0, np.pi); L = rng.uniform(*streak_len)
    n = int(rng.integers(n_streaks[0], n_streaks[1] + 1))
    for _ in range(n):
        cx, cy = rng.uniform(-2, size + 2, 2); amp = rng.uniform(*streak_amp)
        s = psf_streak * rng.uniform(0.8, 1.2)
        for t in np.linspace(-L/2, L/2, int(max(4, L))):
            px = cx + t*np.cos(ang); py = cy + t*np.sin(ang)
            img += amp * np.exp(-(((xx-px)**2 + (yy-py)**2) / (2*s*s)))
    if with_object:
        cx, cy = rng.uniform(size*0.15, size*0.85, 2); amp = rng.uniform(*obj_peak)
        img += amp * np.exp(-(((xx-cx)**2 + (yy-cy)**2) / (2*psf_obj**2)))
    return np.clip(img, 0, 1).astype(np.float32)


def classify(im01):
    """im01: array float [0,1] em SIZE×SIZE."""
    x = ((im01 - MEAN) / STD)[None, ..., None]
    p = tf.nn.softmax(m.predict(x, verbose=0)[0]).numpy()
    return int(p.argmax()), p


st.title("Detector de objeto em frame de telescópio")
st.caption("CNN-B implementada do zero (Keras) · Global Solution 2026/1 · Indústria Espacial")

st.info(
    "**Como demonstrar:** o modelo foi treinado em frames **sintéticos** do tipo SpotGEO — use os "
    "botões abaixo para gerar um frame de exemplo e ver a classificação. Frames **reais** do SpotGEO "
    "tendem a `limpo` por *domain shift* (objeto real tem SNR~1; ver RELATORIO §5.1) — é esperado, não é bug."
)

c1, c2 = st.columns(2)
gen_obj = c1.button("🛰️ Gerar exemplo COM objeto", use_container_width=True)
gen_clean = c2.button("🌑 Gerar exemplo LIMPO", use_container_width=True)

if gen_obj or gen_clean:
    rng = np.random.default_rng(int(np.random.SeedSequence().generate_state(1)[0]))
    st.session_state["frame"] = make_frame(size=SIZE, rng=rng, with_object=gen_obj)
    st.session_state["truth"] = "objeto" if gen_obj else "limpo"

st.markdown("— ou envie seu próprio frame em tons de cinza —")
f = st.file_uploader("Frame (PNG/JPG/TIF)", type=["png", "jpg", "jpeg", "tif"])
if f:
    st.session_state["frame"] = np.asarray(
        Image.open(f).convert("L").resize((SIZE, SIZE)), np.float32) / 255.0
    st.session_state["truth"] = None

if "frame" in st.session_state:
    im = st.session_state["frame"]
    k, p = classify(im)
    col_img, col_res = st.columns([1, 1])
    with col_img:
        st.image(im, width=220, clamp=True, caption="frame 64×64 (entrada da CNN)")
    with col_res:
        icon = "🛰️" if k == 1 else "🌑"
        st.subheader(f"{icon} {NAMES[k]} — {p[k]*100:.1f}%")
        st.bar_chart({NAMES[i]: float(p[i]) for i in range(2)})
        truth = st.session_state.get("truth")
        if truth:
            ok = (truth == NAMES[k])
            st.write(("✅ " if ok else "⚠️ ") + f"verdade: **{truth}**")
else:
    st.write("Clique em um dos botões acima para gerar um frame de exemplo.")
