import streamlit as st, numpy as np, tensorflow as tf
from tensorflow import keras
from PIL import Image

m = keras.models.load_model("cnn_b_debris.keras")
MEAN, STD, SIZE = open("meta.txt").read().split(",")
MEAN = float(MEAN); STD = float(STD); SIZE = int(SIZE)
NAMES = ["limpo", "objeto"]

st.title("Detector de objeto em frame de telescopio (CNN do zero, Keras)")
st.caption("Treinado em frames sinteticos do tipo SpotGEO. Envie um frame em tons de cinza.")

f = st.file_uploader("Frame em tons de cinza", type=["png", "jpg", "jpeg", "tif"])
if f:
    im = np.asarray(Image.open(f).convert("L").resize((SIZE, SIZE)), np.float32) / 255.0
    x = ((im - MEAN) / STD)[None, ..., None]
    p = tf.nn.softmax(m.predict(x, verbose=0)[0]).numpy()
    k = int(p.argmax())
    st.image(im, width=200, clamp=True)
    st.success(f"{NAMES[k]} — confianca {p[k]*100:.1f}%")
