import base64, hashlib, html, io, json, shutil
from datetime import datetime
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

LABELS = {"glioma": "Glioma", "meningioma": "Meningioma",
          "notumor": "No tumour", "pituitary": "Pituitary tumour"}
COLORS = {"glioma": "#C2355A", "meningioma": "#D98A0B",
          "notumor": "#1D8A6E", "pituitary": "#4A55C7"}

st.set_page_config(page_title="Brain Tumor Classifier", page_icon="🧠", layout="centered")

st.markdown("""
<style>
.block-container {max-width: 820px; padding-top: 3rem;}
h1, h2, h3, .verdict {font-family: Georgia, serif;}
.masthead {border-top: 8px solid #14324A; border-bottom: 1px solid #14324A;
           padding: 18px 0; margin-bottom: 24px; text-align: center;}
.masthead h1 {margin: 0; padding: 0; color: #14324A;}
.film {background: #000; padding: 24px; text-align: center; margin: 20px 0;}
.film img {max-width: 100%; max-height: 380px;}
.verdict {font-size: 2.4rem; color: #14324A; text-align: center; margin: 8px 0;}
.strip {display: flex; height: 34px; margin: 18px 0; background: #ddd;}
.row {display: flex; justify-content: space-between; padding: 10px 0;
      border-bottom: 1px dotted #9AA9B5;}
.dot {display: inline-block; width: 12px; height: 12px; margin-right: 10px;}
</style>
<div class="masthead">
  <h1>Brain Tumor Classifier</h1>
  <div>A brain tumour classification study. Not for medical diagnosis.</div>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    model = keras.models.load_model("model.keras")
    with open("class_names.json") as f:
        return model, json.load(f)


HISTORY = Path("history")
LOG = HISTORY / "log.json"


def read_history():
    return json.loads(LOG.read_text()) if LOG.exists() else []


def save_scan(key, img, filename, result, score):
    records = [r for r in read_history() if r["id"] != key]
    HISTORY.mkdir(exist_ok=True)
    thumb = img.copy()
    thumb.thumbnail((200, 200))
    thumb.save(HISTORY / f"{key}.png")
    records.append({"id": key, "time": datetime.now().strftime("%d %b %Y, %H:%M"),
                    "file": filename, "result": result, "score": score})
    LOG.write_text(json.dumps(records))


model, names = load()
saved = st.session_state.setdefault("saved", set())
read_tab, history_tab, about_tab = st.tabs(["Read a scan", "History", "Model record"])

with read_tab:
    file = st.file_uploader("Choose a brain MRI image", type=["jpg", "jpeg", "png"])
    if file:
        img = Image.open(file).convert("RGB")
        x = np.array(img.resize((224, 224), Image.BILINEAR), dtype="float32")[None]
        probs = model.predict(x, verbose=0)[0]
        order = np.argsort(probs)[::-1]
        best = names[order[0]]

        key = hashlib.md5(file.getvalue()).hexdigest()
        if key not in saved:
            save_scan(key, img, file.name, LABELS[best], float(probs[order[0]]))
            saved.add(key)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        data = base64.b64encode(buf.getvalue()).decode()

        strip = "".join(
            f'<div style="width:{probs[i] * 100:.2f}%;background:{COLORS[names[i]]}"></div>'
            for i in order)
        rows = "".join(
            f'<div class="row"><span><span class="dot" style="background:{COLORS[names[i]]}">'
            f'</span>{LABELS[names[i]]}</span><b>{probs[i]:.1%}</b></div>'
            for i in order)

        st.markdown(
            f'<div class="film"><img src="data:image/png;base64,{data}" '
            f'alt="{html.escape(file.name)}"></div>'
            f'<div class="verdict">{LABELS[best]}</div>'
            f'<div class="strip">{strip}</div>{rows}',
            unsafe_allow_html=True)

        if probs[order[0]] < 0.7:
            st.warning("The model is unsure about this image.")
        st.caption("These are model scores. A high score can still be wrong.")

with history_tab:
    records = read_history()
    if not records:
        st.info("No scans yet. Scans you check will be listed here.")
    else:
        st.write(f"Scans saved: {len(records)}")
        for r in reversed(records):
            pic, info = st.columns([1, 3])
            pic.image(str(HISTORY / f"{r['id']}.png"), width=110)
            info.text(f"{r['result']} ({r['score']:.0%})\n{r['file']}\n{r['time']}")
            st.divider()
        sure = st.checkbox("I want to delete all history")
        if st.button("Delete history", disabled=not sure):
            shutil.rmtree(HISTORY)
            st.rerun()

with about_tab:
    st.subheader("How it performs")
    a, b = st.columns(2)
    a.metric("Test accuracy", "86%")
    b.metric("Average tumour recall", "82%")
    st.write("EfficientNetB0, fine-tuned and tested on 1,600 images.")
    st.subheader("Known limits")
    st.write("It found only 70% of gliomas, and some tumour scans are read as no tumour. "
             "It has not been clinically validated.")