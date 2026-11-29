import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    decode_predictions,
    preprocess_input,
)

MODEL_NAME = "MobileNetV2"

st.set_page_config(page_title="Класифікація зображень", page_icon="🖼️")


@st.cache_resource
def load_model():
    """Завантажує модель один раз і зберігає її в кеші."""
    return MobileNetV2(weights="imagenet")


def predict(model, image, top_k):
    """Повертає top_k пар (назва класу, ймовірність)."""
    resized = image.resize((224, 224))
    batch = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)
    preds = model.predict(preprocess_input(batch), verbose=0)
    return [
        (label.replace("_", " "), float(prob))
        for _, label, prob in decode_predictions(preds, top=top_k)[0]
    ]


st.title("🖼️ Класифікація зображень")
st.write(f"Модель: **{MODEL_NAME}** (Keras Applications, ваги ImageNet)")

# Налаштування в бічній панелі
st.sidebar.header("Налаштування")
top_k = st.sidebar.slider("Кількість варіантів (top-k)", 1, 10, 3)
threshold = st.sidebar.slider("Поріг упевненості, %", 0, 100, 40)

uploaded_file = st.file_uploader(
    "Завантажте зображення", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        # враховуємо поворот фото з телефону та прибираємо прозорість
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception:
        st.error("Не вдалося прочитати файл. Завантажте коректне зображення.")
        st.stop()

    st.image(image, caption="Завантажене зображення")

    with st.spinner("Розпізнаю..."):
        results = predict(load_model(), image, top_k)

    best_label, best_prob = results[0]
    if best_prob * 100 >= threshold:
        st.success(f"Результат: **{best_label}** ({best_prob:.1%})")
    else:
        st.warning(
            f"Модель не впевнена: найкращий варіант «{best_label}» "
            f"має {best_prob:.1%}, а поріг {threshold}%."
        )

    st.subheader(f"Top-{top_k} передбачень")
    for label, prob in results:
        st.progress(min(prob, 1.0), text=f"{label}: {prob:.1%}")
else:
    st.info("Оберіть файл, щоб отримати передбачення.")
