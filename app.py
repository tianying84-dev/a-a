import streamlit as st
from PIL import Image
from transformers import pipeline

st.title("🍱 AI 食物识别系统 Food-101版")

@st.cache_resource
def load_model():
    return pipeline(
        "image-classification",
        model="nateraw/food"
    )

classifier = load_model()

calories = {
    "pizza": "约 266 kcal / 100g",
    "hamburger": "约 295 kcal / 100g",
    "sushi": "约 150 kcal / 100g",
    "ramen": "约 436 kcal / 碗",
    "ice_cream": "约 207 kcal / 100g",
    "steak": "约 271 kcal / 100g",
    "fried_rice": "约 188 kcal / 100g",
    "donuts": "约 452 kcal / 100g",
}

uploaded_file = st.file_uploader("上传食物图片", type=["jpg", "png", "jpeg"])
camera_image = st.camera_input("或者直接拍照识别")

image_file = uploaded_file or camera_image

if image_file:
    image = Image.open(image_file).convert("RGB")
    st.image(image, caption="上传的食物图片", use_container_width=True)

    results = classifier(image)
    best = results[0]

    label = best["label"]
    score = best["score"] * 100

    st.success("识别完成！")
    st.subheader(f"🍽 识别结果：{label}")
    st.write(f"置信度：{score:.2f}%")

    if label in calories:
        st.write(f"🔥 参考热量：{calories[label]}")
    else:
        st.write("🔥 参考热量：暂无数据，可后续补充")

    st.write("💡 建议：识别结果仅供参考，复杂菜品可能会识别不准。")

    google_url = f"https://www.google.com/search?q={label}+栄養バランス"
    st.link_button(
        "🔍 查看详细健康信息",
        google_url
    )