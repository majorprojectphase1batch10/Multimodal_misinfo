import streamlit as st
from PIL import Image
from clip_module import get_clip_score, get_clip_explanation
from text_module import get_text_score
from image_module import get_image_score
st.set_page_config(page_title="Misinformation Detector", page_icon="🔍", layout="centered")
st.title("🔍 Multimodal Misinformation Detector")
st.markdown("**Team 10 | AJIET Mangaluru**")
st.divider()

st.subheader("📝 Step 1: Enter the Post Text")
post_text = st.text_area("Paste the social media post caption here", height=150)

st.subheader("🖼️ Step 2: Upload the Post Image")
uploaded_image = st.file_uploader("Upload the image", type=["jpg","jpeg","png","webp"])
if uploaded_image:
    st.image(Image.open(uploaded_image), caption="Uploaded Image", use_container_width=True)

st.divider()
if st.button("🚀 Analyze Post", type="primary", use_container_width=True):
    if not post_text.strip():
        st.warning("⚠️ Please enter some text.")
    elif uploaded_image is None:
        st.warning("⚠️ Please upload an image.")
    else:
        text_score  = get_text_score(post_text)
        image_score = get_image_score(Image.open(uploaded_image))
        clip_score  = get_clip_score(post_text, Image.open(uploaded_image))
        risk_score  = (0.4 * text_score) + (0.3 * image_score) + (0.3 * clip_score)
        col1, col2, col3 = st.columns(3)
        col1.metric("📝 Text Score",  f"{text_score} / 100")
        col2.metric("🖼️ Image Score", f"{image_score} / 100")
        col3.metric("?? Mismatch Score (0=Match, 100=No Match)",  f"{clip_score} / 100")
        st.divider()
        st.markdown(f"### Final Risk Score: **{risk_score:.1f} / 100**")
        st.progress(risk_score / 100)
        if risk_score > 50:
            st.error(f"🔴 FLAGGED AS SUSPICIOUS — Risk score: {risk_score:.1f}/100")
        else:
            st.success(f"🟢 LIKELY CREDIBLE — Risk score: {risk_score:.1f}/100")