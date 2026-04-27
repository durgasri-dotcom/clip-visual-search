import streamlit as st
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import requests
import torch
from io import BytesIO

st.set_page_config(page_title="CLIP Visual Search", page_icon="🔍", layout="wide")
st.title("🔍 CLIP Visual Search Engine")
st.markdown("**Multimodal AI** — Search images using natural language queries")
st.markdown("*Built with OpenAI CLIP + HuggingFace Transformers*")

SAMPLE_IMAGES = {
    "dog": "https://images.dog.ceo/breeds/labrador/n02099712_4323.jpg",
    "cat": "https://picsum.photos/seed/cat/400/400",
    "mountain": "https://picsum.photos/seed/mountain/400/400",
    "city": "https://picsum.photos/seed/city/400/400",
    "food": "https://picsum.photos/seed/food/400/400",
    "car": "https://picsum.photos/seed/car/400/400",
    "forest": "https://picsum.photos/seed/forest/400/400",
    "beach": "https://picsum.photos/seed/beach/400/400",
}

@st.cache_resource
def load_clip_model():
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return model, processor

@st.cache_data
def load_images():
    images = {}
    headers = {"User-Agent": "Mozilla/5.0"}
    for label, url in SAMPLE_IMAGES.items():
        try:
            response = requests.get(url, timeout=15, headers=headers)
            response.raise_for_status()
            img = Image.open(BytesIO(response.content)).convert("RGB")
            img = img.resize((224, 224))
            images[label] = img
            st.write(f"Loaded: {label}")
        except Exception as e:
            st.write(f"Failed {label}: {e}")
    return images

def compute_similarity(query, images, model, processor):
    image_list = list(images.values())
    labels = list(images.keys())
    inputs = processor(
        text=[query],
        images=image_list,
        return_tensors="pt",
        padding=True
    )
    with torch.no_grad():
        outputs = model(**inputs)
        probs = outputs.logits_per_text.softmax(dim=1).numpy()[0]
    return sorted(zip(labels, probs), key=lambda x: x[1], reverse=True)

with st.spinner("Loading CLIP model..."):
    model, processor = load_clip_model()

with st.spinner("Loading sample images..."):
    images = load_images()

st.success(f"Model loaded! {len(images)} images ready.")
st.divider()

query = st.text_input(
    "Enter a text query:",
    placeholder="e.g. 'a dog playing outside' or 'snowy mountain peak'",
    value="a cute animal"
)

if st.button("Search", type="primary") and query:
    with st.spinner(f"Computing CLIP similarity for: '{query}'"):
        results = compute_similarity(query, images, model, processor)

    st.subheader(f"Results for: '{query}'")
    cols = st.columns(4)
    for i, (label, score) in enumerate(results[:4]):
        with cols[i]:
            if label in images:
                st.image(images[label], caption=f"{label}", use_container_width=True)
                st.metric("Similarity", f"{score:.3f}")
                if i == 0:
                    st.success("Best Match")

    st.divider()
    st.subheader("All Similarity Scores")
    for label, score in results:
        st.progress(float(score), text=f"{label}: {score:.4f}")

st.divider()
st.markdown("""
### How This Works
**CLIP (Contrastive Language-Image Pretraining)** learns joint embeddings of images
and text in the same vector space enabling zero-shot image retrieval from natural
language queries. This is the same vision-language architecture powering
**Adobe Firefly**, **DALL-E**, and **Stable Diffusion** text encoders.

**Model:** openai/clip-vit-base-patch32  
**Architecture:** Vision Transformer (ViT-B/32) + Text Transformer  
**Embedding dim:** 512  
""")