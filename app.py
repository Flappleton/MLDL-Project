# --- START OF FILE app.py ---

import streamlit as st
import tensorflow as tf
import numpy as np
import hashlib
from PIL import Image
import os
from utils import preprocess_image, get_dominant_color

# ==========================================
# 1. PAGE CONFIGURATION & THEME
# ==========================================
st.set_page_config(page_title="AI Fashion Stylist", page_icon="✨", layout="wide")

# ==========================================
# 2. SESSION STATE INIT (FOR HISTORY)
# ==========================================
if 'history' not in st.session_state:
    st.session_state.history = []
if 'current_file_hash' not in st.session_state:
    st.session_state.current_file_hash = None

# ==========================================
# 3. MODEL & DATA LOADING
# ==========================================
@st.cache_resource 
def load_model():
    model_path = 'fashion_model.keras'
    if not os.path.exists(model_path):
        return None
    return tf.keras.models.load_model(model_path)

model = load_model()

class_names =['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

umbrella_map = {
    '👕 Tops / Shirts':['T-shirt/top', 'Pullover', 'Shirt'],
    '👖 Bottoms / Pants':['Trouser'],
    '👗 Dresses': ['Dress'],
    '🧥 Outerwear / Coats': ['Coat'],
    '👟 Footwear': ['Sandal', 'Sneaker', 'Ankle boot'],
    '👜 Bags / Accessories': ['Bag']
}

# ==========================================
# 4. ENHANCED STYLIST LOGIC
# ==========================================
OUTFIT_COMPATIBILITY = {
    '👕 Tops / Shirts': ['👖 Bottoms / Pants'],
    '👖 Bottoms / Pants': ['👕 Tops / Shirts', '🧥 Outerwear / Coats', '👟 Footwear'],
    '👗 Dresses': ['🧥 Outerwear / Coats', '👟 Footwear', '👜 Bags / Accessories'],
    '🧥 Outerwear / Coats': ['👕 Tops / Shirts', '👖 Bottoms / Pants', '👗 Dresses'],
}

def check_history_for_outfits(current_item_umbrella_cat, current_item_color):
    """Scans session history for compatible items to suggest an outfit."""
    recommendations = []
    compatible_categories = OUTFIT_COMPATIBILITY.get(current_item_umbrella_cat, [])
    history_to_check = [item for item in st.session_state.history if item['hash'] != st.session_state.current_file_hash]
    if not history_to_check: return recommendations

    for past_item in history_to_check:
        past_item_umbrella_cat = ""
        for umbrella, sub_cats in umbrella_map.items():
            if past_item['base_category'] in sub_cats:
                past_item_umbrella_cat = umbrella
                break
        
        if past_item_umbrella_cat in compatible_categories:
            rec = f"This **{current_item_color} {current_item_umbrella_cat.split('/')[0].strip()}** could pair well with the **{past_item['color']} {past_item['category']}** you uploaded earlier!"
            recommendations.append(rec)
            break
            
    return recommendations

def get_outfit_recommendation(color, umbrella_category, base_category):
    """Provides more specific advice based on the exact item type."""
    if color in ["Black", "White", "Gray", "Beige", "Navy"]:
        if "Tops" in umbrella_category:
            if base_category == 'Shirt': return "A timeless classic. Wear it with dark wash jeans for a smart look or unbuttoned over a white tee for a casual vibe."
            return "This neutral top is a versatile base. Pair it with classic Blue Denim jeans or some statement-colored trousers."
        elif "Bottoms" in umbrella_category: return "This neutral bottom pairs perfectly with a bright graphic tee or a richly colored (like Burgundy or Forest Green) pullover."
        elif "Footwear" in umbrella_category: return "These shoes are highly versatile. Wear them with cuffed chinos, dark wash jeans, or even tailored shorts."
    else:
        if "Tops" in umbrella_category:
            if base_category == 'Pullover': return f"Let this vibrant {color} pullover be the star. Pair it with neutral Black, Beige, or Gray trousers to make it pop."
            return f"Let this {color} piece stand out! Pair it with neutral Black or Beige bottoms."
        elif "Bottoms" in umbrella_category: return f"Balance these {color} pants with a simple White or Gray top to avoid clashing. A classic denim jacket would also work well."
        elif "Footwear" in umbrella_category: return f"Make these {color} shoes the focal point. Match them with small accessories (like a watch strap or bracelet) of a similar hue."
    return "This is a great statement piece. Keep the rest of your outfit minimal to let it shine!"

# ==========================================
# 5. SIDEBAR: SESSION HISTORY
# ==========================================
with st.sidebar:
    st.title("🕒 Session History")
    st.write("Items processed in this session:")
    
    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.session_state.current_file_hash = None
        st.rerun()

    if not st.session_state.history:
        st.info("No items processed yet.")
    else:
        for item in st.session_state.history:
            with st.container(border=True):
                st.image(item['image'], use_container_width=True)
                st.markdown(f"**{item['color']} {item['category']}**")
                st.caption(f"Confidence: {item['conf']}%")

# ==========================================
# 6. MAIN PAGE UI
# ==========================================
st.title("✨ AI Fashion Stylist & Classifier")
st.markdown("Upload clothing to automatically classify it, extract its color, and generate personalized outfit recommendations.")

if model is None:
    st.error("⚠️ **Model Not Found!** Please run `python train.py` in your terminal to train and create the model file.", icon="🤖")
    st.stop()
    
st.divider()
uploaded_file = st.file_uploader("Upload a high-quality image of a single clothing item...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # --- PROCESSING & DASHBOARD LOGIC ---
    file_hash = hashlib.md5(uploaded_file.getvalue()).hexdigest()
    image = Image.open(uploaded_file)
    
    col_img, col_dash = st.columns([1, 1.5], gap="large")
    
    with col_img:
        st.image(image, caption='Original Upload', use_container_width=True)
        
    with col_dash:
        if file_hash != st.session_state.current_file_hash:
            with st.spinner("🤖 AI is analyzing..."):
                img_array, _ = preprocess_image(image)
                extracted_color = get_dominant_color(image)
                predictions = model.predict(img_array)[0]
                best_base_index = np.argmax(predictions)
                best_base_class = class_names[best_base_index]
                umbrella_probs = {u: sum([predictions[class_names.index(s)] for s in sc]) for u, sc in umbrella_map.items()}
                best_umbrella = max(umbrella_probs, key=umbrella_probs.get)
                best_umbrella_conf = umbrella_probs[best_umbrella] * 100
                st.session_state.current_file_hash = file_hash
                st.session_state.history.insert(0, {
                    "hash": file_hash, "image": image, "category": best_umbrella.split(" ")[1],
                    "base_category": best_base_class, "color": extracted_color, "conf": round(best_umbrella_conf, 1)
                })
                st.rerun()
                
        current_item = st.session_state.history[0]
        extracted_color = current_item['color']
        best_base_class = current_item['base_category']
        best_umbrella_conf = current_item['conf']
        best_umbrella = ""
        for umbrella, sub_cats in umbrella_map.items():
            if best_base_class in sub_cats:
                best_umbrella = umbrella; break

        history_recommendations = check_history_for_outfits(best_umbrella, extracted_color)
        granular_recommendation = get_outfit_recommendation(extracted_color, best_umbrella, best_base_class)

        if best_umbrella_conf < 45.0:
            st.error("⚠️ **Anomaly Detected!**", icon="🤖")
            st.write("Confidence is too low. This may not be a standard clothing item or the lighting is unusual. Please try a different image.")
        else:
            with st.container(border=True):
                st.markdown("### 🤖 Phase 1: Deep Learning Analysis")
                m1, m2 = st.columns(2)
                m1.metric(label="Umbrella Category", value=best_umbrella)
                m2.metric(label="Exact Base Match", value=best_base_class)
                st.progress(int(best_umbrella_conf), text=f"{best_umbrella_conf:.1f}% Confidence")
            st.write("") 
            with st.container(border=True):
                st.markdown("### 🎨 Phase 2: AI Stylist")
                st.markdown(f"**Detected Dominant Color:** `{extracted_color}`")
                if history_recommendations:
                    for rec in history_recommendations: st.success(f"💡 **Outfit Idea:** {rec}", icon="👕")
                st.info(f"💡 **Style Advice:** {granular_recommendation}", icon="⭐")
            st.write("") 
            with st.expander("🛠️ Inside the Black Box (Technical Analysis)"):
                _, processed_img = preprocess_image(image)
                img_array, _ = preprocess_image(image)
                predictions = model.predict(img_array)[0]
                umbrella_probs = {u: sum([predictions[class_names.index(s)] for s in sc]) for u, sc in umbrella_map.items()}
                tech_col1, tech_col2 = st.columns([1, 2])
                with tech_col1:
                    display_img = processed_img.resize((150, 150), Image.Resampling.NEAREST)
                    st.image(display_img, caption="AI Matrix View (28x28)", use_container_width=True)
                with tech_col2:
                    st.write("Probability Distribution:")
                    st.bar_chart(umbrella_probs)

else:
    # --- CLEANER HOMEPAGE UI ---
    st.info("Welcome! To begin, upload a clothing image using the browser above.", icon="👋")

    st.subheader("How It Works", divider='rainbow')
    
    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        st.markdown("<h4 style='text-align: center;'>👕 Step 1: Classify Item</h4>", unsafe_allow_html=True)
        st.markdown("The app uses a **Convolutional Neural Network (CNN)** to identify the type of clothing you've uploaded, from shirts and trousers to coats and bags.")
    
    with col2:
        st.markdown("<h4 style='text-align: center;'>🎨 Step 2: Extract Color</h4>", unsafe_allow_html=True)
        st.markdown("A **K-Means Clustering** algorithm analyzes the image's pixels to find the most dominant color. This allows the AI to give color-specific, practical style advice.")
        
    with col3:
        st.markdown("<h4 style='text-align: center;'>✨ Step 3: Get Advice</h4>", unsafe_allow_html=True)
        st.markdown("A smart recommendation engine combines the item class and color to provide **personalized styling tips** and even suggest pairings with other items in your session.")

# --- END OF FILE app.py ---