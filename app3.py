import streamlit as st
import joblib
import numpy as np
from PIL import Image
import cv2
import os

# --- SAYFA AYARLARI ---
st.set_page_config(page_title="Zatürre Teşhis Sistemi", page_icon="🫁")

st.title("🫁 Zatürre (Pneumonia) Teşhis Sistemi")
st.write("Röntgen görüntüsünü yükleyerek analizi başlatın.")

# --- MODEL YÜKLEME ---
# app3.py ile model_pneumonia.pkl aynı klasörde olmalı
current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, 'model_pneumonia.pkl')

@st.cache_resource
def load_model():
    try:
        model = joblib.load(model_path)
        return model
    except Exception as e:
        st.error(f"Model dosyası bulunamadı! Lütfen klasörü kontrol edin. Hata: {e}")
        return None

model = load_model()

# --- GÖRÜNTÜ ÖN İŞLEME (Senin eğitim kodunla %100 aynı) ---
def preprocess_image(image):
    # 1. Görüntüyü diziye çevir
    img_array = np.array(image)
    
    # 2. Gri tonlamaya çevir (Eğitimdeki cv2.IMREAD_GRAYSCALE karşılığı)
    if len(img_array.shape) > 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # 3. Boyutu 100x100 yap
    img_resized = cv2.resize(img_array, (100, 100))
    
    # 4. Normalize et (Eğitimdeki img / 255.0 karşılığı)
    img_normalized = img_resized / 255.0
    
    # 5. Düzleştir (Eğitimdeki x.reshape(x.shape[0], -1) karşılığı)
    img_flattened = img_normalized.reshape(1, -1)
    
    return img_flattened

# --- ARAYÜZ ---
uploaded_file = st.file_uploader("Röntgen Görüntüsü Seçin...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None and model is not None:
    # Görüntüyü göster
    image = Image.open(uploaded_file)
    st.image(image, caption='Yüklenen Görüntü', use_container_width=True)
    
    # Butonla tahmini başlat
    if st.button("Analiz Et"):
        with st.spinner('Model analiz yapıyor...'):
            # Ön işlemden geçir
            processed_data = preprocess_image(image)
            
            # Tahmin yap
            prediction = model.predict(processed_data)
            
            # Sonucu göster
            st.markdown("---")
            if prediction[0] == 1:
                st.error("### TAHMİN: ⚠️ ZATÜRRE (Pneumonia)")
                st.write("Model, röntgen görüntüsünde enfeksiyon belirtileri saptadı.")
            else:
                st.success("### TAHMİN: ✅ NORMAL")
                st.write("Model, röntgen görüntüsünde herhangi bir hastalık belirtisi saptamadı.")

elif model is None:
    st.warning("Model yüklenemediği için analiz yapılamıyor.")


# --- BÖLÜM 5: ALT BİLGİ VE YASAL UYARI ---
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: gray; font-size: 12px;">
        Hazırlayan: Zeynep Tekin | Tarih: 25.03.2026<br>
        <strong style="color: red;">YASAL UYARI:</strong> Bu uygulama sadece eğitim ve demo amaçlıdır. 
        Asla tıbbi bir teşhis veya tedavi tavsiyesi olarak kullanılamaz. Kesin teşhis için uzman bir radyolog ve doktor görüşü şarttır.
    </div>
""", unsafe_allow_html=True)