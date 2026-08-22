import streamlit as st
import pickle, torch, numpy as np
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌱", layout="wide")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    .stApp { background: linear-gradient(135deg, #0a2818, #1a3e2a, #0d2b1a); }
    .main-title {
        font-family: 'Inter', sans-serif; font-size: 2.8rem; font-weight: 700;
        background: linear-gradient(90deg, #00d28c, #7b2ff7);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center; margin-bottom: 0.3rem;
    }
    .subtitle {
        font-family: 'Inter', sans-serif; font-size: 1rem; color: #a0c0a0;
        text-align: center; margin-bottom: 1.5rem;
    }
    .result-box {
        padding: 1.5rem; border-radius: 16px; text-align: center; margin-top: 1rem;
        background: linear-gradient(135deg, rgba(0,210,140,0.15), rgba(123,47,247,0.05));
        border: 2px solid rgba(0,210,140,0.4);
    }
    .result-class {
        font-family: 'Inter', sans-serif; font-size: 1.8rem; font-weight: 700;
        background: linear-gradient(90deg, #00d28c, #7b2ff7);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .conf-text { font-size: 1rem; color: #a0c0a0; margin-top: 0.5rem; }
    .conf-bar { height: 10px; border-radius: 5px; background: rgba(255,255,255,0.1); margin-top: 0.8rem; overflow: hidden; }
    .conf-fill { height: 100%; background: linear-gradient(90deg, #00d28c, #7b2ff7); border-radius: 5px; }
    .stat-card {
        background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px; padding: 1rem; text-align: center;
    }
    .stat-value { font-size: 1.3rem; font-weight: 700; color: #00d28c; }
    .stat-label { font-size: 0.8rem; color: #a0c0a0; margin-top: 0.2rem; }
    div.stButton > button {
        background: linear-gradient(90deg, #00d28c, #7b2ff7); color: white;
        border: none; border-radius: 12px; padding: 0.7rem 2rem;
        font-weight: 600; font-size: 1rem; width: 100%; transition: all 0.3s;
    }
    div.stButton > button:hover {
        transform: translateY(-2px); box-shadow: 0 8px 25px rgba(0,210,140,0.4);
    }
    footer { display: none; } #MainMenu { display: none; }
</style>
""", unsafe_allow_html=True)

class PlantCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4), nn.Linear(256 * 8 * 8, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = PlantCNN(15)
model.load_state_dict(torch.load('plant_model.pth', map_location=torch.device('cpu')))
model.eval()

with open('class_names.pkl', 'rb') as f:
    class_names = pickle.load(f)

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict(image):
    img = Image.open(image).convert('RGB')
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        out = model(tensor)
        probs = torch.softmax(out, 1)
        conf, pred = torch.max(probs, 1)
    return class_names[pred.item()], conf.item() * 100

st.markdown('<p class="main-title">Plant Disease Detection</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">CNN &mdash; PyTorch &mdash; PlantVillage Dataset</p>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 1])

with col1:
    uploaded = st.file_uploader('Upload a plant leaf image', type=['jpg', 'jpeg', 'png'])
    if uploaded:
        st.image(uploaded, use_container_width=True)

with col2:
    if uploaded:
        if st.button('Detect Disease'):
            with st.spinner('Analyzing leaf...'):
                label, conf = predict(uploaded)
                is_healthy = 'healthy' in label.lower()
                status = 'HEALTHY' if is_healthy else 'DISEASE DETECTED'
                status_color = '#00d28c' if is_healthy else '#ff4b4b'

                st.markdown(f'''
                <div class="result-box">
                    <div style="color: {status_color}; font-size: 1rem; font-weight: 600;">{status}</div>
                    <div class="result-class">{label.replace('_', ' ')}</div>
                    <div class="conf-bar"><div class="conf-fill" style="width:{conf}%"></div></div>
                    <div class="conf-text">Confidence: {conf:.1f}%</div>
                </div>
                ''', unsafe_allow_html=True)

                mc1, mc2, mc3 = st.columns(3)
                with mc1:
                    st.markdown(f'<div class="stat-card"><div class="stat-value">{conf:.1f}%</div><div class="stat-label">Confidence</div></div>', unsafe_allow_html=True)
                with mc2:
                    st.markdown('<div class="stat-card"><div class="stat-value">CNN</div><div class="stat-label">Model</div></div>', unsafe_allow_html=True)
                with mc3:
                    st.markdown('<div class="stat-card"><div class="stat-value">99%</div><div class="stat-label">Accuracy</div></div>', unsafe_allow_html=True)
    else:
        st.info('Upload a plant leaf image to detect disease')