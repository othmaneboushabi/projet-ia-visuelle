import sys
from pathlib import Path

import streamlit as st
from PIL import Image
import torch
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models import ResidualSuperResolution


st.set_page_config(page_title="Super-resolution x2/x4", layout="wide")
st.title("Super-resolution a faible cout")
st.caption("Comparez une agrandissement bicubique a un reseau residual léger.")

scale = st.selectbox("Facteur d'agrandissement", [2, 4], index=0)
method = st.radio("Méthode", ["Bicubique", "Réseau résidual"], horizontal=True)
uploaded = st.file_uploader("Choisir une image", type=["png", "jpg", "jpeg", "webp"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    lr = image
    output_size = (lr.width * scale, lr.height * scale)

    if method == "Bicubique":
        result = lr.resize(output_size, Image.Resampling.BICUBIC)
    else:
        checkpoint = ROOT / "results" / "checkpoints" / f"residual_x{scale}.pt"
        if not checkpoint.exists():
            st.warning(
                f"Modèle absent. Entraînez-le sur Colab, téléchargez residual_x{scale}.pt "
                "et placez-le dans results/checkpoints/."
            )
            result = lr.resize(output_size, Image.Resampling.BICUBIC)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = ResidualSuperResolution(scale).to(device)
            model.load_state_dict(torch.load(checkpoint, map_location=device))
            model.eval()
            lr_tensor = TF.to_tensor(lr).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model(lr_tensor).clamp(0, 1).cpu().squeeze(0)
            result = TF.to_pil_image(pred)

    col1, col2 = st.columns(2)
    col1.image(lr, caption=f"Image basse résolution ({lr.width} x {lr.height})",
               use_container_width=True)
    col2.image(result, caption=f"Sortie {method} ({result.width} x {result.height})",
               use_container_width=True)
