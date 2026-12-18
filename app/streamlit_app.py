import streamlit as st
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from src.models.unet import UNet
from src.diffusion.noise_scheduler import NoiseScheduler
from src.diffusion.samplers import sample_ddim, sample_ddpm

st.set_page_config(page_title="DiffusionLab", page_icon="🧪", layout="wide")
st.title("🧪 DiffusionLab")
st.caption("Explore DDPM image generation, denoising and sampling strategies.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt_path = st.sidebar.text_input("Checkpoint path", "checkpoints/latest.pt")
timesteps = st.sidebar.number_input("Training diffusion timesteps", 100, 2000, 1000, 100)
channels = st.sidebar.selectbox("Sampler", ["DDIM", "DDPM"])
steps = st.sidebar.slider("DDIM inference steps", 10, 1000, 50, 10)
count = st.sidebar.slider("Images to generate", 1, 16, 4)

@st.cache_resource
def load_model(path, tsteps):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = UNet(base_channels=int(cfg.get("base_channels", 64))).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    sched = NoiseScheduler(int(cfg.get("timesteps", tsteps)), cfg.get("schedule", "linear")).to(device)
    return model, sched

if not Path(ckpt_path).exists():
    st.warning("No checkpoint found. Train the model first with `python -m src.training.train`.")
else:
    try:
        model, scheduler = load_model(ckpt_path, timesteps)
        if st.button("Generate images", type="primary"):
            with st.spinner("Sampling..."):
                if channels == "DDIM":
                    images = sample_ddim(model, scheduler, (count, 1, 28, 28), device, steps=steps)
                else:
                    images = sample_ddpm(model, scheduler, (count, 1, 28, 28), device)
                images = (images.clamp(-1, 1) + 1) / 2
            cols = st.columns(min(count, 4))
            for i, img in enumerate(images):
                with cols[i % len(cols)]:
                    fig, ax = plt.subplots()
                    ax.imshow(img[0].cpu(), cmap="gray", vmin=0, vmax=1)
                    ax.axis("off")
                    st.pyplot(fig)
                    plt.close(fig)
    except Exception as e:
        st.error(f"Could not load checkpoint: {e}")

st.markdown("---")
st.markdown("**Research note:** Compare sampling steps and latency under identical checkpoints and hardware.")
