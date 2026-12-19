import io
import os
import sys
import time
from pathlib import Path

# Streamlit Cloud executes this file from the app/ directory. Add the
# repository root so the sibling src/ package is importable.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import streamlit as st
import torch

from src.diffusion.noise_scheduler import NoiseScheduler
from src.diffusion.samplers import sample_ddim, sample_ddpm
from src.models.unet import UNet

FASHION_CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

st.set_page_config(
    page_title="DiffusionLab | Generative AI Research",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "latest.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_checkpoint(uploaded_file, checkpoint_path):
    if uploaded_file is not None:
        return torch.load(uploaded_file, map_location=DEVICE, weights_only=False)
    if checkpoint_path and Path(checkpoint_path).is_file():
        return torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    return None


@st.cache_resource(show_spinner="Loading trained diffusion model...")
def build_model(checkpoint_bytes):
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location=DEVICE, weights_only=False)
    config = checkpoint.get("config", {})
    timesteps = int(config.get("timesteps", 1000))
    schedule = config.get("schedule", "linear")
    base_channels = int(config.get("base_channels", 64))

    architecture = config.get("architecture", "legacy_transposed_conv")
    if architecture == "fashion_conditional_unet_v1":
        from src.models.conditional_unet import ConditionalUNet
        model = ConditionalUNet(base_channels=base_channels).to(DEVICE)
    elif architecture == "upsample_conv_v1":
        from src.models.unet_upsample import UNetUpsampleConv
        model = UNetUpsampleConv(base_channels=base_channels).to(DEVICE)
    elif architecture == "legacy_transposed_conv":
        model = UNet(base_channels=base_channels).to(DEVICE)
    else:
        raise ValueError(f"Unsupported checkpoint architecture: {architecture}")
    # Prefer EMA weights when the training notebook has produced them.
    state = checkpoint.get("ema_model", checkpoint.get("model", checkpoint))

    # Colab and an earlier deployed U-Net used different names for five
    # equivalent modules. Remap all aliases together, then validate every key
    # and tensor shape before loading. No weights are ignored.
    aliases = {
        "ds1.": "downsample1.",
        "ds2.": "downsample2.",
        "attn.": "mid_attn.",
        "us2.": "upsample2.",
        "us1.": "upsample1.",
        "downsample1.": "ds1.",
        "downsample2.": "ds2.",
        "mid_attn.": "attn.",
        "upsample2.": "us2.",
        "upsample1.": "us1.",
    }
    expected = model.state_dict()

    def remap_state(source):
        remapped = {}
        for key, value in source.items():
            new_key = key
            for source_prefix, target_prefix in aliases.items():
                if key.startswith(source_prefix):
                    new_key = target_prefix + key[len(source_prefix):]
                    break
            remapped[new_key] = value
        return remapped

    raw_state = state
    if raw_state and all(key.startswith("module.") for key in raw_state):
        raw_state = {key[len("module."):]: value for key, value in raw_state.items()}

    candidates = [raw_state, remap_state(raw_state)]
    compatible_state = None
    for candidate in candidates:
        if set(candidate) == set(expected) and all(
            candidate[key].shape == expected[key].shape for key in expected
        ):
            compatible_state = candidate
            break

    if compatible_state is None:
        missing = sorted(set(expected) - set(raw_state))
        unexpected = sorted(set(raw_state) - set(expected))
        raise RuntimeError(
            "Checkpoint architecture is incompatible with this U-Net. "
            f"Missing keys: {missing[:12]}; unexpected keys: {unexpected[:12]}. "
            "No model weights were skipped."
        )

    model.load_state_dict(compatible_state, strict=True)
    model.eval()

    scheduler = NoiseScheduler(timesteps=timesteps, schedule=schedule).to(DEVICE)
    return model, scheduler, checkpoint


def render_grid(images, columns=4):
    images = (images.detach().float().cpu().clamp(-1, 1) + 1) / 2
    count = images.shape[0]
    columns = min(columns, count)
    rows = (count + columns - 1) // columns

    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.4, rows * 2.4))
    if rows == 1 and columns == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif columns == 1:
        axes = [[ax] for ax in axes]

    for idx, ax in enumerate([a for row in axes for a in row]):
        ax.axis("off")
        if idx < count:
            ax.imshow(images[idx, 0], cmap="gray", vmin=0, vmax=1)
    fig.tight_layout()
    return fig


st.title("🧪 DiffusionLab")
st.markdown(
    "### Image generation and diffusion-model research\n"
    "Explore how neural networks transform Gaussian noise into images through "
    "iterative denoising."
)

with st.sidebar:
    st.header("Model")
    st.caption(f"Runtime device: **{DEVICE.type.upper()}**")
    uploaded = st.file_uploader("Upload a trained checkpoint (.pt)", type=["pt"])
    checkpoint_path = st.text_input("Or checkpoint path", str(DEFAULT_CHECKPOINT))
    st.divider()
    sampler_name = st.selectbox("Sampling algorithm", ["DDIM", "DDPM"])
    image_count = st.slider("Number of images", min_value=1, max_value=16, value=4)
    ddim_steps = st.slider("DDIM inference steps", min_value=10, max_value=500, value=25, step=5)
    seed = st.number_input("Random seed", min_value=0, max_value=2_147_483_647, value=42)

checkpoint = None
try:
    checkpoint = read_checkpoint(uploaded, checkpoint_path)
except Exception as exc:
    st.error(f"Could not read checkpoint: {exc}")

if checkpoint is None:
    st.info(
        "No trained checkpoint is configured yet. The app is online and ready; "
        "upload a `.pt` checkpoint produced by the training notebook or training script."
    )
    st.markdown("#### What is available in this deployment?")
    left, right = st.columns(2)
    with left:
        st.metric("Model family", "DDPM")
        st.metric("Dataset baseline", "Fashion-MNIST")
    with right:
        st.metric("Architecture", "Custom U-Net")
        st.metric("Sampling methods", "DDPM + DDIM")
    st.markdown(
        """
        **Train the model**
        1. Open `DiffusionLab_Training_Colab.ipynb` from the repository in Google Colab.
        2. Select a GPU runtime and run the training cells.
        3. Download `checkpoints/latest.pt` from the Colab session.
        4. Upload that checkpoint using the sidebar.
        """
    )
else:
    # Cache on bytes so a newly uploaded checkpoint cannot accidentally reuse an old model.
    if uploaded is not None:
        uploaded.seek(0)
        checkpoint_bytes = uploaded.getvalue()
    else:
        with open(checkpoint_path, "rb") as handle:
            checkpoint_bytes = handle.read()

    try:
        model, scheduler, checkpoint_meta = build_model(checkpoint_bytes)
        trained_epoch = checkpoint_meta.get("epoch", "Unknown")
        trained_loss = checkpoint_meta.get("loss", None)
        meta_cols = st.columns(3)
        meta_cols[0].metric("Training epoch", str(trained_epoch))
        meta_cols[1].metric("Diffusion steps", scheduler.timesteps)
        meta_cols[2].metric("Device", DEVICE.type.upper())
        if trained_loss is not None:
            st.caption(f"Checkpoint training loss: {float(trained_loss):.6f}")

        is_conditional = checkpoint_meta.get("config", {}).get("architecture") == "fashion_conditional_unet_v1"
        selected_class = None
        guidance_scale = 1.25
        if is_conditional:
            selected_class = FASHION_CLASSES.index(st.selectbox("Target clothing class", FASHION_CLASSES))
            guidance_scale = st.slider("Classifier-free guidance scale", 0.0, 5.0, 1.25, 0.25)
            st.caption(
                "Conditional checkpoints use DDIM sampling. Phase 5.1 selected the original "
                "EMA weights with 25 DDIM steps and guidance 1.25 (92.1% classifier-based "
                "class adherence on 1,000 generated samples). This is an experimental "
                "reference setting; visual quality should also be inspected."
            )
        elif sampler_name == "DDPM":
            st.caption("DDPM ancestral sampling is available for the unconditional checkpoints.")

        if st.button("Generate images", type="primary", use_container_width=True):
            torch.manual_seed(int(seed))
            if DEVICE.type == "cuda":
                torch.cuda.manual_seed_all(int(seed))
            with st.spinner(f"Generating {image_count} image(s) using {sampler_name}..."):
                shape = (int(image_count), 1, 28, 28)
                if is_conditional:
                    from src.diffusion.conditional_samplers import sample_conditional_ddim
                    labels = torch.full((int(image_count),), int(selected_class), device=DEVICE, dtype=torch.long)
                    generated = sample_conditional_ddim(
                        model, scheduler, labels, steps=min(ddim_steps, scheduler.timesteps),
                        guidance_scale=guidance_scale, seed=int(seed), device=DEVICE
                    )
                elif sampler_name == "DDIM":
                    generated = sample_ddim(
                        model, scheduler, shape, DEVICE, steps=min(ddim_steps, scheduler.timesteps)
                    )
                else:
                    generated = sample_ddpm(model, scheduler, shape, DEVICE)
                fig = render_grid(generated)
            st.subheader("Generated samples")
            st.pyplot(fig, use_container_width=False)
            plt.close(fig)

            buffer = io.BytesIO()
            fig2 = render_grid(generated, columns=4)
            fig2.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
            plt.close(fig2)
            st.download_button(
                "Download generated image grid",
                data=buffer.getvalue(),
                file_name="diffusionlab_generated_samples.png",
                mime="image/png",
            )
    except Exception as exc:
        st.error(f"Model initialization failed: {exc}")
        st.exception(exc)

st.divider()
tab_overview, tab_process, tab_research, tab_benchmark = st.tabs(
    ["Project overview", "How diffusion works", "Research experiments", "Model benchmark"]
)

with tab_overview:
    st.subheader("DiffusionLab research workspace")
    st.write(
        "The baseline implements an unconditional pixel-space DDPM on 28×28 Fashion-MNIST. "
        "It includes a custom timestep-conditioned U-Net, linear/cosine schedules, ancestral "
        "DDPM sampling, and accelerated DDIM sampling."
    )
    st.code(
        "Fashion-MNIST → Forward diffusion → U-Net noise prediction "
        "→ Reverse sampling → Generated image",
        language="text",
    )

with tab_process:
    st.subheader("Forward and reverse diffusion")
    st.write(
        "Forward diffusion gradually adds Gaussian noise to training images. "
        "The U-Net learns to predict the noise at a randomly selected timestep. "
        "At inference time, a sampler repeatedly uses those predictions to recover an image."
    )
    st.latex(
        r"x_t = \\sqrt{\\bar{\\alpha}_t}x_0 + "
        r"\\sqrt{1-\\bar{\\alpha}_t}\\,\\epsilon"
    )
    st.latex(
        r"\\mathcal{L}_{simple} = "
        r"\\mathbb{E}_{x_0,\\epsilon,t}"
        r"\\left[\\|\\epsilon-\\epsilon_\\theta(x_t,t)\\|_2^2\\right]"
    )

with tab_research:
    st.subheader("Suggested controlled experiments")
    st.markdown(
        """
        - Linear versus cosine noise schedules.
        - DDPM versus DDIM at matched checkpoint and hardware.
        - DDIM sampling steps: 25, 50, 100, 250.
        - U-Net width and training-duration ablations.
        - FID/KID with consistent image preprocessing and documented sample counts.
        """
    )

with tab_benchmark:
    st.subheader("Matched architecture benchmark")
    st.write(
        "Upload the original and experimental checkpoints to compare them with the "
        "same random seed, DDIM settings and runtime. Both checkpoints must use the "
        "same diffusion timestep count and noise schedule."
    )
    base_upload = st.file_uploader(
        "Original U-Net checkpoint (latest.pt)", type=["pt"], key="benchmark_original"
    )
    exp_upload = st.file_uploader(
        "Experimental U-Net checkpoint (upsample_conv_linear.pt)", type=["pt"], key="benchmark_experimental"
    )
    benchmark_steps = st.select_slider(
        "DDIM inference steps", options=[25, 50, 100, 250], value=50, key="benchmark_steps"
    )
    benchmark_count = st.slider(
        "Images per model", min_value=4, max_value=16, value=8, step=4, key="benchmark_count"
    )
    benchmark_seed = st.number_input(
        "Shared random seed", min_value=0, max_value=2_147_483_647, value=42, key="benchmark_seed"
    )
    if st.button("Run matched comparison", type="primary", key="run_matched_benchmark"):
        if base_upload is None or exp_upload is None:
            st.warning("Upload both checkpoints before running the comparison.")
        else:
            try:
                base_bytes = base_upload.getvalue()
                exp_bytes = exp_upload.getvalue()
                with st.spinner("Loading both checkpoints and generating matched samples..."):
                    base_model, base_scheduler, base_meta = build_model(base_bytes)
                    exp_model, exp_scheduler, exp_meta = build_model(exp_bytes)
                    if base_scheduler.timesteps != exp_scheduler.timesteps:
                        raise ValueError("The checkpoints use different diffusion timestep counts.")
                    if base_meta.get("config", {}).get("schedule", "linear") != exp_meta.get("config", {}).get("schedule", "linear"):
                        raise ValueError("The checkpoints use different noise schedules. Compare matching schedules only.")

                    shape = (int(benchmark_count), 1, 28, 28)
                    def run_timed(model_to_run):
                        if DEVICE.type == "cuda":
                            torch.cuda.synchronize()
                        torch.manual_seed(int(benchmark_seed))
                        if DEVICE.type == "cuda":
                            torch.cuda.manual_seed_all(int(benchmark_seed))
                        started = time.perf_counter()
                        result = sample_ddim(
                            model_to_run, base_scheduler, shape, DEVICE, steps=int(benchmark_steps)
                        )
                        if DEVICE.type == "cuda":
                            torch.cuda.synchronize()
                        return result, time.perf_counter() - started

                    base_images, base_seconds = run_timed(base_model)
                    exp_images, exp_seconds = run_timed(exp_model)

                st.success("Matched generation completed.")
                metric_cols = st.columns(3)
                metric_cols[0].metric("Original time", "{:.3f} s".format(base_seconds))
                metric_cols[1].metric("Experimental time", "{:.3f} s".format(exp_seconds))
                speed = base_seconds / max(exp_seconds, 1e-9)
                metric_cols[2].metric(
                    "Experimental speed ratio", "{:.2f}×".format(speed),
                    delta="Faster" if speed > 1 else ("Slower" if speed < 1 else "Equal")
                )
                left, right = st.columns(2)
                with left:
                    st.markdown("**Original U-Net**")
                    st.pyplot(render_grid(base_images), use_container_width=True)
                with right:
                    st.markdown("**Experimental U-Net**")
                    st.pyplot(render_grid(exp_images), use_container_width=True)
                st.caption(
                    "Both runs reset the random seed before sampling. Timings include "
                    "sampling only and are most useful when measured on the same device."
                )
            except Exception as exc:
                st.error("Benchmark failed: {}".format(exc))
                st.exception(exc)

st.caption("DiffusionLab • PyTorch • Streamlit • Hugging Face ecosystem")
