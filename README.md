# DiffusionLab — Image Generation and Diffusion Models

A research-oriented PyTorch project that implements a DDPM training pipeline from scratch on Fashion-MNIST, with a compact U-Net, forward/reverse diffusion, DDIM sampling, evaluation hooks, and a Streamlit demo.

## Project scope

1. Forward diffusion with linear and cosine noise schedules.
2. A custom timestep-conditioned U-Net noise predictor.
3. DDPM training using the noise-prediction MSE objective.
4. Reverse DDPM sampling and accelerated DDIM sampling.
5. Optional FID/KID evaluation helpers.
6. Streamlit interface for generating images from a trained checkpoint.

**Important scope note:** The initial implementation is an unconditional pixel-space DDPM for 28×28 Fashion-MNIST. Class-conditioned generation, CelebA training, VAE/latent diffusion, CLIP text conditioning, and pretrained-model LoRA fine-tuning are planned extensions, not included as completed functionality in this starter release.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Train (GPU recommended)
python -m src.training.train --epochs 30 --batch-size 128 --schedule linear

# Run the demo
streamlit run app/streamlit_app.py

# Tests
pytest -q
```

The Fashion-MNIST dataset downloads automatically into `./data`.

## Google Colab

Open `notebooks/DiffusionLab_Training_Colab.ipynb` in Google Colab. Select Runtime → Change runtime type → T4 GPU (or another available GPU), then run all cells. The notebook is self-contained and trains the same style of compact DDPM model.

## Repository layout

- `src/diffusion/`: noise scheduler and samplers
- `src/models/`: U-Net and time embeddings
- `src/training/`: training entry point
- `src/evaluation/`: optional FID/KID utilities
- `app/`: Streamlit generation interface
- `configs/`: experiment configuration
- `notebooks/`: Colab training notebook
- `tests/`: basic unit tests

## Training options

```bash
python -m src.training.train --help
```

Supported options include epochs, batch size, learning rate, diffusion timesteps, linear/cosine schedule, base channel count, and checkpoint directory.

## Notes on evaluation

FID/KID require RGB uint8 images and a consistent feature pipeline. Fashion-MNIST is grayscale and low-resolution, so convert real and generated images to RGB consistently before comparing, and interpret Inception-based scores cautiously. Always report the sample count, preprocessing, feature extractor, hardware, and sampling steps.

## Suggested research experiments

- Linear versus cosine beta schedules.
- DDPM versus DDIM at 50, 100, 250, 500 and 1000 steps.
- Sampling speed versus visual quality.
- Model width and training duration ablations.
- Qualitative diversity across random seeds.

## Limitations

This is a research starter, not a production image-generation service. Results depend on training time and GPU availability. A short run may produce blurry or low-quality samples. Save checkpoints and compare experiments under controlled conditions.
