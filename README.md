# DiffusionLab — Image Generation and Diffusion Models

DiffusionLab is a research-oriented image-generation project built with PyTorch and Streamlit. The initial baseline implements an unconditional pixel-space DDPM on Fashion-MNIST using a custom timestep-conditioned U-Net.

## Live deployment

Deploy this repository on [Streamlit Community Cloud](https://share.streamlit.io/).

- **Main file:** `app/streamlit_app.py`
- **Python dependencies:** `requirements.txt`
- **Branch:** `main`

## Streamlit Cloud deployment

1. Push this repository to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Select **New app**.
4. Choose repository `Snehal1808/DiffusionLab`.
5. Select branch `main`.
6. Set the main file path to `app/streamlit_app.py`.
7. Deploy.

The app can start without a trained checkpoint. It will show project information and prompt you to upload a checkpoint when you have trained one.

## Training a model

Open `DiffusionLab_Training_Colab.ipynb` in Google Colab, select a GPU runtime, and run the notebook. Download the generated `checkpoints/latest.pt` file.

In the deployed Streamlit app, upload that `.pt` checkpoint from the sidebar to enable generation. Do not commit large model checkpoint files to GitHub; upload through the app or use an external model artifact store.

## Local setup

```bash
pip install -r requirements.txt
python -m src.training.train --epochs 30 --batch-size 128 --schedule linear
streamlit run app/streamlit_app.py
```

Run Streamlit from the repository root so Python can resolve the `src` package.

## Features in this baseline

- Linear and cosine noise schedules.
- Forward Gaussian noising.
- Custom U-Net with sinusoidal timestep embeddings, residual blocks, attention and skip connections.
- DDPM training using noise-prediction MSE.
- DDPM and DDIM sampling.
- Streamlit generation interface with checkpoint upload.
- Downloadable generated image grid.

## Current scope and planned extensions

The current model is an unconditional 28×28 grayscale Fashion-MNIST DDPM. Class-conditioned generation, CelebA training, latent diffusion/VAE, CLIP text conditioning, and pretrained-model LoRA fine-tuning are future extensions and should not be described as completed features.

## Repository structure

- `app/`: Streamlit application
- `src/models/`: U-Net architecture
- `src/diffusion/`: scheduler and sampling algorithms
- `src/training/`: training entry point
- `src/evaluation/`: evaluation helpers
- `notebooks/`: Colab training notebook
- `configs/`: experiment configuration
- `tests/`: smoke tests

## Notes

- Streamlit Community Cloud commonly runs on CPU. DDIM with fewer inference steps is recommended for CPU deployments.
- DDPM sampling with 1,000 steps can be slow on CPU.
- A checkpoint must match the U-Net configuration used when it was trained.
- FID/KID should be calculated with consistent preprocessing, sample counts, and feature extractors. Inception-based metrics can be poorly aligned with Fashion-MNIST.


## Improved Colab training (EMA + resume)

The Colab notebook at `notebooks/DiffusionLab_Training_Colab.ipynb` now supports continuing the original Fashion-MNIST run:

1. Open the notebook in Colab and select a GPU runtime.
2. Run the setup, configuration, dataset, scheduler and U-Net cells.
3. In the training cell, upload your existing `latest.pt` from the first 20-epoch run.
4. The notebook resumes from the saved epoch and trains to **100 total epochs** (it does not add 100 more epochs).
5. It maintains Exponential Moving Average (EMA) weights, saves `latest.pt` every epoch, and saves periodic snapshots and sample previews.
6. The final cell downloads the new `latest.pt` checkpoint.

The checkpoint contains both `model` and `ema_model` weights. The Streamlit app prefers `ema_model` when available, falling back to `model` for older checkpoints. Upload the newly downloaded checkpoint in the Streamlit sidebar after training.

Use the same timestep count, noise schedule, base channel width and U-Net architecture when resuming. The notebook defaults match the original 20-epoch checkpoint: 1,000 timesteps, linear schedule, and 64 base channels.
