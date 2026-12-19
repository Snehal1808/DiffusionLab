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

## Current project scope

The repository now includes both unconditional and class-conditional 28×28 grayscale Fashion-MNIST diffusion models. The conditional model supports all ten Fashion-MNIST labels and classifier-free guidance (CFG). The Streamlit application supports conditional checkpoint upload and generation. CelebA training, latent diffusion/VAE, CLIP text conditioning, and pretrained-model LoRA fine-tuning remain future research directions, not completed features.

For the complete methodology, phase history, benchmark results, limitations, artifact inventory and future work, see the [Final Research Report](docs/FINAL_RESEARCH_REPORT.md).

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


## Phase 3: architecture and evaluation experiment

A separate Colab notebook is available at `notebooks/DiffusionLab_Phase3_Architecture_Evaluation.ipynb`. It tests an experimental U-Net that replaces transposed convolutions with nearest-neighbor upsampling followed by a 3×3 convolution.

**The original 100-epoch baseline checkpoint is preserved.** The Phase 3 notebook trains a new model from scratch and writes a separate artifact:
- `upsample_conv_linear.pt` for the linear schedule
- `upsample_conv_cosine.pt` for a separate cosine-schedule run

The checkpoint config identifies the architecture as `upsample_conv_v1`. The Streamlit app selects the model architecture from checkpoint metadata and remains backward-compatible with legacy checkpoints.

### Phase 3 workflow

1. Open the Phase 3 notebook in Colab and select a GPU runtime.
2. Run all cells in order. The default experiment trains for 50 epochs with Fashion-MNIST and a linear schedule.
3. Optionally upload the original 100-epoch `latest.pt` in the comparison cell. Baseline comparison is allowed only when the noise schedules match.
4. Review the same-seed sample grids, classifier-feature KID-style proxy, predicted class coverage and DDIM timing.
5. Download the separate Phase 3 checkpoint and upload it to the Streamlit app to test the experimental architecture.
6. For a schedule ablation, change `NOISE_SCHEDULE` to `"cosine"` and run a fresh experiment. Do not reuse a linear-schedule checkpoint.

The notebook's classifier-feature MMD/KID-style score is a **domain-aware proxy**, not official Inception FID/KID. Compare it only across experiments using the same classifier and preprocessing, and always inspect generated samples as well.


## Phase 4: matched benchmarking and research evaluation

The Phase 4 Colab notebook is available at `notebooks/DiffusionLab_Phase4_Benchmarking.ipynb`. It builds on the Phase 3 experimental model without overwriting either checkpoint.

### What it evaluates

- Original transposed-convolution U-Net versus experimental nearest-neighbor + convolution U-Net.
- Same-seed DDIM sample grids at matched inference steps.
- Class coverage and marginal predicted-class entropy.
- Inference latency at 25, 50, 100 and 250 DDIM steps.
- An unbiased polynomial KID estimate using **unnormalized penultimate-layer features** from one Fashion-MNIST classifier, with repeated subsets and mean ± standard deviation.

**Metric interpretation:** this is a domain-specific Fashion-MNIST classifier-feature KID, not Inception KID or FID. It is suitable for controlled comparisons using the same classifier, preprocessing, sample count and evaluation split. It may be negative because it is an unbiased finite-sample estimator. Always report uncertainty and inspect samples.

### Phase 4 workflow

1. Open the Phase 4 notebook in Colab and select a GPU runtime.
2. Run cells sequentially. First upload the existing `upsample_conv_linear.pt` when prompted; the notebook loads it and does not retrain the diffusion model.
3. Upload the original `latest.pt` when prompted in the baseline comparison cell. The notebook trains only a lightweight evaluation classifier.
4. The notebook generates matched sample sets and compares both models with the same feature extractor and evaluation images.
5. Review the KID mean ± standard deviation, class coverage, class entropy, sample grids and inference timing.
6. Download `phase4_evaluation_summary.json` for reproducible results.

The Streamlit app also includes a **Model benchmark** tab. Upload both checkpoints, keep their schedules and timestep counts matched, and run the same-seed DDIM comparison. Timing is device-dependent; use the same runtime for meaningful comparisons.

### Checkpoint safety

- Original baseline: `latest.pt` — preserved.
- Phase 3 experimental model: `upsample_conv_linear.pt` — preserved.
- Phase 4: evaluation only; no diffusion-model retraining or checkpoint replacement.


## Phase 4.1: controlled 100-epoch experimental U-Net continuation

Notebook: `notebooks/DiffusionLab_Phase4_1_Controlled_Training.ipynb`

This training run continues the existing 50-epoch `upsample_conv_linear.pt` checkpoint to a total of 100 epochs. It restores model weights, EMA weights and optimizer moments, then continues with a reduced learning rate. The output is a new file:

`upsample_conv_linear_100ep.pt`

The notebook validates the checkpoint architecture, linear noise schedule, 1,000 diffusion timesteps and epoch-50 starting point before training. It requires a Colab GPU and does not overwrite `latest.pt` or `upsample_conv_linear.pt`.

### Run instructions

1. Open the notebook in Colab and select a T4 GPU runtime.
2. Run all cells in order.
3. Upload the existing `upsample_conv_linear.pt` when prompted.
4. Allow training to continue from epoch 51 through epoch 100.
5. Download `upsample_conv_linear_100ep.pt`.
6. Keep all three checkpoints separately for the controlled evaluation.

Equal epoch count improves the comparison with the 100-epoch baseline, but the training trajectories and learning-rate histories are not identical. Record this limitation in research conclusions.


## Phase 4.2: controlled 100-epoch benchmarking

Notebook: [`notebooks/DiffusionLab_Phase4_2_Controlled_Benchmarking.ipynb`](notebooks/DiffusionLab_Phase4_2_Controlled_Benchmarking.ipynb)

This evaluation-only notebook compares the original 100-epoch `latest.pt` baseline against the Phase 4.1 experimental checkpoint `upsample_conv_linear_100ep.pt`. It validates both checkpoint epochs and their matching linear schedule / 1,000-timestep configuration before evaluation. It does not retrain or overwrite either model.

### Evaluation protocol

- Generate 5,000 samples per model using matched DDIM settings.
- Train one shared lightweight Fashion-MNIST classifier and report its test accuracy.
- Estimate unbiased polynomial KID using 50 repeated subsets of 500 samples, with bootstrap 95% intervals for the subset mean.
- Report classifier-predicted class coverage and marginal entropy.
- Compare matched-initial-noise sample grids.
- Benchmark 25, 50, 100 and 250 DDIM steps with three repeated measurements and report median latency.

**Metric caveat:** KID is computed in the shared Fashion-MNIST classifier feature space, not Inception feature space. It is a domain-specific comparison metric; class coverage and entropy are classifier-predicted diversity indicators, not standalone measures of visual quality. Bootstrap intervals quantify variation across sampled KID subsets and should not be presented as a formal significance test.

### Run instructions

1. Open the notebook in Colab and select a T4 GPU runtime.
2. Run cells in order.
3. Upload `upsample_conv_linear_100ep.pt` when prompted.
4. Upload the original `latest.pt` when prompted.
5. Let evaluation finish and download `phase4_2_evaluation_summary.json`.
6. Keep the JSON report with both checkpoints for reproducibility.

Equal epoch counts improve the comparison, but the two models still have different training trajectories and learning-rate histories. Record this limitation in any report.


## Phase 5: class-conditional generation and classifier-free guidance

Phase 5 adds a separate class-conditional Fashion-MNIST DDPM while preserving all unconditional checkpoints and prior architecture experiments.

### New capabilities

- **Class-conditional U-Net:** conditions denoising on one of the ten Fashion-MNIST labels through a learned class embedding.
- **Classifier-free guidance (CFG):** trains with random label dropout and uses a learned null-class embedding to combine conditional and unconditional noise predictions at inference.
- **Guidance-scale experiments:** compare scales 0, 1, 2, 3 and 5 with fixed seeds.
- **Per-class generation:** create samples for all ten clothing categories.
- **Evaluation:** train a lightweight Fashion-MNIST classifier, report its test accuracy and estimate requested-class adherence across a guidance sweep.
- **Streamlit integration:** upload the conditional checkpoint, select a target class, choose DDIM steps and adjust CFG guidance strength.

### Training notebook

Open [`notebooks/DiffusionLab_Phase5_Conditional_Generation.ipynb`](notebooks/DiffusionLab_Phase5_Conditional_Generation.ipynb) in Google Colab and select a T4 GPU. Run the notebook from top to bottom. It trains a new 100-epoch conditional model and downloads:

- `fashion_conditional_cfg.pt` — new conditional model checkpoint.
- `phase5_evaluation_report.json` — training metadata, classifier accuracy and guidance-scale adherence results.

The checkpoint is saved separately under `DiffusionLab_Phase5/checkpoints/`; it does not overwrite `latest.pt`, `upsample_conv_linear.pt`, or `upsample_conv_linear_100ep.pt`.

### Streamlit use

1. Deploy the updated `main` branch, with app entry point `app/streamlit_app.py`.
2. Upload `fashion_conditional_cfg.pt` in the sidebar.
3. Select a clothing class and CFG guidance scale.
4. Use DDIM sampling and adjust inference steps; the app uses the conditional sampler automatically for this checkpoint.

**Research caveats:** classifier-based class adherence is only a proxy for semantic correctness and can be fooled. Inspect generated samples. Guidance strength trades off class adherence, diversity and visual quality; a larger value is not automatically better. The Phase 5 checkpoint is a new model trained from scratch and is not directly interchangeable with the unconditional checkpoints.


## Phase 5.1 — Final conditional model optimization

The final optimization notebook is available at:

[Open Phase 5.1 Final Optimization in Google Colab](https://colab.research.google.com/github/Snehal1808/DiffusionLab/blob/main/notebooks/DiffusionLab_Phase5_1_Final_Optimization.ipynb)

This workflow preserves the original Phase 5 checkpoint and evaluates:
- Raw versus EMA model weights.
- Classifier-free guidance scales 0.75, 1.0, 1.25 and 1.5.
- DDIM sampling at 25, 50, 100 and 250 steps.
- Optional 25-epoch low-learning-rate continuation, saved separately as `fashion_conditional_cfg_phase5_1_tuned.pt`.
- Class adherence, requested-class confidence, class coverage, predicted-class entropy, feature diversity, inference time and polynomial KID in a separately trained Fashion-MNIST classifier's penultimate feature space.

The notebook exports a JSON report, CSV comparisons and per-class sample grids. The KID value is **not Inception KID/FID**, and classifier adherence is only a proxy for visual quality. Inspect the generated samples before selecting a checkpoint.

### Phase 5.1 execution

1. Open the notebook in Colab and select a T4 GPU runtime.
2. Upload the original `fashion_conditional_cfg.pt` checkpoint when prompted.
3. Run all cells. The continuation step is enabled by default and creates a separate tuned checkpoint.
4. Download the final report, CSV files, sample grids and tuned checkpoint.
5. Compare the evidence before replacing the deployed checkpoint. The original Phase 5 checkpoint remains the baseline.


## Final selected configuration (Phase 5.1)

The final Phase 5.1 evaluation selected the **original conditional checkpoint's EMA weights**, with **25 DDIM inference steps** and **CFG scale 1.25**.

Recorded Phase 5.1 results:
- 1,000 generated images evaluated on a Tesla T4.
- 92.1% requested-class adherence and 87.82% mean requested-class confidence according to a lightweight Fashion-MNIST classifier.
- All 10 classes appeared in classifier predictions.
- 18.22 seconds to generate the 1,000-image evaluation set on the T4.
- Evaluator test accuracy: 89.69%.

These classifier-based measurements are proxies, not human ratings. The reported polynomial KID (3.9457 ± 2.3969) is computed in the evaluator's 128-dimensional Fashion-MNIST feature space; it is **not Inception KID/FID**. See the [Final Research Report](docs/FINAL_RESEARCH_REPORT.md) for full methodology and caveats.

The 25-epoch low-learning-rate continuation was saved separately as `fashion_conditional_cfg_phase5_1_tuned.pt`. It is retained for research comparison; the original EMA checkpoint remains the selected deployment model.

### Current Streamlit defaults

- Conditional checkpoint: upload `fashion_conditional_cfg.pt`.
- Sampler: DDIM.
- Inference steps: 25.
- CFG scale: 1.25.
- Hosted runtime: Streamlit Community Cloud currently runs on CPU; latency differs from the T4 benchmark.

### Final research report

Read [docs/FINAL_RESEARCH_REPORT.md](docs/FINAL_RESEARCH_REPORT.md) for the full project report, including Phase 4.2 architecture comparison, Phase 5 conditional generation, Phase 5.1 optimization, deployment, reproducibility, limitations and future work.
