# DiffusionLab — Final Research Report

**Project:** Fashion-MNIST image generation with denoising diffusion probabilistic models  
**Implementation:** PyTorch, custom U-Nets, DDPM/DDIM samplers, Streamlit  
**Dataset:** Fashion-MNIST (28 × 28 grayscale images, 10 categories)  
**Repository:** https://github.com/Snehal1808/DiffusionLab  
**Live demo:** https://diffusionlab.streamlit.app/

## Abstract

DiffusionLab is an experimental image-generation system built to study denoising diffusion models on Fashion-MNIST. The project progresses from an unconditional DDPM baseline through an alternative U-Net upsampling design, controlled benchmarking, and class-conditional generation with classifier-free guidance (CFG). A final optimization study compares raw and exponential-moving-average (EMA) weights, guidance scales, and DDIM sampling budgets, followed by a separate low-learning-rate continuation experiment.

The final Phase 5.1 evaluation selected the original 100-epoch conditional model's EMA weights, sampled with 25 DDIM steps and CFG scale 1.25. On a 1,000-image evaluation run, a lightweight Fashion-MNIST classifier assigned the requested class to 92.1% of generated images. This is a classifier-based proxy, not a human evaluation or a guarantee of semantic correctness.

## 1. Project goals

- Implement and understand the forward and reverse diffusion processes.
- Compare U-Net architecture choices under controlled settings.
- Evaluate generated samples with domain-relevant metrics and visual inspection.
- Extend unconditional generation to class-conditional generation.
- Study the effect of EMA weights, classifier-free guidance, and DDIM inference steps.
- Provide an interactive Streamlit demonstration.

## 2. Method

### 2.1 Dataset and image representation

Fashion-MNIST contains 60,000 training images and 10,000 test images across ten clothing categories. Images are grayscale and 28 × 28 pixels. Training images are normalized to [-1, 1].

### 2.2 Diffusion process

The forward process gradually adds Gaussian noise according to a linear noise schedule over 1,000 timesteps. The U-Net is trained to predict the noise added to an image. Generation starts from Gaussian noise and iteratively estimates a clean image through the reverse process.

### 2.3 U-Net variants

The original model uses a timestep-conditioned U-Net with transposed-convolution upsampling. The architecture experiment replaces transposed convolutions with nearest-neighbor upsampling followed by 3 × 3 convolutions. The two 100-epoch checkpoints were evaluated with matched DDIM settings. Their training trajectories and learning-rate histories were not identical, so the comparison is controlled in evaluation settings but not a perfectly identical optimization history.

### 2.4 Class-conditional generation

The conditional U-Net adds a learned class embedding to the timestep representation. Training randomly drops class labels so the network also learns an unconditional prediction through a null-class embedding. At inference, classifier-free guidance combines conditional and unconditional noise estimates:

\[
\hat{\epsilon}_\theta(x_t,t,y)
= \epsilon_\theta(x_t,t,\varnothing)
+ s\left[\epsilon_\theta(x_t,t,y)-\epsilon_\theta(x_t,t,\varnothing)\right]
\]

where \(s\) is the guidance scale. Larger guidance is not necessarily better; it can change the trade-off between class adherence, diversity, and visual quality.

## 3. Experiment history

| Phase | Experiment | Outcome |
|---|---|---|
| Baseline | Unconditional DDPM with original U-Net | Established the first Fashion-MNIST generation baseline |
| Phase 3 | Nearest-neighbor upsampling + convolution U-Net | Trained and retained as a separate experimental checkpoint |
| Phase 4.1 | Continued experimental U-Net training to 100 epochs | Produced a separate 100-epoch checkpoint |
| Phase 4.2 | Matched evaluation of original and experimental U-Nets | Original U-Net had the lower classifier-feature KID estimate; experimental model was slightly faster in the measured T4 benchmark |
| Phase 5 | Class-conditional U-Net and CFG | Enabled generation for all ten Fashion-MNIST classes |
| Phase 5.1 | Raw/EMA, guidance, DDIM-step and continuation comparisons | Selected original EMA weights, 25 DDIM steps, CFG 1.25 |

## 4. Phase 4.2 — architecture benchmark

The evaluation compared the original transposed-convolution U-Net with the nearest-neighbor-upsample + convolution U-Net. Both checkpoints had 100 epochs, a linear schedule and 1,000 diffusion timesteps. The run used a Tesla T4, 5,000 generated samples per model, and 50 repeated KID subsets of 500 samples.

| Metric | Original U-Net | Upsample + convolution |
|---|---:|---:|
| Classifier-feature polynomial KID mean | 1.8412 | 2.2324 |
| KID subset standard deviation | 1.3289 | 1.4618 |
| Predicted class coverage | 10/10 | 10/10 |
| Predicted class entropy | 2.2935 | 2.2914 |

Lower KID is preferred for this estimator. The bootstrap intervals overlapped, so this result should not be presented as proof of a statistically decisive difference. The experimental architecture was modestly faster in the reported T4 timing tests, by roughly 1.7–3.9% across 25–250 DDIM steps for batches of 16.

**Metric definition:** KID was calculated in the penultimate feature space of a Fashion-MNIST classifier. It is not Inception KID or FID. Class coverage and entropy are classifier-predicted label statistics, not direct measures of perceptual quality.

## 5. Phase 5.1 — final optimization results

The final evaluation used the original Phase 5 checkpoint (epoch 100) and compared raw versus EMA weights, CFG scales 0.75, 1.0, 1.25 and 1.5, and DDIM step counts 25, 50, 100 and 250. A lightweight classifier was trained for five epochs and achieved 89.69% test accuracy.

### Selected configuration

| Setting | Selected value |
|---|---|
| Weights | Original checkpoint EMA |
| DDIM steps | 25 |
| CFG scale | 1.25 |
| Evaluation samples | 1,000 |
| Evaluation device | Tesla T4 |
| Sampling time | 18.22 seconds |
| Requested-class adherence | 92.10% |
| Mean requested-class confidence | 87.82% |
| Predicted class coverage | 10/10 |
| Predicted class entropy | 2.2949 |
| Pixel standard deviation | 0.3501 |
| Mean feature standard deviation | 1.4224 |
| Classifier-feature polynomial KID | 3.9457 ± 2.3969 |

The adherence value is the fraction of generated images assigned the requested label by the evaluation classifier. The confidence is the classifier's mean probability for the requested label. Both are proxy measurements and can be affected by classifier errors.

The KID estimate uses 128-dimensional penultimate features from the evaluation classifier. It is not Inception KID/FID and should only be compared with results using the same feature extractor and preprocessing.

### Additional training experiment

A separate 25-epoch continuation was run at a lower learning rate. Its final training loss was 0.03299, compared with the original checkpoint's recorded loss of 0.03307. The small reduction in training loss alone does not establish better generated-image quality. The final selection remained the original EMA checkpoint. The tuned checkpoint is retained as an experimental artifact and is not the default deployed model.

## 6. Qualitative observations

Generated samples show recognisable category-level shapes for T-shirts, trousers, dresses, footwear, bags and other Fashion-MNIST classes. Remaining limitations include blurred boundaries, simplified textures, and occasional confusion between visually similar categories such as shirts, coats and pullovers.

These limitations are expected in part from the dataset's 28 × 28 grayscale resolution and the relatively small training domain. Quantitative classifier scores should always be considered alongside sample-grid inspection.

## 7. Deployment

The Streamlit application is deployed at https://diffusionlab.streamlit.app/.

To use the conditional model:

1. Open the deployed application.
2. Upload the original `fashion_conditional_cfg.pt` checkpoint in the sidebar.
3. Choose a clothing category.
4. Use DDIM sampling.
5. The recommended defaults are 25 inference steps and CFG scale 1.25.
6. Generate and download the image grid.

The application currently reports CPU execution in the hosted environment. The 18.22-second Phase 5.1 benchmark was measured on a Tesla T4 and should not be treated as the expected CPU deployment latency. The Streamlit app accepts the checkpoint at runtime; large model weights are not committed to the repository.

## 8. Reproducibility and artifact preservation

Keep the following checkpoints distinct:

- `latest.pt` — original unconditional baseline.
- `upsample_conv_linear.pt` — 50-epoch alternative-architecture checkpoint.
- `upsample_conv_linear_100ep.pt` — 100-epoch alternative-architecture checkpoint.
- `fashion_conditional_cfg.pt` — original 100-epoch conditional model; selected deployment model.
- `fashion_conditional_cfg_phase5_1_tuned.pt` — separate 25-epoch continuation experiment; not selected as default.

The Phase 4.2 and Phase 5.1 JSON reports, CSV comparisons and generated sample grids should be retained alongside experiment records. Do not overwrite the original checkpoints when conducting further experiments.

## 9. Limitations

- Fashion-MNIST is a small, low-resolution grayscale dataset and does not demonstrate general-purpose or photorealistic image generation.
- Classifier-based adherence and confidence are proxies; the classifier may misclassify generated images or share biases with the dataset.
- The reported classifier-feature KID values are not Inception KID/FID and are specific to the chosen evaluator and preprocessing.
- The Phase 4 architecture comparison has different training trajectories and learning-rate histories despite matched epoch counts and evaluation settings.
- GPU benchmark times are hardware- and runtime-dependent. The hosted Streamlit app currently runs on CPU.
- Visual inspection remains necessary; metric improvements do not guarantee better-looking images.

## 10. Future work

1. Improve sample sharpness with carefully controlled architecture and training experiments.
2. Evaluate higher-resolution datasets after establishing a reliable Fashion-MNIST baseline.
3. Add stronger evaluation protocols, including repeated seeds and confidence intervals for adherence and diversity.
4. Explore attention or residual-block variants while preserving a reproducible baseline.
5. Investigate latent diffusion only as a separate research track, with its own encoder, decoder and evaluation.
6. Improve deployment performance through model caching and efficient inference without changing the trained weights.

## Conclusion

DiffusionLab demonstrates an end-to-end experimental workflow for unconditional and class-conditional diffusion on Fashion-MNIST. The project includes multiple U-Net variants, DDPM/DDIM sampling, EMA, classifier-free guidance, controlled evaluation, and a deployed interactive application. The final Phase 5.1 selection is the original conditional EMA checkpoint with 25 DDIM steps and CFG 1.25, based on the recorded classifier-proxy evaluation and visual inspection. The work is a reproducible educational/research prototype, not a claim of state-of-the-art generative performance.
