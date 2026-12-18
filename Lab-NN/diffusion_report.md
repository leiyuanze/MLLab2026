# Class-Conditional Diffusion at 256 x 256 with v-Prediction and AdaGN-Zero

## Abstract

This report describes a class-conditional diffusion model trained from scratch on
three flower categories at native $256\times256$ resolution. The model extends the
course DDPM implementation with separate time and class conditioning,
AdaGN-Zero-style residual modulation, v-prediction, EMA, classifier-free guidance,
and 100-step deterministic DDIM. A 16.0M-parameter conditional U-Net is trained for
120 epochs on 2,070 images and evaluated on 518 held-out images. Final training
v-loss is 0.06477; best EMA validation v-loss is 0.06184. The samples show much
clearer petal boundaries, flower centers, and background structure than the earlier
64 x 64 model. The experiment demonstrates a complete high-resolution conditional
generation pipeline, but does not establish state-of-the-art fidelity: no FID/KID,
large-scale consistency study, multi-seed evidence, or human evaluation is reported.

## Setup

- Three classes: Astilbe, Bellflower, Calendula.
- Native data resolution: $256\times256$.
- Split: 2,070 train / 518 validation.
- Model: conditional convolutional U-Net, 16,031,939 parameters.
- Conditions: Fourier time embedding and learnable class embedding, encoded
  separately.
- Modulation: separate scale, shift, and residual gate, AdaGN-Zero style.
- Objective: v-prediction, $v_t=\alpha_t\epsilon-\sigma_t x_0$.
- Recovery: $x_0=\alpha_t x_t-\sigma_t v$,
  $\epsilon=\sigma_t x_t+\alpha_t v$.
- Training: AdamW, lr $2\times10^{-4}$, 120 epochs, batch 16, mixed precision,
  EMA decay 0.9995, 10% label dropout.
- Sampling: classifier-free guidance at scale 4.0, 100-step DDIM.
- Hardware: Tesla T4. Training time: 186.03 minutes.

## Results

![Training curve](vis/diffusion_highres_training.png)

![256 x 256 conditional samples](vis/diffusion_highres_samples.png)

![Reverse diffusion](vis/diffusion_highres_denoising.png)

The final model produces visually distinct pink/magenta astilbe-like textures,
blue-violet bellflower structures, and yellow/orange calendula heads. The reverse
trajectories start from indistinguishable noise, form coarse color and layout
regions around the middle of the reverse process, and refine structure toward
$t=0$.

## Limitations

The model is trained on about two thousand images with one seed. No ablation
separates the effects of v-prediction, AdaGN-Zero, separate conditioning, attention,
and resolution. No FID, KID, large-scale classifier consistency, or human study is
reported. Training loss uses the gradient-updated model while validation uses the
EMA shadow weights; both use v-MSE, but the weights are not identical.

## Reproducibility

- `kaggle/highres_diffusion/train_frontier_256.py`
- `kaggle/highres_diffusion/frontier_256_120_runner.py`
- `log/train_diffusion_highres.out`
- `log/diffusion_highres_metrics.json`
- `model/BestModel_diffusion_highres.pkl`
- `vis/diffusion_highres_training.png`
- `vis/diffusion_highres_samples.png`
- `vis/diffusion_highres_denoising.png`

The full typeset report is `diffusion_report.pdf`.
