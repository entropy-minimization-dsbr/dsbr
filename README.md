# DSBR: Entropy Minimization without Model Collapse

**NeurIPS 2026 Spotlight (top 3.7%), Main Track**

Official code for *Entropy Minimization without Model Collapse: Mitigating Prediction Bias in Medical Imaging*.

Tim Nielen\*, Sameer Ambekar\*, Daniel M. Lang#, Julia A. Schnabel#
<br>\* shared first authorship, # shared last authorship

[Project page](https://entropy-minimization-dsbr.github.io/) · [Paper (arXiv)](https://arxiv.org/abs/2606.02339) · [OpenReview](https://openreview.net/forum?id=n0LfI4MJNe) · [Poster](https://entropy-minimization-dsbr.github.io/assets/DSBR_poster_NeurIPS2026.pdf) · [Interactive demo](https://entropy-minimization-dsbr.github.io/demo.html)

## Idea

Entropy Minimization (EM) is the standard objective for test-time adaptation. Under distribution shift it can become unreliable:

1. Distribution shift merges feature clusters, so the model is biased toward some classes before adaptation starts (prediction bias).
2. EM amplifies this bias until almost every prediction falls into one class (model collapse).
3. **DSBR** (Distribution Shift Bias Reduction) re-weights each sample's entropy by the inverse frequency of its predicted class, so every predicted class contributes equally to the loss. This mitigates the bias at its source.

DSBR needs no extra models, losses or augmentations. It is a few lines added to EM, and its only hyperparameter is the EMA decay `alpha`.

$$
\mathcal{L}^{*} = \mathbb{E}_{X}\left[\frac{\ell(X)}{K \cdot \hat{P}\big(\hat{y}(X)\big)}\right]
$$

where $\ell(X)$ is the entropy of the prediction, $K$ the number of classes and $\hat{P}$ an exponential moving average of the predicted class frequencies.

## Usage

`dsbr.py` follows the interface of [Tent](https://github.com/DequanWang/tent), so it works as a drop-in replacement.

```python
import torch
import dsbr

model = ...  # a pretrained classifier with batch normalization, e.g. a ResNet-50

model = dsbr.configure_model(model)
params, param_names = dsbr.collect_params(model)
optimizer = torch.optim.SGD(params, lr=1e-3, momentum=0.9)
dsbr_model = dsbr.DSBR(model, optimizer, num_classes=1000, alpha=0.9)

outputs = dsbr_model(inputs)  # now it infers and adapts!
```

Requirements: Python 3 and PyTorch.

## Full experiment code

[`Domainbed/`](Domainbed/) contains the full experiment code in [DomainBed](https://github.com/facebookresearch/DomainBed) format: dataset loaders, pre-training, test-time adaptation with DSBR and baselines (Tent, SAR, DeYO, COME, ROID), and hyperparameter sweeps. See [`Domainbed/README.md`](Domainbed/README.md) for setup and run instructions.

We thank the authors of [DomainBed](https://github.com/facebookresearch/DomainBed) and [Tent](https://github.com/DequanWang/tent) for providing the source code for domain generalization and test-time adaptation baselines and algorithms.

## Citation

```bibtex
@inproceedings{nielen2026entropy,
  title     = {Entropy Minimization without Model Collapse: Mitigating Prediction Bias in Medical Imaging},
  author    = {Tim Nielen and Sameer Ambekar and Daniel M. Lang and Julia Schnabel},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=n0LfI4MJNe}
}
```
