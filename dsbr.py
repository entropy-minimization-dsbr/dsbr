# DSBR: Distribution Shift Bias Reduction for test-time adaptation.
#
# Adapted from Tent (https://github.com/DequanWang/tent),
# Copyright (c) 2021 Dequan Wang and Evan Shelhamer, released under the MIT License.
# The DSBR edits re-weight each sample's entropy by the inverse frequency of its
# predicted class, so every predicted class contributes equally to the loss.

from copy import deepcopy

import torch
import torch.nn as nn


class DSBR(nn.Module):
    """DSBR adapts a model by class-balanced entropy minimization during testing.

    Once wrapped, a model adapts itself by updating on every forward.
    """
    def __init__(self, model, optimizer, num_classes, alpha=0.9, steps=1, episodic=False):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0, "DSBR requires >= 1 step(s) to forward and update"
        self.episodic = episodic
        self.alpha = alpha  # EMA decay of the predicted class frequencies, the only DSBR hyperparameter
        self.class_freq = torch.ones(num_classes) / num_classes

        # note: if the model is never reset, like for continual adaptation,
        # then skipping the state copy would save memory
        self.model_state, self.optimizer_state = \
            copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()

        for _ in range(self.steps):
            outputs = self.forward_and_adapt(x)

        return outputs

    @torch.enable_grad()  # ensure grads in possible no grad context for testing
    def forward_and_adapt(self, x):
        """Forward and adapt model on batch of data.

        Measure the class-balanced entropy of the model prediction, take gradients, and update params.
        """
        # forward
        outputs = self.model(x)
        # track how often each class is predicted (exponential moving average)
        preds = outputs.argmax(1)
        num_classes = len(self.class_freq)
        batch_freq = torch.bincount(preds, minlength=num_classes).float() / len(preds)
        self.class_freq = self.alpha * self.class_freq.to(outputs.device) + (1 - self.alpha) * batch_freq
        # adapt: weight each sample's entropy by the inverse frequency of its predicted class
        weights = 1.0 / (num_classes * self.class_freq[preds])
        loss = (weights * softmax_entropy(outputs)).mean(0)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)
        self.class_freq = torch.ones_like(self.class_freq) / len(self.class_freq)


def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def collect_params(model):
    """Collect the affine scale + shift parameters from batch norms.

    Walk the model's modules and collect all batch normalization parameters.
    Return the parameters and their names.

    Note: other choices of parameterization are possible!
    """
    params = []
    names = []
    for nm, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            for np, p in m.named_parameters():
                if np in ['weight', 'bias']:  # weight is scale, bias is shift
                    params.append(p)
                    names.append(f"{nm}.{np}")
    return params, names


def copy_model_and_optimizer(model, optimizer):
    """Copy the model and optimizer states for resetting after adaptation."""
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    """Restore the model and optimizer states from copies."""
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def configure_model(model):
    """Configure model for use with DSBR."""
    # train mode, because DSBR optimizes the model to minimize entropy
    model.train()
    # disable grad, to (re-)enable only what DSBR updates
    model.requires_grad_(False)
    # configure norm for DSBR updates: enable grad + force batch statistics
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            # force use of batch stats in train and eval modes
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
    return model


def check_model(model):
    """Check model for compatibility with DSBR."""
    is_training = model.training
    assert is_training, "DSBR needs train mode: call model.train()"
    param_grads = [p.requires_grad for p in model.parameters()]
    has_any_params = any(param_grads)
    has_all_params = all(param_grads)
    assert has_any_params, "DSBR needs params to update: " \
                           "check which require grad"
    assert not has_all_params, "DSBR should not update all params: " \
                               "check which require grad"
    has_bn = any([isinstance(m, nn.BatchNorm2d) for m in model.modules()])
    assert has_bn, "DSBR needs normalization for its optimization"
