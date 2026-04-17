"""Sparse Autoencoder (Batch Top-K with Matryoshka loss and signed activations)."""

from __future__ import annotations

import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SparseAutoencoder(nn.Module):
    """Batch Top-K sparse autoencoder with Matryoshka loss and auxiliary dead-neuron loss."""

    def __init__(
        self,
        input_dim: int,
        m_total_neurons: int,
        k_active_neurons: int,
        *,
        aux_k: Optional[int] = None,
        multi_k: Optional[int] = None,
        dead_neuron_threshold_steps: int = 256,
        prefix_lengths: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.m_total_neurons = m_total_neurons
        self.k_active_neurons = k_active_neurons
        self.aux_k = min(2 * k_active_neurons, m_total_neurons) if aux_k is None else aux_k
        self.multi_k = multi_k
        self.dead_neuron_threshold_steps = dead_neuron_threshold_steps
        self.prefix_lengths = prefix_lengths

        if prefix_lengths is not None:
            assert prefix_lengths[-1] == m_total_neurons
            assert all(b > a for a, b in zip(prefix_lengths, prefix_lengths[1:]))

        self.encoder = nn.Linear(input_dim, m_total_neurons, bias=False)
        self.decoder = nn.Linear(m_total_neurons, input_dim, bias=False)
        self.input_bias = nn.Parameter(torch.zeros(input_dim))
        self.neuron_bias = nn.Parameter(torch.zeros(m_total_neurons))

        self.steps_since_activation = torch.zeros(m_total_neurons, dtype=torch.long, device=DEVICE)
        self.register_buffer("threshold", torch.tensor(0.0, device=DEVICE))
        self.to(DEVICE)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        x_centered = x - self.input_bias
        pre_act = self.encoder(x_centered) + self.neuron_bias

        if self.training:
            scores = pre_act.abs().flatten()
            k_total = min(self.k_active_neurons * x.shape[0], scores.numel())
            _, idx = torch.topk(scores, k_total)
            activ_flat = torch.zeros_like(pre_act.flatten())
            activ_flat.scatter_(0, idx, pre_act.flatten()[idx])
            activ = activ_flat.view_as(pre_act)
            self._update_threshold(activ)
        else:
            activ = torch.where(pre_act.abs() > self.threshold, pre_act, torch.zeros_like(pre_act))

        pc_activ = torch.where(pre_act.abs() > self.threshold, pre_act, torch.zeros_like(pre_act)).clamp(min=0)

        fired = (activ.abs().sum(0) > 0).nonzero(as_tuple=False).squeeze(-1)
        self.steps_since_activation += 1
        if fired.numel() > 0:
            self.steps_since_activation[fired] = 0

        multik_recon = None
        if self.multi_k is not None:
            _, mk_idx = torch.topk(pre_act.abs(), self.multi_k, dim=-1)
            mk_activ = torch.zeros_like(pre_act).scatter_(-1, mk_idx, pre_act.gather(-1, mk_idx))
            multik_recon = self.decoder(mk_activ) + self.input_bias

        recon = self.decoder(activ) + self.input_bias

        dead_mask = (self.steps_since_activation > self.dead_neuron_threshold_steps).float()
        aux_vals, aux_idx = torch.topk(pre_act * dead_mask, self.aux_k, dim=-1)

        return recon, {"activations": activ, "pc_activations": pc_activ,
                       "multik_reconstruction": multik_recon,
                       "aux_indices": aux_idx, "aux_values": aux_vals}

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    @staticmethod
    def _nmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse = F.mse_loss(pred, target)
        baseline = F.mse_loss(target.mean(0, keepdim=True).expand_as(target), target)
        return mse / (baseline + 1e-8)

    def compute_loss(self, x, recon, info, aux_coef=1/32, multi_coef=0.0) -> torch.Tensor:
        activ = info["activations"]
        if self.prefix_lengths is None or len(self.prefix_lengths) == 1:
            main_loss = self._nmse(recon, x)
        else:
            W = self.decoder.weight
            terms = [self._nmse(activ[:, :end] @ W[:, :end].t() + self.input_bias, x)
                     for end in self.prefix_lengths]
            main_loss = torch.stack(terms).mean()

        if multi_coef and info["multik_reconstruction"] is not None:
            main_loss = main_loss + multi_coef * self._nmse(info["multik_reconstruction"], x)

        residual = x - recon.detach()
        aux_act = torch.zeros_like(activ).scatter_(-1, info["aux_indices"], info["aux_values"])
        aux_loss = self._nmse(self.decoder(aux_act), residual)
        return main_loss + aux_coef * aux_loss

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: torch.Tensor,
        X_val: Optional[torch.Tensor] = None,
        save_dir: Optional[str] = None,
        batch_size: int = 256,
        learning_rate: float = 5e-4,
        n_epochs: int = 50,
        min_epochs: int = 10,
        patience: int = 3,
        clip_grad: float = 1.0,
    ) -> None:
        train_loader = DataLoader(TensorDataset(X_train), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val), batch_size=batch_size) if X_val is not None else None

        self._init_weights(X_train.to(DEVICE))
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

        best_val = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in tqdm(range(n_epochs)):
            self.train()
            train_losses = []
            for (batch,) in train_loader:
                batch = batch.to(DEVICE)
                recon, info = self(batch)
                loss = self.compute_loss(batch, recon, info)
                optimizer.zero_grad()
                loss.backward()
                self._adjust_decoder_grad()
                if clip_grad:
                    nn.utils.clip_grad_norm_(self.parameters(), clip_grad)
                optimizer.step()
                self._normalize_decoder()
                train_losses.append(loss.item())

            if val_loader is not None:
                self.eval()
                val_losses = []
                with torch.no_grad():
                    for (batch,) in val_loader:
                        batch = batch.to(DEVICE)
                        recon, info = self(batch)
                        val_losses.append(self.compute_loss(batch, recon, info).item())
                avg_val = float(np.mean(val_losses))

                if avg_val < best_val - 1e-6:
                    best_val = avg_val
                    patience_counter = 0
                    best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= patience and (epoch + 1) >= min_epochs:
                        print(f"[sae] early stopping after {epoch + 1} epochs")
                        break

        if best_state is not None:
            self.load_state_dict(best_state)
            self.to(DEVICE)

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            path = os.path.join(save_dir, self._checkpoint_name())
            self.save(path)

    # ------------------------------------------------------------------
    # Activation extraction
    # ------------------------------------------------------------------

    def get_activations(self, inputs, batch_size: int = 16_384) -> np.ndarray:
        self.eval()
        if isinstance(inputs, np.ndarray):
            inputs = torch.from_numpy(inputs).float()
        elif not isinstance(inputs, torch.Tensor):
            inputs = torch.tensor(inputs, dtype=torch.float)
        if inputs.dtype != torch.float:
            inputs = inputs.float()

        activations = []
        with torch.no_grad():
            for start in tqdm(range(0, len(inputs), batch_size), desc="Computing activations"):
                batch = inputs[start: start + batch_size].to(DEVICE)
                _, info = self(batch)
                activations.append(info["activations"].cpu())
        return torch.cat(activations, dim=0).numpy()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        config = {
            "input_dim": self.input_dim,
            "m_total_neurons": self.m_total_neurons,
            "k_active_neurons": self.k_active_neurons,
            "aux_k": self.aux_k,
            "multi_k": self.multi_k,
            "dead_neuron_threshold_steps": self.dead_neuron_threshold_steps,
            "prefix_lengths": self.prefix_lengths,
        }
        torch.save({"config": config, "state_dict": self.state_dict()}, path, pickle_module=pickle)
        print(f"[sae] saved to {path}")

    @classmethod
    def load(cls, path: str) -> "SparseAutoencoder":
        ckpt = torch.load(path, pickle_module=pickle, map_location=DEVICE)
        model = cls(**ckpt["config"]).to(DEVICE)
        model.load_state_dict(ckpt["state_dict"])
        print(f"[sae] loaded from {path}")
        return model

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _checkpoint_name(self) -> str:
        if self.prefix_lengths:
            pfx = "-".join(str(p) for p in self.prefix_lengths)
            return f"SAE_matryoshka_M={self.m_total_neurons}_K={self.k_active_neurons}_prefixes={pfx}.pt"
        return f"SAE_M={self.m_total_neurons}_K={self.k_active_neurons}.pt"

    def _init_weights(self, data_sample: torch.Tensor) -> None:
        self.input_bias.data = torch.median(data_sample, dim=0).values
        nn.init.xavier_uniform_(self.decoder.weight)
        self._normalize_decoder()
        self.encoder.weight.data = self.decoder.weight.t().clone()
        nn.init.zeros_(self.neuron_bias)

    @torch.no_grad()
    def _update_threshold(self, activ: torch.Tensor, lr: float = 1e-2) -> None:
        pos = activ.abs() > 0
        if pos.any():
            self.threshold.mul_(1 - lr).add_(lr * activ.abs()[pos].min())

    def _normalize_decoder(self) -> None:
        with torch.no_grad():
            self.decoder.weight.div_(self.decoder.weight.norm(dim=0, keepdim=True) + 1e-8)

    def _adjust_decoder_grad(self) -> None:
        if self.decoder.weight.grad is not None:
            with torch.no_grad():
                proj = (self.decoder.weight * self.decoder.weight.grad).sum(0, keepdim=True)
                self.decoder.weight.grad.sub_(proj * self.decoder.weight)
