import json
import math
import random
from types import SimpleNamespace
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from llama import Attention, RMSNorm, load_pretrained
from lora import count_parameters, inject_lora
from optimizer import AdamW
from tokenizer import Tokenizer


def configure_attention_mode(llama_model: nn.Module, use_causal_mask: bool = True):
    """Enable or disable causal masking across all Attention layers."""
    llama_model.config.use_causal_mask = use_causal_mask
    for module in llama_model.modules():
        if isinstance(module, Attention):
            module.use_causal_mask = use_causal_mask


def compute_sequence_lengths(input_ids: torch.Tensor, pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return non-pad float mask (bs, seqlen) and index of last real token per row (bs,)."""
    non_pad = (input_ids != pad_id)
    lengths = non_pad.long().sum(dim=1)
    lengths = torch.clamp(lengths, min=1)
    last_indices = lengths - 1
    return non_pad.float(), last_indices


class LlamaPrincipledZeroShotClassifier(nn.Module):
    """
    Zero-shot prompt classifier with causal masking, unpadded last-token scoring,
    and optional contextual calibration (Zhao et al., ICML 2021).
    """

    def __init__(
        self,
        pretrained_model_path: str,
        tokenizer: Tokenizer,
        label_names: List[str],
        prompt_suffix: str,
        use_calibration: bool = True,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.llama = load_pretrained(pretrained_model_path)
        configure_attention_mode(self.llama, use_causal_mask=True)
        self.llama.eval()
        for p in self.llama.parameters():
            p.requires_grad = False
        self.llama.to(device)

        self.tokenizer = tokenizer
        self.pad_id = tokenizer.pad_id
        self.label_names = label_names
        self.num_labels = len(label_names)
        self.label_token_ids = [tokenizer.encode(lbl, bos=False, eos=False) for lbl in label_names]
        self.use_calibration = use_calibration
        self.device = device

        self.register_buffer("calibration_bias", torch.zeros(self.num_labels, device=device))
        if self.use_calibration:
            self._compute_calibration_bias(prompt_suffix)

    @torch.no_grad()
    def _score_single_prefix(self, prefix_ids: List[int]) -> torch.Tensor:
        """Compute length-normalized log P(label | prefix) for each candidate label."""
        max_label_len = max(len(ids) for ids in self.label_token_ids)
        if max_label_len == 1:
            x = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
            logits, _ = self.llama(x)  # (1, 1, vocab)
            log_probs = F.log_softmax(logits[0, -1, :], dim=-1)
            scores = torch.stack([log_probs[ids[0]] for ids in self.label_token_ids])
            return scores

        # Batch all candidate continuations together with causal masking
        seqs = [prefix_ids + ids for ids in self.label_token_ids]
        max_len = max(len(s) for s in seqs)
        padded = [s + [self.pad_id] * (max_len - len(s)) for s in seqs]
        x = torch.tensor(padded, dtype=torch.long, device=self.device)
        logits, _ = self.llama(x, targets=x)  # (C, max_len, vocab)
        log_probs = F.log_softmax(logits, dim=-1)

        p_len = len(prefix_ids)
        scores = torch.zeros(self.num_labels, device=self.device)
        for c, ids in enumerate(self.label_token_ids):
            total_lp = 0.0
            for step_idx, tok_id in enumerate(ids):
                # Position (p_len - 1 + step_idx) predicts token at (p_len + step_idx)
                total_lp = total_lp + log_probs[c, p_len - 1 + step_idx, tok_id]
            scores[c] = total_lp / float(len(ids))
        return scores

    @torch.no_grad()
    def _compute_calibration_bias(self, prompt_suffix: str):
        content_free_inputs = ["", "N/A", "nothing", "movie"]
        cf_scores = []
        for cf in content_free_inputs:
            text = f"{cf} {prompt_suffix}".strip()
            prefix_ids = self.tokenizer.encode(text, bos=True, eos=False)
            cf_scores.append(self._score_single_prefix(prefix_ids))
        # Average log-prob across content-free templates
        self.calibration_bias.copy_(torch.stack(cf_scores, dim=0).mean(dim=0))

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bs = input_ids.size(0)
        _, last_indices = compute_sequence_lengths(input_ids, self.pad_id)
        max_label_len = max(len(ids) for ids in self.label_token_ids)

        if max_label_len == 1:
            # Pass targets!=None so Llama.forward returns logits for all positions
            logits, _ = self.llama(input_ids, targets=input_ids)  # (bs, seqlen, vocab)
            batch_idx = torch.arange(bs, device=input_ids.device)
            final_logits = logits[batch_idx, last_indices, :]  # (bs, vocab)
            log_probs = F.log_softmax(final_logits, dim=-1)
            first_tok_ids = torch.tensor([ids[0] for ids in self.label_token_ids], device=input_ids.device)
            scores = log_probs[:, first_tok_ids]  # (bs, num_labels)
        else:
            rows = []
            for b in range(bs):
                end_pos = int(last_indices[b].item()) + 1
                prefix_ids = input_ids[b, :end_pos].tolist()
                rows.append(self._score_single_prefix(prefix_ids))
            scores = torch.stack(rows, dim=0)

        if self.use_calibration:
            scores = scores - self.calibration_bias.unsqueeze(0)
        return F.log_softmax(scores, dim=-1)


class LlamaAdvancedClassifier(nn.Module):
    """
    Sentence classifier on top of Llama with causal attention, padding-aware
    pooling (last / mean / last_mean), RMSNorm + SiLU head, and optional LoRA.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_labels = config.num_labels
        self.pad_id = getattr(config, "pad_id", 3)
        self.pooling = getattr(config, "pooling", "last_mean")
        self.use_lora = getattr(config, "use_lora", False)

        self.llama = load_pretrained(config.pretrained_model_path)
        configure_attention_mode(self.llama, use_causal_mask=getattr(config, "use_causal_mask", True))

        if self.use_lora:
            target_modules = getattr(
                config,
                "lora_targets",
                ("compute_query", "compute_key", "compute_value", "compute_output", "w1", "w2", "w3"),
            )
            inject_lora(
                self.llama,
                r=getattr(config, "lora_r", 16),
                lora_alpha=getattr(config, "lora_alpha", 32.0),
                lora_dropout=getattr(config, "lora_dropout", 0.05),
                target_modules=target_modules,
            )
        else:
            for param in self.llama.parameters():
                param.requires_grad = (config.option != "pretrain")

        dim = self.llama.config.dim
        pooled_dim = dim * 2 if self.pooling == "last_mean" else dim
        self.pool_norm = RMSNorm(pooled_dim, eps=self.llama.config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.proj = nn.Linear(pooled_dim, dim)
        self.classifier_head = nn.Linear(dim, self.num_labels)

        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj.bias)
        nn.init.normal_(self.classifier_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.classifier_head.bias)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, hidden_states = self.llama(input_ids)  # (bs, seqlen, dim)
        mask, last_indices = compute_sequence_lengths(input_ids, self.pad_id)
        batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)

        last_hidden = hidden_states[batch_idx, last_indices, :]  # (bs, dim)
        if self.pooling == "last":
            pooled = last_hidden
        elif self.pooling == "mean":
            denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            pooled = (hidden_states * mask.unsqueeze(-1)).sum(dim=1) / denom
        else:  # "last_mean"
            denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            mean_hidden = (hidden_states * mask.unsqueeze(-1)).sum(dim=1) / denom
            pooled = torch.cat([last_hidden, mean_hidden], dim=-1)

        h = self.pool_norm(pooled)
        h = F.silu(self.proj(self.dropout(h)))
        logits = self.classifier_head(self.dropout(h))
        return F.log_softmax(logits, dim=-1)


def build_llrd_param_groups(
    model: LlamaAdvancedClassifier,
    base_lr: float,
    head_lr_mult: float = 5.0,
    weight_decay: float = 0.01,
    layer_decay: float = 0.9,
):
    """
    Construct parameter groups with Layer-wise Learning Rate Decay (LLRD) and
    proper weight-decay exclusion for biases and RMSNorm weights.
    """
    no_decay = ("bias", "norm.weight", "attention_norm.weight", "ffn_norm.weight", "pool_norm.weight")
    n_layers = model.llama.config.n_layers
    groups = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if not name.startswith("llama."):
            lr = base_lr * head_lr_mult
            layer_key = "head"
        elif "tok_embeddings" in name or "llama.output" in name:
            lr = base_lr * (layer_decay ** (n_layers + 1))
            layer_key = "emb"
        elif "llama.layers." in name:
            layer_idx = int(name.split("llama.layers.")[1].split(".")[0])
            lr = base_lr * (layer_decay ** (n_layers - layer_idx))
            layer_key = f"layer_{layer_idx}"
        else:
            lr = base_lr
            layer_key = "top_norm"

        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
        gkey = (layer_key, lr, wd)
        if gkey not in groups:
            groups[gkey] = {"params": [], "lr": lr, "initial_lr": lr, "weight_decay": wd}
        groups[gkey]["params"].append(param)

    return list(groups.values())


def adjust_cosine_warmup_lr(optimizer: AdamW, step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.1):
    """
    Update learning rate of each param group using linear warmup followed by cosine decay.
    """
    if step < warmup_steps and warmup_steps > 0:
        mult = float(step + 1) / float(warmup_steps)
    else:
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        mult = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    for group in optimizer.param_groups:
        base = group.get("initial_lr", group["lr"])
        group["lr"] = base * mult


def compute_rdrop_loss(
    log_probs1: torch.Tensor,
    log_probs2: torch.Tensor,
    targets: torch.Tensor,
    rdrop_alpha: float = 0.5,
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    """
    R-Drop regularized cross-entropy loss (Liang et al., NeurIPS 2021)
    with optional label smoothing.
    """
    num_classes = log_probs1.size(-1)
    if label_smoothing > 0.0:
        with torch.no_grad():
            smooth_dist = torch.full_like(log_probs1, label_smoothing / (num_classes - 1))
            smooth_dist.scatter_(1, targets.unsqueeze(1), 1.0 - label_smoothing)
        ce1 = -(smooth_dist * log_probs1).sum(dim=-1).mean()
        ce2 = -(smooth_dist * log_probs2).sum(dim=-1).mean()
    else:
        ce1 = F.nll_loss(log_probs1, targets, reduction="mean")
        ce2 = F.nll_loss(log_probs2, targets, reduction="mean")

    ce_loss = 0.5 * (ce1 + ce2)
    if rdrop_alpha <= 0.0:
        return ce_loss

    p1 = log_probs1.exp()
    p2 = log_probs2.exp()
    kl_12 = F.kl_div(log_probs2, p1, reduction="batchmean")
    kl_21 = F.kl_div(log_probs1, p2, reduction="batchmean")
    kl_loss = 0.5 * (kl_12 + kl_21)
    return ce_loss + rdrop_alpha * kl_loss
