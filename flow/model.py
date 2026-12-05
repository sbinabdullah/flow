# -*- coding: utf-8 -*-
"""FLOW local predictor: Modal Alignment + LoRA-Adapted LLM + Output Mapping Layer.

Implements Section II-B (Eqs. 2-5) of:
  R. Wang, C. Zhang, H. Zhang, L. Zhang, B. Shihada, and J. Qiao,
  "FLOW: Federated Large Model for Wireless Traffic Prediction,"
  IEEE ICCT 2025.
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoTokenizer, GPT2Config, GPT2Model

from flow.modal_alignment import ModalAlignmentLayer
from flow.prompts import build_structured_prompts


class _MockTokenizer:
    """Deterministic byte-level tokenizer for offline unit tests (backbone='mock')."""

    def __call__(self, texts: List[str], max_length: int = 64, **_kwargs) -> Dict[str, torch.Tensor]:
        encoded = [list(t.encode('utf-8')[:max_length]) for t in texts]
        max_len = max(len(seq) for seq in encoded)
        input_ids = torch.zeros((len(encoded), max_len), dtype=torch.long)
        attention_mask = torch.zeros((len(encoded), max_len), dtype=torch.long)
        for i, seq in enumerate(encoded):
            n = len(seq)
            input_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, :n] = 1
        return {'input_ids': input_ids, 'attention_mask': attention_mask}


BACKBONE_SPECS = {
    'gpt2': {
        'hf_name': 'gpt2',
        'target_modules': ['c_attn', 'c_proj'],
        'fan_in_fan_out': True,
    },
    'bert': {
        'hf_name': 'bert-base-uncased',
        'target_modules': ['query', 'value'],
        'fan_in_fan_out': False,
    },
}


class FLOWModel(nn.Module):
    """Three-module FLOW predictor with frozen base LLM + trainable LoRA/alignment/head."""

    def __init__(
        self,
        backbone: str = 'gpt2',
        l_hist: int = 96,
        horizon: int = 24,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 128,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        use_lora: bool = True,
        use_prompt: bool = True,
        dataset_name: str = 'Milano',
        traffic_type: str = 'net',
        prompt_max_len: int = 96,
        num_llm_layers: Optional[int] = None,
    ):
        super().__init__()
        self.backbone_key = backbone
        self.l_hist = l_hist
        self.horizon = horizon
        self.use_lora = use_lora
        self.use_prompt = use_prompt
        self.dataset_name = dataset_name
        self.traffic_type = traffic_type
        self.prompt_max_len = prompt_max_len

        if backbone == 'mock':
            cfg = GPT2Config(
                vocab_size=256, n_positions=256, n_embd=64, n_layer=2, n_head=2,
                bos_token_id=1, eos_token_id=2,
            )
            base_model = GPT2Model(cfg)
            self.tokenizer = _MockTokenizer()
            d_llm = cfg.n_embd
            target_modules = ['c_attn', 'c_proj']
            fan_in_fan_out = True
        elif backbone in BACKBONE_SPECS:
            spec = BACKBONE_SPECS[backbone]
            hf_name = spec['hf_name']
            base_model = AutoModel.from_pretrained(hf_name)
            self.tokenizer = AutoTokenizer.from_pretrained(hf_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            d_llm = int(base_model.config.hidden_size)
            target_modules = spec['target_modules']
            fan_in_fan_out = spec['fan_in_fan_out']

            if num_llm_layers is not None:
                if backbone == 'gpt2' and hasattr(base_model, 'h'):
                    base_model.h = base_model.h[:num_llm_layers]
                elif backbone == 'bert' and hasattr(base_model, 'encoder'):
                    base_model.encoder.layer = base_model.encoder.layer[:num_llm_layers]
        else:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose from 'gpt2', 'bert', 'mock'.")

        # Freeze all base LLM parameters
        for p in base_model.parameters():
            p.requires_grad = False

        if use_lora:
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                bias='none',
                fan_in_fan_out=fan_in_fan_out,
            )
            self.llm = get_peft_model(base_model, lora_cfg)
        else:
            self.llm = base_model

        self.d_llm = d_llm
        self.modal_alignment = ModalAlignmentLayer(
            l_hist=l_hist,
            patch_len=patch_len,
            stride=stride,
            d_model=d_model,
            d_llm=d_llm,
        )
        self.num_patches = self.modal_alignment.num_patches
        self.output_head = nn.Linear(self.num_patches * d_llm, horizon)

    def precompute_prompt_tokens(self, x_all: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pre-tokenize structured prompts once for a dataset tensor (avoids per-batch CPU sync)."""
        prompts = build_structured_prompts(
            x_all,
            dataset_name=self.dataset_name,
            traffic_type=self.traffic_type,
            l_hist=self.l_hist,
            horizon=self.horizon,
        )
        tok = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.prompt_max_len,
            return_tensors='pt',
        )
        return tok['input_ids'], tok['attention_mask']

    def _embed_prompts(
        self,
        x: torch.Tensor,
        prompt_ids: Optional[torch.Tensor] = None,
        prompt_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if prompt_ids is None or prompt_mask is None:
            prompt_ids, prompt_mask = self.precompute_prompt_tokens(x)
        input_ids = prompt_ids.to(x.device)
        attn_mask = prompt_mask.to(x.device)
        with torch.no_grad():
            embed_layer = self.llm.get_input_embeddings()
            e_prompt = embed_layer(input_ids)
        return e_prompt, attn_mask

    def forward(
        self,
        x: torch.Tensor,
        prompt_ids: Optional[torch.Tensor] = None,
        prompt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Historical wireless traffic window of shape (B, L_hist).
            prompt_ids: Optional pre-tokenized prompt IDs (B, L_prompt).
            prompt_mask: Optional pre-tokenized prompt attention mask (B, L_prompt).

        Returns:
            y_hat: Forecasted wireless traffic of shape (B, F).
        """
        batch_size = x.shape[0]
        e_ts, mu, sigma = self.modal_alignment(x)  # (B, P_n, d_llm)
        ts_mask = torch.ones((batch_size, self.num_patches), dtype=torch.long, device=x.device)

        if self.use_prompt:
            e_prompt, p_mask = self._embed_prompts(x, prompt_ids=prompt_ids, prompt_mask=prompt_mask)
            e_input = torch.cat([e_prompt, e_ts], dim=1)
            attn_mask = torch.cat([p_mask, ts_mask], dim=1)
        else:
            e_input = e_ts
            attn_mask = ts_mask

        outputs = self.llm(inputs_embeds=e_input, attention_mask=attn_mask)
        h_llm = outputs.last_hidden_state  # (B, L_prompt + P_n, d_llm)

        # Output Mapping Layer: slice last P_n temporal hidden states -> flatten -> linear -> denorm
        h_ts = h_llm[:, -self.num_patches:, :]
        h_flat = h_ts.reshape(batch_size, -1)
        pred_norm = self.output_head(h_flat)
        y_hat = sigma * pred_norm + mu
        return y_hat

    def param_summary(self) -> Dict[str, float]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            'total_params': total,
            'trainable_params': trainable,
            'trainable_pct': 100.0 * trainable / max(1, total),
        }
