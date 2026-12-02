"""RQO and same-data SFT training with ProRL-style long-to-short budget curriculum (Sec. 2.4 & Rebuttal W4).

RQO loss (paper Eq. 4 & Rebuttal W4):
    w(dv)   = clip((exp(beta * dv) - 1) / Z_ema, max = 1 + eps_clip)
    L_RQO   = - E[ w(dv) * log sigmoid( pi_theta(R_win | q) - pi_theta(R_lose | q) ) ]
where:
    - pi_theta(R | q) is the length-normalized sequence log-likelihood (train.logprob = "mean")
    - beta = 0.1, eps_clip = 0.2 (weight clipped at 1.2), Z_ema = mini-batch EMA mean (ema_decay = 0.99)
    - Budget curriculum: 32K -> 10K -> 1K with ProRL-style stage_ratios (default [0.5, 0.3, 0.2]), alpha = 1e-3
    - Optional PEFT LoRA (train.lora.enabled = true, used for Qwen3-30B-A3B and lightweight fine-tuning)

Launch (Open-R1 / Accelerate / DeepSpeed style):
    accelerate launch --config_file recipes/accelerate_configs/zero2.yaml \
        -m crd.cli train --config recipes/crd_1.5b_rqo.yaml
"""
from __future__ import annotations

import importlib.util
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from ..config import run_path
from ..io import read_jsonl
from ..rqo import EMAZNormalizer


def rqo_loss(lp_w, lp_l, w, ref_w=None, ref_l=None, dpo_beta: float = 0.1):
    if ref_w is not None:
        margin = dpo_beta * ((lp_w - ref_w) - (lp_l - ref_l))
    else:
        margin = lp_w - lp_l
    return -(w * F.logsigmoid(margin)).mean(), margin.detach()


def sequence_logprob(model, input_ids, attention_mask, response_mask, mode: str = "mean", chunk: int = 2048):
    """Length-normalized (mode='mean', Rebuttal W4) or summed (mode='sum') log pi over response tokens.
    Upcasts logits to fp32 one chunk at a time to keep 32K-context memory bounded.
    """
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1]
    target = input_ids[:, 1:]
    mask = response_mask[:, 1:].to(torch.float32)
    total = torch.zeros(input_ids.size(0), device=input_ids.device, dtype=torch.float32)
    for i in range(0, target.size(1), chunk):
        lg = logits[:, i:i + chunk].float()
        tok_lp = -F.cross_entropy(
            lg.reshape(-1, lg.size(-1)),
            target[:, i:i + chunk].reshape(-1),
            reduction="none",
        ).view(lg.size(0), -1)
        total = total + (tok_lp * mask[:, i:i + chunk]).sum(-1)
    if mode == "mean":
        total = total / mask.sum(-1).clamp(min=1.0)
    return total


def encode(tok, prompt: str, response: str) -> tuple[list[int], list[int]]:
    """Chat-template the prompt (with fallback if tokenizer has no chat_template), append response + EOS."""
    if getattr(tok, "chat_template", None):
        p = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    else:
        p = f"User: {prompt}\nAssistant: "
    r = response
    if p.rstrip().endswith("<think>") and r.lstrip().startswith("<think>"):
        r = r.lstrip()[len("<think>"):].lstrip("\n")  # template already opened <think> (R1-distill)
    p_ids = tok(p, add_special_tokens=False)["input_ids"]
    r_ids = tok(r, add_special_tokens=False)["input_ids"]
    if tok.eos_token_id is not None:
        r_ids = r_ids + [tok.eos_token_id]
    return p_ids + r_ids, [0] * len(p_ids) + [1] * len(r_ids)


def _pad(seqs: list[list[int]], value: int) -> torch.Tensor:
    n = max(len(s) for s in seqs)
    return torch.tensor([s + [value] * (n - len(s)) for s in seqs], dtype=torch.long)


def _batch(examples, key: str, pad_id: int, device):
    ids = [e[key][0] for e in examples]
    msk = [e[key][1] for e in examples]
    input_ids = _pad(ids, pad_id).to(device)
    attn = _pad([[1] * len(s) for s in ids], 0).to(device)
    return input_ids, attn, _pad(msk, 0).to(device)


def _load_phase(path: Path, tok, objective: str, max_len: int):
    data, skipped = [], 0
    for r in read_jsonl(path):
        if objective == "sft":
            ex = {"seq": encode(tok, r["prompt"], r["response"])}
        else:
            ex = {
                "chosen": encode(tok, r["prompt"], r["chosen"]),
                "rejected": encode(tok, r["prompt"], r["rejected"]),
                "delta": float(r.get("delta", 1.0)),
                "weight": float(r.get("weight", 1.0)),
            }
        if max(len(v[0]) for k, v in ex.items() if k not in ("delta", "weight")) > max_len:
            skipped += 1
            continue
        data.append(ex)
    return data, skipped


def _resolve_attn_impl(requested: str | None) -> str | None:
    if requested == "flash_attention_2" and importlib.util.find_spec("flash_attn") is None:
        return "sdpa"
    return requested


def _maybe_apply_lora(model, lora_cfg: dict | None, acc):
    if not lora_cfg or not lora_cfg.get("enabled"):
        return model
    from peft import LoraConfig, TaskType, get_peft_model

    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=list(lora_cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])),
        bias="none",
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model = get_peft_model(model, peft_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    acc.print(f"[train] LoRA enabled (r={peft_cfg.r}, alpha={peft_cfg.lora_alpha}): "
              f"{trainable:,} / {total:,} trainable params ({100.0 * trainable / max(1, total):.2f}%)")
    return model


def _stage_ratios(n_stages: int, budget_cfg: dict) -> list[float]:
    ratios = budget_cfg.get("stage_ratios")
    if not ratios or len(ratios) != n_stages:
        return [1.0 / n_stages] * n_stages
    s = sum(ratios)
    return [r / s for r in ratios]


def train(cfg: dict) -> dict:
    from accelerate import Accelerator
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    tc = cfg["train"]
    rq = cfg.get("rqo", {})
    bud = cfg.get("budget", {})

    mixed = "bf16" if (tc.get("bf16") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "no"
    acc = Accelerator(gradient_accumulation_steps=int(tc.get("grad_accum", 1)), mixed_precision=mixed)
    torch.manual_seed(int(cfg.get("seed", 42)))

    tok = AutoTokenizer.from_pretrained(tc["student"])
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    dtype = torch.bfloat16 if mixed == "bf16" else torch.float32
    attn_impl = _resolve_attn_impl(tc.get("attn_implementation"))
    load_kwargs = {"torch_dtype": dtype}
    if attn_impl:
        load_kwargs["attn_implementation"] = attn_impl
    try:
        model = AutoModelForCausalLM.from_pretrained(tc["student"], **load_kwargs)
    except TypeError:
        load_kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(tc["student"], **load_kwargs)

    if tc.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    model = _maybe_apply_lora(model, tc.get("lora"), acc)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    ref = None
    objective = tc.get("objective", "rqo")
    if objective == "rqo" and tc.get("reference", "none") == "frozen":
        ref = AutoModelForCausalLM.from_pretrained(tc["student"], torch_dtype=dtype).eval().requires_grad_(False)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(tc["lr"]),
        weight_decay=float(tc.get("weight_decay", 0.0)),
    )
    model, opt = acc.prepare(model, opt)
    if ref is not None:
        ref = ref.to(acc.device)

    stages_list = bud.get("stages", [32768, 10240, 1024])
    if objective == "sft":
        phases = [("sft", run_path(cfg, "sft.jsonl"), 1.0)]
    else:
        ratios = _stage_ratios(len(stages_list), bud)
        phases = [(B, run_path(cfg, f"pairs_B{B}.jsonl"), r) for B, r in zip(stages_list, ratios)]

    save_root = run_path(cfg, tc.get("save_dir", "checkpoints"))
    save_root.mkdir(parents=True, exist_ok=True)

    # Rebuttal W4: mini-batch EMA normalizer with beta=0.1, eps_clip=0.2 (clip at 1.2)
    normalizer = EMAZNormalizer(
        beta=float(rq.get("beta", 0.1)),
        ema_decay=float(rq.get("ema_decay", 0.99)),
        eps_clip=float(rq.get("eps_clip", 0.2)),
    )
    lp_mode = tc.get("logprob", "mean")
    max_total_steps = tc.get("max_steps")
    epochs = int(tc.get("epochs", tc.get("epochs_per_stage", 1)))
    rng = random.Random(int(cfg.get("seed", 42)))

    report = {
        "objective": objective,
        "student": tc["student"],
        "lora": bool(tc.get("lora", {}).get("enabled", False)),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "logprob_mode": lp_mode,
        "attn_implementation": attn_impl or "default",
        "phases": {},
    }

    for name, path, ratio in phases:
        data, skipped = _load_phase(path, tok, objective, int(tc["max_seq_len"]))
        acc.print(f"[train] phase {name} (ratio={ratio:.2f}): {len(data)} examples ({skipped} > max_seq_len skipped)")
        if not data:
            report["phases"][str(name)] = {"examples": 0, "skipped": skipped}
            continue

        bs = int(tc["per_device_batch"])
        ga = int(tc.get("grad_accum", 1))
        # Allocate ProRL-style curriculum slice when training across multiple budget stages
        if max_total_steps is not None:
            phase_step_cap = max(1, int(round(int(max_total_steps) * ratio)))
        elif len(phases) > 1 and tc.get("epochs_per_stage") is None:
            phase_step_cap = max(1, int(round(math.ceil(len(data) * epochs / (bs * acc.num_processes * ga)) * ratio)))
        else:
            phase_step_cap = math.ceil(len(data) / (bs * acc.num_processes * ga)) * epochs

        sched = get_cosine_schedule_with_warmup(opt, int(float(tc.get("warmup_ratio", 0.03)) * phase_step_cap), phase_step_cap)
        model.train()
        step, losses, wins, margins = 0, [], [], []

        for epoch in range(max(1, epochs)):
            if step >= phase_step_cap:
                break
            rng.shuffle(data)
            usable = len(data) - len(data) % acc.num_processes
            shard = data[:usable][acc.process_index::acc.num_processes]
            for i in range(0, len(shard), bs):
                if step >= phase_step_cap:
                    break
                ex = shard[i:i + bs]
                with acc.accumulate(model):
                    if objective == "sft":
                        ids, attn, msk = _batch(ex, "seq", pad_id, acc.device)
                        lp = sequence_logprob(model, ids, attn, msk, mode="mean")
                        loss = -lp.mean()
                    else:
                        if tc.get("online_ema_z", True):
                            ws = normalizer.compute_weights([e["delta"] for e in ex])
                        else:
                            ws = [e["weight"] for e in ex]
                        w = torch.tensor(ws, device=acc.device, dtype=torch.float32)
                        cw = _batch(ex, "chosen", pad_id, acc.device)
                        rj = _batch(ex, "rejected", pad_id, acc.device)
                        lp_w = sequence_logprob(model, *cw, mode=lp_mode)
                        lp_l = sequence_logprob(model, *rj, mode=lp_mode)
                        ref_w = ref_l = None
                        if ref is not None:
                            with torch.no_grad():
                                ref_w = sequence_logprob(ref, *cw, mode=lp_mode)
                                ref_l = sequence_logprob(ref, *rj, mode=lp_mode)
                        loss, margin = rqo_loss(lp_w, lp_l, w, ref_w, ref_l, float(tc.get("dpo_beta", 0.1)))
                        wins.append((margin > 0).float().mean().item())
                        margins.append(margin.mean().item())
                    acc.backward(loss)
                    if acc.sync_gradients:
                        acc.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    if acc.sync_gradients:
                        sched.step()
                        step += 1
                    opt.zero_grad()
                losses.append(loss.item())
                if acc.sync_gradients and (step == 1 or step % 10 == 0 or step == phase_step_cap):
                    acc.print(f"[train] phase {name} step {step}/{phase_step_cap} "
                              f"loss={sum(losses[-10:]) / len(losses[-10:]):.4f}")

        out = save_root / f"phase_{name}"
        acc.wait_for_everyone()
        unwrapped = acc.unwrap_model(model)
        if acc.is_main_process:
            unwrapped.save_pretrained(out)
            tok.save_pretrained(out)
        report["phases"][str(name)] = {
            "examples": len(data),
            "skipped": skipped,
            "optimizer_steps": step,
            "initial_loss": round(losses[0], 6) if losses else None,
            "final_loss": round(sum(losses[-min(5, len(losses)):]) / len(losses[-min(5, len(losses)):]), 6) if losses else None,
            "initial_margin": round(margins[0], 6) if margins else None,
            "final_margin": round(sum(margins[-min(5, len(margins)):]) / len(margins[-min(5, len(margins)):]), 6) if margins else None,
            "pair_accuracy": round(sum(wins[-min(10, len(wins)):]) / len(wins[-min(10, len(wins)):]), 4) if wins else None,
            "z_ema_final": round(normalizer.z_ema, 6) if normalizer.z_ema is not None else None,
            "checkpoint": str(out),
        }
    return report
