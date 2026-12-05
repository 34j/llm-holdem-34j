"""Inference wrapper (`LLMBot`) for playing live Hold'em hands and offline evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from tqdm import tqdm

from llm_holdem_34j.engine import Action, HoldemHand, parse_action


def _load_model_and_tokenizer(
    model_id_or_path: str,
    adapter_path: str | None = None,
    device: str | None = None,
) -> tuple[Any, Any, Any]:
    try:
        import peft
        import torch
        import transformers
    except ImportError as exc:
        msg = "Inference requires train dependencies: pip install 'llm-holdem-34j[train]'."
        raise ImportError(msg) from exc

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = resolved_device.startswith("cuda") and torch.cuda.get_device_capability()[0] >= 8
    dtype = (
        torch.bfloat16
        if use_bf16
        else (torch.float16 if resolved_device.startswith("cuda") else torch.float32)
    )

    path_obj = Path(model_id_or_path)
    is_adapter_dir = (path_obj / "adapter_config.json").exists()

    tokenizer: Any
    if is_adapter_dir and adapter_path is None:
        cfg = peft.PeftConfig.from_pretrained(model_id_or_path)
        base_id = cfg.base_model_name_or_path
        if base_id is None:
            msg = f"Adapter config at {model_id_or_path} has no base_model_name_or_path."
            raise ValueError(msg)
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_id_or_path,
            trust_remote_code=True,
        )
        base = transformers.AutoModelForCausalLM.from_pretrained(
            base_id,
            dtype=dtype,
            trust_remote_code=True,
        )
        model = peft.PeftModel.from_pretrained(base, model_id_or_path).merge_and_unload()
    else:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            adapter_path or model_id_or_path,
            trust_remote_code=True,
        )
        base = transformers.AutoModelForCausalLM.from_pretrained(
            model_id_or_path,
            dtype=dtype,
            trust_remote_code=True,
        )
        if adapter_path is not None:
            model = peft.PeftModel.from_pretrained(base, adapter_path).merge_and_unload()
        else:
            model = base

    tok = cast("Any", tokenizer)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model.to(resolved_device)
    model.eval()
    return model, tok, torch


class LLMBot:
    """Texas Hold'em bot powered by a fine-tuned causal LLM."""

    def __init__(
        self,
        model_id_or_path: str,
        adapter_path: str | None = None,
        device: str | None = None,
        temperature: float = 0.0,
        max_new_tokens: int = 8,
        name: str | None = None,
    ) -> None:
        self.name = name or Path(adapter_path or model_id_or_path).name
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.model, self.tokenizer, self._torch = _load_model_and_tokenizer(
            model_id_or_path=model_id_or_path,
            adapter_path=adapter_path,
            device=device,
        )

    def predict_batch(
        self,
        prompts: list[str],
        batch_size: int = 32,
        *,
        show_progress: bool = False,
    ) -> list[str]:
        """Generate compact SpinGPT actions for a batch of prompts."""
        torch = self._torch
        outputs: list[str] = []
        do_sample = self.temperature > 1e-6

        indices = range(0, len(prompts), batch_size)
        pbar = tqdm(indices, desc=f"Evaluating {self.name}", disable=not show_progress)
        with torch.inference_mode():
            for start in pbar:
                chunk = prompts[start : start + batch_size]
                enc = self.tokenizer(chunk, return_tensors="pt", padding=True).to(self.model.device)
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": self.max_new_tokens,
                    "do_sample": do_sample,
                    "pad_token_id": self.tokenizer.pad_token_id,
                    "eos_token_id": self.tokenizer.eos_token_id,
                }
                if do_sample:
                    gen_kwargs["temperature"] = self.temperature
                gen_ids = self.model.generate(**enc, **gen_kwargs)
                prompt_len = enc["input_ids"].shape[1]
                for row in gen_ids:
                    text = self.tokenizer.decode(row[prompt_len:], skip_special_tokens=True).strip()
                    first_tok = text.split()[0] if text.split() else ""
                    outputs.append(first_tok)
        return outputs

    def act(self, hand: HoldemHand) -> Action:
        """Predict an action for the current Hold'em decision point."""
        prompt = hand.format_prompt()
        raw = self.predict_batch([prompt], batch_size=1)[0]
        parsed = parse_action(raw)
        if parsed is not None:
            return parsed
        # Fallback handled by engine sanitizer if raw output wasn't parseable
        return Action("x") if hand.legal_info().can_check else Action("f")
