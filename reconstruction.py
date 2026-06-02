from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass
class BatchMetrics:
    num_sequences: int
    num_tokens: int
    top1_agreement: float
    top5_overlap: float
    kl_divergence: float
    ce_original: float
    ce_reconstructed: float
    ce_delta: float
    l0_mean: float
    hidden_mse: float


class WeightedAverages:
    def __init__(self) -> None:
        self.total_tokens = 0
        self.total_sequences = 0
        self.weighted: dict[str, float] = {
            "top1_agreement": 0.0,
            "top5_overlap": 0.0,
            "kl_divergence": 0.0,
            "ce_original": 0.0,
            "ce_reconstructed": 0.0,
            "ce_delta": 0.0,
            "l0_mean": 0.0,
            "hidden_mse": 0.0,
        }

    def add(self, metrics: BatchMetrics) -> None:
        weight = metrics.num_tokens
        self.total_tokens += metrics.num_tokens
        self.total_sequences += metrics.num_sequences
        for key in self.weighted:
            self.weighted[key] += getattr(metrics, key) * weight

    def as_dict(self) -> dict[str, float | int]:
        if self.total_tokens == 0:
            raise ValueError("No valid next-token positions were evaluated.")
        output: dict[str, float | int] = {
            "num_sequences": self.total_sequences,
            "num_tokens": self.total_tokens,
        }
        for key, value in self.weighted.items():
            output[key] = value / self.total_tokens
        return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sparse-EAGLE MVE: compare original and SAE-reconstructed next-token distributions."
    )
    parser.add_argument("--model", required=True, help="Hugging Face causal LM id or local model path.")
    parser.add_argument("--sae-release", required=True, help="SAELens pretrained SAE release id.")
    parser.add_argument("--sae-id", required=True, help="SAELens SAE id inside the release.")
    parser.add_argument(
        "--layer",
        type=int,
        required=True,
        help="Decoder layer index whose output hidden state should be SAE reconstructed.",
    )
    parser.add_argument(
        "--prompt-file",
        required=True,
        help="Text, JSON, or JSONL file containing evaluation prompts.",
    )
    parser.add_argument(
        "--text-field",
        default="text",
        help="JSON/JSONL field to read when prompt records are objects.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of prompts.")
    parser.add_argument("--batch-size", type=int, default=1, help="Prompt batch size.")
    parser.add_argument("--max-length", type=int, default=512, help="Tokenizer truncation length.")
    parser.add_argument(
        "--torch-dtype",
        default="bfloat16",
        choices=["auto", "float32", "float16", "bfloat16"],
        help="Dtype for loading the target model.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device used when --device-map is not set. Use cpu for local smoke tests.",
    )
    parser.add_argument(
        "--device-map",
        default=None,
        help='Optional Hugging Face device_map, e.g. "auto". Requires accelerate.',
    )
    parser.add_argument(
        "--sae-device",
        default=None,
        help="Device for SAE compute. Defaults to the same device as the hooked hidden states.",
    )
    parser.add_argument(
        "--sae-token-chunk-size",
        type=int,
        default=256,
        help="Number of token activations to encode/decode per SAE chunk.",
    )
    parser.add_argument(
        "--output-json",
        default="outputs/mve_reconstruction_gap_summary.json",
        help="Where to write aggregate metrics.",
    )
    parser.add_argument(
        "--batch-csv",
        default=None,
        help="Optional CSV path for per-batch metrics.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True to Hugging Face model/tokenizer loading.",
    )
    return parser.parse_args()


def load_prompts(path: Path, text_field: str, limit: int | None) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    if path.suffix.lower() == ".jsonl":
        prompts = []
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                item = json.loads(line)
                prompts.append(extract_prompt(item, text_field))
    elif path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, dict):
            for key in ("prompts", "data", "examples", "items"):
                if key in data:
                    data = data[key]
                    break
        if not isinstance(data, list):
            raise ValueError("JSON prompt file must be a list, or a dict containing prompts/data/examples/items.")
        prompts = [extract_prompt(item, text_field) for item in data]
    else:
        with path.open("r", encoding="utf-8") as file:
            prompts = [line.strip() for line in file if line.strip()]

    prompts = [prompt for prompt in prompts if prompt]
    if limit is not None:
        prompts = prompts[:limit]
    if not prompts:
        raise ValueError(f"No prompts loaded from {path}")
    return prompts


def extract_prompt(item: Any, text_field: str) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        if text_field in item:
            return str(item[text_field])
        if "prompt" in item:
            return str(item["prompt"])
        if "instruction" in item:
            return str(item["instruction"])
        if "question" in item:
            return str(item["question"])
    raise ValueError(f"Cannot extract prompt from record: {item!r}")


def iter_batches(items: list[str], batch_size: int) -> Iterable[list[str]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def resolve_torch_dtype(torch_module: Any, name: str) -> Any:
    if name == "auto":
        return "auto"
    if name == "float32":
        return torch_module.float32
    if name == "float16":
        return torch_module.float16
    if name == "bfloat16":
        return torch_module.bfloat16
    raise ValueError(f"Unsupported dtype: {name}")


def load_sae(release: str, sae_id: str, device: str | None) -> Any:
    try:
        from sae_lens import SAE
    except ImportError as exc:
        raise ImportError("Install sae-lens before running this script: pip install sae-lens") from exc

    kwargs = {"release": release, "sae_id": sae_id}
    if device is not None:
        kwargs["device"] = device

    loaded = SAE.from_pretrained(**kwargs)
    sae = loaded[0] if isinstance(loaded, tuple) else loaded
    sae.eval()
    return sae


def get_sae_dtype(sae: Any, torch_module: Any) -> Any:
    try:
        return next(sae.parameters()).dtype
    except StopIteration:
        return torch_module.float32


def find_decoder_layer(model: Any, layer_index: int) -> tuple[str, Any]:
    candidate_paths = [
        "model.layers",
        "model.model.layers",
        "language_model.model.layers",
        "base_model.model.layers",
        "transformer.h",
        "gpt_neox.layers",
    ]
    for path in candidate_paths:
        value = model
        try:
            for part in path.split("."):
                value = getattr(value, part)
            if 0 <= layer_index < len(value):
                return path, value[layer_index]
        except AttributeError:
            continue
    raise ValueError(
        "Could not find decoder layers on this model. "
        "Add its layer path to find_decoder_layer()."
    )


def replace_first_tensor(output: Any, replacement: Any) -> Any:
    if isinstance(output, tuple):
        return (replacement,) + output[1:]
    if hasattr(output, "last_hidden_state"):
        output.last_hidden_state = replacement
        return output
    return replacement


def first_tensor(output: Any) -> Any:
    if isinstance(output, tuple):
        return output[0]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    return output


class SAEReconstructionHook:
    def __init__(
        self,
        sae: Any,
        torch_module: Any,
        sae_device: str | None,
        token_chunk_size: int,
    ) -> None:
        self.sae = sae
        self.torch = torch_module
        self.sae_device = sae_device
        self.token_chunk_size = token_chunk_size
        self.mask = None
        self.l0_sum = 0.0
        self.mse_sum = 0.0
        self.valid_tokens = 0
        self.current_sae_device = sae_device

    def set_mask(self, attention_mask: Any) -> None:
        self.mask = attention_mask.detach().bool()

    def reset_stats(self) -> None:
        self.l0_sum = 0.0
        self.mse_sum = 0.0
        self.valid_tokens = 0

    def __call__(self, _module: Any, _inputs: Any, output: Any) -> Any:
        hidden = first_tensor(output)
        reconstructed = self.reconstruct_hidden(hidden)
        return replace_first_tensor(output, reconstructed)

    def reconstruct_hidden(self, hidden: Any) -> Any:
        original_shape = hidden.shape
        flat_hidden = hidden.reshape(-1, original_shape[-1])
        reconstructed = self.torch.empty_like(flat_hidden)
        sae_dtype = get_sae_dtype(self.sae, self.torch)
        target_device = self.sae_device or str(flat_hidden.device)
        self.ensure_sae_device(target_device)

        flat_mask = None
        if self.mask is not None:
            flat_mask = self.mask.reshape(-1).to(flat_hidden.device)

        for start in range(0, flat_hidden.shape[0], self.token_chunk_size):
            end = min(start + self.token_chunk_size, flat_hidden.shape[0])
            chunk = flat_hidden[start:end]
            sae_input = chunk.to(device=target_device, dtype=sae_dtype)
            latents = self.sae.encode(sae_input)
            decoded = self.sae.decode(latents).to(device=chunk.device, dtype=chunk.dtype)
            reconstructed[start:end] = decoded

            if flat_mask is None:
                valid_mask = self.torch.ones(end - start, device=chunk.device, dtype=self.torch.bool)
            else:
                valid_mask = flat_mask[start:end]

            valid_count = int(valid_mask.sum().item())
            if valid_count > 0:
                latents_for_valid = latents.to(device=chunk.device)[valid_mask]
                decoded_for_valid = decoded[valid_mask]
                chunk_for_valid = chunk[valid_mask]
                l0 = (latents_for_valid != 0).sum(dim=-1).float()
                mse = (decoded_for_valid.float() - chunk_for_valid.float()).pow(2).mean(dim=-1)
                self.l0_sum += float(l0.sum().item())
                self.mse_sum += float(mse.sum().item())
                self.valid_tokens += valid_count

        return reconstructed.reshape(original_shape)

    def stats(self) -> tuple[float, float]:
        if self.valid_tokens == 0:
            return math.nan, math.nan
        return self.l0_sum / self.valid_tokens, self.mse_sum / self.valid_tokens

    def ensure_sae_device(self, target_device: str) -> None:
        if self.current_sae_device == target_device:
            return
        self.sae.to(target_device)
        self.current_sae_device = target_device


def masked_mean(values: Any, mask: Any) -> float:
    valid = values[mask]
    if valid.numel() == 0:
        return math.nan
    return float(valid.float().mean().item())


def compute_batch_metrics(
    torch_module: Any,
    original_logits: Any,
    reconstructed_logits: Any,
    input_ids: Any,
    attention_mask: Any,
    l0_mean: float,
    hidden_mse: float,
) -> BatchMetrics:
    import torch.nn.functional as functional

    shifted_original = original_logits[:, :-1, :].float()
    shifted_reconstructed = reconstructed_logits[:, :-1, :].float()
    labels = input_ids[:, 1:]
    valid_mask = attention_mask[:, 1:].bool()
    num_tokens = int(valid_mask.sum().item())
    if num_tokens == 0:
        raise ValueError("Batch has no valid next-token positions after shifting.")

    original_top1 = shifted_original.argmax(dim=-1)
    reconstructed_top1 = shifted_reconstructed.argmax(dim=-1)
    top1_agreement = masked_mean((original_top1 == reconstructed_top1).float(), valid_mask)

    k = min(5, shifted_original.shape[-1])
    original_topk = shifted_original.topk(k=k, dim=-1).indices
    reconstructed_topk = shifted_reconstructed.topk(k=k, dim=-1).indices
    topk_matches = (original_topk.unsqueeze(-1) == reconstructed_topk.unsqueeze(-2)).any(dim=-1)
    top5_overlap = masked_mean(topk_matches.float().sum(dim=-1) / k, valid_mask)

    original_log_probs = functional.log_softmax(shifted_original, dim=-1)
    reconstructed_log_probs = functional.log_softmax(shifted_reconstructed, dim=-1)
    original_probs = original_log_probs.exp()
    kl_per_token = (original_probs * (original_log_probs - reconstructed_log_probs)).sum(dim=-1)
    kl_divergence = masked_mean(kl_per_token, valid_mask)

    vocab_size = shifted_original.shape[-1]
    ce_original_all = functional.cross_entropy(
        shifted_original.reshape(-1, vocab_size),
        labels.reshape(-1),
        reduction="none",
    ).reshape_as(labels)
    ce_reconstructed_all = functional.cross_entropy(
        shifted_reconstructed.reshape(-1, vocab_size),
        labels.reshape(-1),
        reduction="none",
    ).reshape_as(labels)
    ce_original = masked_mean(ce_original_all, valid_mask)
    ce_reconstructed = masked_mean(ce_reconstructed_all, valid_mask)

    return BatchMetrics(
        num_sequences=input_ids.shape[0],
        num_tokens=num_tokens,
        top1_agreement=top1_agreement,
        top5_overlap=top5_overlap,
        kl_divergence=kl_divergence,
        ce_original=ce_original,
        ce_reconstructed=ce_reconstructed,
        ce_delta=ce_reconstructed - ce_original,
        l0_mean=l0_mean,
        hidden_mse=hidden_mse,
    )


def metrics_to_row(batch_index: int, metrics: BatchMetrics) -> dict[str, float | int]:
    return {"batch_index": batch_index, **metrics.__dict__}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)
        file.write("\n")


def infer_input_device(model: Any, fallback: str) -> str:
    for parameter in model.parameters():
        device = getattr(parameter, "device", None)
        if device is not None and getattr(device, "type", None) != "meta":
            return str(device)
    return fallback


def main() -> None:
    args = parse_args()

    import torch
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = load_prompts(Path(args.prompt_file), args.text_field, args.limit)
    dtype = resolve_torch_dtype(torch, args.torch_dtype)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.device_map is not None:
        model_kwargs["device_map"] = args.device_map
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if args.device_map is None:
        model.to(args.device)
    model.eval()

    layer_path, layer_module = find_decoder_layer(model, args.layer)
    initial_sae_device = args.sae_device
    if initial_sae_device is None and args.device_map is None:
        initial_sae_device = args.device
    sae = load_sae(args.sae_release, args.sae_id, initial_sae_device)
    hook = SAEReconstructionHook(
        sae=sae,
        torch_module=torch,
        sae_device=initial_sae_device,
        token_chunk_size=args.sae_token_chunk_size,
    )

    accumulator = WeightedAverages()
    batch_rows: list[dict[str, float | int]] = []

    input_device = infer_input_device(model, args.device)

    for batch_index, batch_prompts in enumerate(
        tqdm(list(iter_batches(prompts, args.batch_size)), desc="Evaluating batches")
    ):
        encoded = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length,
        )
        encoded = {key: value.to(input_device) for key, value in encoded.items()}

        with torch.inference_mode():
            original_logits = model(**encoded).logits.detach()

        hook.reset_stats()
        hook.set_mask(encoded["attention_mask"])
        handle = layer_module.register_forward_hook(hook)
        try:
            with torch.inference_mode():
                reconstructed_logits = model(**encoded).logits.detach()
        finally:
            handle.remove()

        l0_mean, hidden_mse = hook.stats()
        metrics = compute_batch_metrics(
            torch,
            original_logits=original_logits,
            reconstructed_logits=reconstructed_logits,
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            l0_mean=l0_mean,
            hidden_mse=hidden_mse,
        )
        accumulator.add(metrics)
        batch_rows.append(metrics_to_row(batch_index, metrics))

    summary = {
        "model": args.model,
        "sae_release": args.sae_release,
        "sae_id": args.sae_id,
        "layer": args.layer,
        "layer_path": layer_path,
        "prompt_file": args.prompt_file,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "metrics": accumulator.as_dict(),
    }
    write_json(Path(args.output_json), summary)

    if args.batch_csv is not None:
        csv_path = Path(args.batch_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(batch_rows[0].keys()))
            writer.writeheader()
            writer.writerows(batch_rows)

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
