"""Merge the Russian stress LoRA into the Qwen3-TTS base model.

The published adapter (`siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf`, shipped in
`.cache/models/qwen3-tts-ru-stress/lora`) is applied to `talker.model`: every
`layers.N.*_proj` weight of that tower gets `W += (B @ A) * alpha / r`. This
script rebuilds the merged checkpoint, so the 4.2 GB `.cache/models/
qwen3-tts-1.7b-ru-stress-merged` can be deleted and regenerated in a few
minutes instead of re-downloading it.

    python scripts/gen/merge_lora.py \
        --base .cache/models/qwen3-tts-1.7b \
        --lora .cache/models/qwen3-tts-ru-stress/lora \
        --out .cache/models/qwen3-tts-1.7b-ru-stress-merged
"""

import argparse
import json
import pathlib
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Files the merged directory needs besides the weights: everything the base
# ships that the TTS loader reads, minus the weights themselves.
COPIED = ("config.json", "generation_config.json", "preprocessor_config.json",
          "tokenizer_config.json", "vocab.json", "merges.txt", "clone_ref.wav",
          "speech_tokenizer")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=pathlib.Path, required=True)
    parser.add_argument("--lora", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--target", default="talker.model",
                        help="module the adapter was trained on (adapter.json applied_to)")
    args = parser.parse_args()

    meta = json.loads((args.lora / "adapter.json").read_text())
    rank, alpha = meta["r"], meta["alpha"]
    scale = alpha / rank
    target = meta.get("applied_to", args.target)

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(args.base / "model.safetensors", "pt") as handle:
        for name in handle.keys():
            tensors[name] = handle.get_tensor(name)

    pairs = {}
    with safe_open(args.lora / "adapter.safetensors", "pt") as handle:
        for name in handle.keys():
            stem, _, kind = name.rpartition(".lora_")
            pairs.setdefault(stem, {})[kind.split(".")[0]] = handle.get_tensor(name)

    merged = 0
    for stem, pair in pairs.items():
        key = f"{target}.{stem}.weight"
        base = tensors.get(key)
        if base is None:
            raise SystemExit(f"base has no {key}")
        delta = (pair["B"].float() @ pair["A"].float()) * scale
        tensors[key] = (base.float() + delta).to(base.dtype)
        merged += 1

    args.out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out / "model.safetensors"), metadata={"format": "pt"})
    for name in COPIED:
        source = args.base / name
        if source.is_dir():
            shutil.copytree(source, args.out / name, dirs_exist_ok=True)
        elif source.exists():
            shutil.copy2(source, args.out / name)
    print(json.dumps({"merged": merged, "rank": rank, "alpha": alpha,
                      "target": target, "out": str(args.out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
