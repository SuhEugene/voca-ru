# What lives in `.cache` and how to get it back

`.cache` is git-ignored and shared by every agent. On 2026-11-29 it was trimmed
from 46.6 GB to ~25 GB by deleting everything that is either published on
HuggingFace or rebuildable locally. Anything below that is missing can be
restored with the command next to it.

## Rebuild locally (fast)

| what | command |
|---|---|
| merged Russian stress model (4.2 GB) | `python scripts/gen/merge_lora.py --base .cache/models/qwen3-tts-1.7b --lora .cache/models/qwen3-tts-ru-stress/lora --out .cache/models/qwen3-tts-1.7b-ru-stress-merged` — reproduces the old file bit-exactly (verified: max abs diff 0 over 480 tensors) |
| corpus (6 GB, audio + manifests) | `sh scripts/gen/fetch-corpus.sh` (dataset `SuhEugene/voca-ru-corpus`) |
| front-end tables | `scripts/gen/build_stress_dict.py`, `build_g2p_lexicon.py`, `build_stress_endings.py` (need `.cache/models/ruaccent`) |

## Download from HuggingFace

```sh
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base --local-dir .cache/models/qwen3-tts-1.7b
hf download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign --local-dir .cache/models/qwen3-tts-1.7b-voicedesign
hf download siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf --local-dir .cache/models/qwen3-tts-ru-stress/lora
```

VoiceDesign is only needed to design a **new** voice; the two chosen references
are already committed in `assets/voices/`.

## Deliberately kept

`ruaccent` (dictionaries for the builders), `wav2vec2-xlsr-ru` (meter2 stress
judge), `whisper-large-v3-turbo` (WER judge), `wav2vec2-lv-60-espeak-cv-ft`
(aligner for `annotate`), `fleurs-ru` (held-out coverage benchmark), the 37 MB
stress LoRA, plus `.cache/venvs`, `.cache/uv`, `.cache/rustup` and
`.cache/python` — the toolchains take longer than 15 minutes to rebuild here.
