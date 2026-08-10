# ComfyUI-RH-MiniMax-H3

![License](https://img.shields.io/badge/License-Apache%202.0-green)

[中文说明](README_CN.md) · [RunningHub China](https://www.runninghub.cn/?inviteCode=rh-v1367) · [RunningHub International](https://www.runninghub.ai/?inviteCode=rh-v1367)

Native MiniMax-H3 audio-video generation nodes for ComfyUI. Model components run
inside the ComfyUI process without an SGLang server or Diffusers pipeline.

## Features

- T2VA, FL2VA, Ref2VA, and video-to-audio generation
- A focused UI with two generation nodes and three model loaders
- INT8 ConvRot weights, LoRA, offload, and optional attention backends
- Example workflows for text, keyframe, multimodal-reference, and V2A tasks

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/RH-RunningHub/ComfyUI-RH-MiniMax-H3.git
pip install -r ComfyUI-RH-MiniMax-H3/requirements.txt
```

Restart ComfyUI after installation.

## Models

Use the complete converted INT8 ConvRot model package.

| Priority | Source | Purpose |
|---|---|---|
| 1 | [Hugging Face INT8 ConvRot](https://huggingface.co/Gluttony10/MiniMax-H3-INT8-CONVROT) | Preferred converted weights |
| 2 | [ModelScope INT8 ConvRot](https://modelscope.cn/models/Gluttony10/MiniMax-H3-INT8-CONVROT) | Preferred China mirror |

The converted repositories contain the same complete bundle. Run **one** of the
following commands from the ComfyUI root directory. The download is about
95 GiB, so keep at least 110 GiB of free disk space.

Hugging Face (recommended):

```bash
cd /path/to/ComfyUI
python3 -m pip install -U huggingface_hub
hf download Gluttony10/MiniMax-H3-INT8-CONVROT \
  --local-dir ./models/MiniMax-H3-INT8-CONVROT
```

Re-run the same command to resume or update an interrupted download. On a
high-bandwidth machine with at least 64 GiB RAM, prefix the `hf download`
command with `HF_XET_HIGH_PERFORMANCE=1` for maximum throughput.

ModelScope (China mirror):

```bash
cd /path/to/ComfyUI
python3 -m pip install -U modelscope
modelscope download --model Gluttony10/MiniMax-H3-INT8-CONVROT \
  --local_dir ./models/MiniMax-H3-INT8-CONVROT
```

Recommended self-contained layout:

```text
ComfyUI/models/MiniMax-H3-INT8-CONVROT/
├── MiniMax-H3-FL2VA-int8_convrot.safetensors
├── MiniMax-H3-Ref2VA-int8_convrot.safetensors
├── qwen3-vl-32b-int8_convrot.safetensors
├── MiniMax-H3-video_vae.safetensors
├── MiniMax-H3-audio_vae.safetensors
├── minimax_h3_fl2v_turbo_4step_v0.1.safetensors
├── FL2VA/
│   ├── model_index.json
│   ├── transformer/config.json
│   ├── text_encoder/config.json
│   ├── tokenizer/
│   ├── processor/
│   ├── video_vae/config.json
│   ├── video_vae/source/config.json
│   └── audio_vae/config.json
└── Ref2VA/
    └── ... same configuration layout
```

The plugin automatically detects the complete converted bundle. The legacy
`ComfyUI/models/MiniMax-H3` directory remains supported.

Model weights are not covered by this repository's Apache-2.0 license. Review
the upstream model terms before use.

## Usage

The main nodes are under `RunningHub/MiniMax H3`:

| Node | Purpose |
|---|---|
| `RHMiniMaxH3ModelLoader` | Load the FL2VA / Ref2VA DiT and optional LoRA |
| `RHMiniMaxH3TextEncoderLoader` | Load the Qwen3-VL text encoder |
| `RHMiniMaxH3VAELoader` | Load the video and audio VAEs |
| `RHMiniMaxH3VideoGen` | T2VA / FL2VA / V2A from text, keyframes, or a source video |
| `RHMiniMaxH3RefGen` | Ref2VA with ordered image, video, and audio references |

Both output `frames`, `audio`, and `av_latent`. Start with the bundled workflows:

- [Text-to-video+audio](examples/workflows/videogen_t2va.json)
- [Video-to-audio](examples/workflows/videogen_v2a.json)
- [Image/audio reference generation](examples/workflows/refgen_image_audio.json)

Older workflows can be migrated with:

```bash
python3 tools/migrate_workflow.py old_workflow.json --in-place
```

Legacy granular nodes remain registered so existing workflows still load and
run, but they are deprecated and hidden from search, the node tree, and
slot-drag suggestions.

## Requirements

- ComfyUI 0.27 or newer (0.28+ recommended)
- A ComfyUI-compatible CUDA build of PyTorch, Triton, and `comfy-kitchen`
- `ffmpeg` and `ffprobe` for Ref2VA video/audio references
- Python packages listed in `requirements.txt`
- Sufficient RAM, VRAM, and fast model storage for MiniMax-H3

## License

Plugin code is licensed under [Apache-2.0](LICENSE). Model weights use their
upstream licenses. See [NOTICE.md](NOTICE.md) for attribution and third-party
notices.

## Links

- [Official MiniMax-H3 project](https://github.com/MiniMax-AI/MiniMax-H3)
- [RunningHub China](https://www.runninghub.cn/?inviteCode=rh-v1367)
- [RunningHub International](https://www.runninghub.ai/?inviteCode=rh-v1367)
