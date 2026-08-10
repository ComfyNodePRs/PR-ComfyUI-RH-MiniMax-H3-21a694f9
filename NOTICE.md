# Notices and provenance

This custom-node package contains adaptations of the MiniMax-H3 model runtime.
The original reference snapshot used for the native H3 implementation is:

- source package: `MiniMax-AI-Dev/Internal-0727-private-3`
- baseline commit: `5d8a20b1717f`
- upstream project license: Apache License 2.0

The current public upstream project is `MiniMax-AI/MiniMax-H3`. Model weights
are distributed separately under the terms published with that release; this
repository's Apache-2.0 license does not grant rights to those weights.

Adapted portions include the H3 DiT architecture and weight-layout handling,
the packed audio/video sequence contract, the rectified-flow scheduler, and
the MiniMax-H3 video/audio VAE modules.

The adapted files were changed to:

- remove SGLang server, manager, distributed, and compiled-kernel dependencies;
- replace tensor-parallel linear layers with single-device PyTorch modules;
- use PyTorch SDPA and eager PyTorch rotary/math fallbacks;
- expose ComfyUI node and model-lifecycle contracts;
- support streamed safetensors materialisation from a meta-device model.

No MiniMax-H3 model weights are included. Users remain responsible for the
licence and confidentiality terms that apply to their checkpoint files.

ComfyUI and Transformers are runtime dependencies/interfaces; their source code
is not bundled in this archive.

## Sol-Attn sparse-attention kernels

`minimax_h3_nodes/vendor/solattn/` contains Triton forward kernels for Sol-Attn,
an inference-only sparse-attention method:

- source package: `kijai/ComfyUI-SolAttn_triton`
- baseline commit: `acfe1cfb4905` (2026-08-03)
- method: Sol-Attn, arXiv 2607.24027 (NVlabs / MIT Han Lab)

The kernels are used unmodified; only the package `__init__` and the call-site
integration are ours. NVIDIA's own release ships CuTe DSL kernels limited to
SM90/SM100; this Triton rewrite is what makes the method usable on SM120
(workstation Blackwell). Triton is an optional dependency — when it is absent
or the kernel fails to load, the sampler falls back to dense SDPA.
