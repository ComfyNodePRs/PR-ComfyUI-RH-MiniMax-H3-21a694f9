# ComfyUI-RH-MiniMax-H3

[![RunningHub China](https://img.shields.io/badge/RunningHub-China-2F80ED)](https://www.runninghub.cn/?inviteCode=rh-v1367)
[![RunningHub International](https://img.shields.io/badge/RunningHub-International-7B61FF)](https://www.runninghub.ai/?inviteCode=rh-v1367)
[![English](https://img.shields.io/badge/Language-English-2563EB)](./README.md)
[![简体中文](https://img.shields.io/badge/Language-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-EF4444)](./README_CN.md)

![License](https://img.shields.io/badge/License-Apache%202.0-green)

MiniMax-H3 的 ComfyUI 原生音视频生成节点。模型组件全部在 ComfyUI 进程内
运行，不依赖 SGLang 服务或 Diffusers Pipeline。基于官方
[MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3) 项目。

## ✨ 功能特点

- 支持 T2VA、FL2VA、Ref2VA（含仅音频参考）和视频转音频
- 仅展示 2 个一体化生成节点和 3 个模型加载节点，界面更精简
- 支持 INT8 ConvRot、可选 turbo LoRA、模型卸载和注意力后端
- 注意力后端：`auto`、`sdpa`、`sage`、`ck`（Comfy Kitchen INT8，内核与 `--use-ck-attention` 相同）
- 内置文生、首尾帧、多模态参考及 V2A 示例工作流

## 🛠️ 安装指南

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/RH-RunningHub/ComfyUI-RH-MiniMax-H3.git
pip install -r ComfyUI-RH-MiniMax-H3/requirements.txt
```

安装完成后重启 ComfyUI。

## 📦 模型下载与安装

使用转换后的 INT8 ConvRot 完整模型包。

| 优先级 | 来源 | 用途 |
|---|---|---|
| 1 | [Hugging Face INT8 ConvRot](https://huggingface.co/Gluttony10/MiniMax-H3-INT8-CONVROT) | 首选转换后权重 |
| 2 | [ModelScope INT8 ConvRot](https://modelscope.cn/models/Gluttony10/MiniMax-H3-INT8-CONVROT) | 国内首选镜像 |

两个转换仓库包含相同的完整模型包，请在 **ComfyUI 根目录**中任选一组命令
执行，不要重复下载。完整模型约 95 GiB，建议预留至少 110 GiB 磁盘空间。

### 模型目录结构

所有模型应放在 `ComfyUI/models/MiniMax-H3-INT8-CONVROT/`，结构如下：

```text
ComfyUI/
└── models/
    └── MiniMax-H3-INT8-CONVROT/
        ├── MiniMax-H3-FL2VA-int8_convrot.safetensors
        ├── MiniMax-H3-Ref2VA-int8_convrot.safetensors
        ├── qwen3-vl-32b-int8_convrot.safetensors
        ├── MiniMax-H3-video_vae.safetensors
        ├── MiniMax-H3-audio_vae.safetensors
        ├── minimax_h3_fl2v_turbo_4step_v0.1.safetensors
        ├── minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors
        ├── minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors
        ├── minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors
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
            └── ... 配置结构与 FL2VA 相同
```

插件会自动识别转换后的完整模型包；旧目录
`ComfyUI/models/MiniMax-H3` 仍然兼容。

### 下载方式

#### 方式 1：从 Hugging Face 下载（推荐）

```bash
cd /path/to/ComfyUI
python3 -m pip install -U huggingface_hub
hf download Gluttony10/MiniMax-H3-INT8-CONVROT \
  --local-dir ./models/MiniMax-H3-INT8-CONVROT
```

下载中断或仓库更新后，重新执行同一条命令即可续传或更新。对于内存不低于
64 GiB 的高带宽机器，可在 `hf download` 前添加
`HF_XET_HIGH_PERFORMANCE=1` 以提高吞吐。

#### 方式 2：从 ModelScope 下载（国内用户）

```bash
cd /path/to/ComfyUI
python3 -m pip install -U modelscope
modelscope download --model Gluttony10/MiniMax-H3-INT8-CONVROT \
  --local_dir ./models/MiniMax-H3-INT8-CONVROT
```

#### 方式 3：手动下载

| 模型 | 链接 | 说明 |
|---|---|---|
| Hugging Face 完整包 | [Gluttony10/MiniMax-H3-INT8-CONVROT](https://huggingface.co/Gluttony10/MiniMax-H3-INT8-CONVROT) | 含 INT8 ConvRot 权重、VAE 和 turbo LoRA |
| ModelScope 完整包 | [Gluttony10/MiniMax-H3-INT8-CONVROT](https://modelscope.cn/models/Gluttony10/MiniMax-H3-INT8-CONVROT) | 国内同内容镜像 |

### 可选 Turbo LoRA

需要更少采样步数时，在模型加载节点中选择其中一个 turbo LoRA。
不选 LoRA 则使用基础转换权重。

| 文件 | 典型用途 |
|---|---|
| `minimax_h3_fl2v_turbo_4step_v0.1.safetensors` | FL2VA / T2VA 4 步 turbo |
| `minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors` | FL2VA / T2VA 4 步 turbo，面向 768p |
| `minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors` | FL2VA / T2VA 8 步 turbo |
| `minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors` | Ref2VA 4 步 turbo |

模型权重不适用本仓库的 Apache-2.0 许可证，使用前请阅读上游模型条款。

## 🚀 使用方法

主要节点位于 `RunningHub/MiniMax H3`。两个生成节点均输出 `frames`、`audio`
和 `av_latent`。建议从示例工作流开始：

- [文生视频与音频](examples/workflows/videogen_t2va.json)
- [视频转音频](examples/workflows/videogen_v2a.json)
- [图片/音频参考生成](examples/workflows/refgen_image_audio.json)

旧工作流可使用迁移工具：

```bash
python3 tools/migrate_workflow.py old_workflow.json --in-place
```

旧版分立节点仍可正常加载和执行已有工作流，但已标记为废弃，不再出现在节点
搜索、节点树或端口拖拽推荐中。

## 📝 节点参考

| 节点 | 用途 |
|---|---|
| `RHMiniMaxH3ModelLoader` | 加载 FL2VA / Ref2VA DiT 和可选 LoRA |
| `RHMiniMaxH3TextEncoderLoader` | 加载 Qwen3-VL 文本编码器 |
| `RHMiniMaxH3VAELoader` | 加载视频与音频 VAE |
| `RHMiniMaxH3VideoGen` | T2VA / FL2VA / V2A；支持文本、首尾帧或源视频 |
| `RHMiniMaxH3RefGen` | Ref2VA；按顺序输入图片、视频和音频参考，也可只接音频 |

加载节点和生成节点上的 `attention_backend`：

| 取值 | 行为 |
|---|---|
| `auto` | 跟随 ComfyUI 当前优化注意力 |
| `sdpa` | PyTorch SDPA |
| `sage` | 可用时使用 SageAttention |
| `ck` | Comfy Kitchen INT8 注意力（内核与 `--use-ck-attention` 相同；不可用时会报错） |

## 环境要求

- ComfyUI 0.27 或更高版本（建议 0.28+）
- 与 ComfyUI 兼容的 PyTorch CUDA、Triton 和 `comfy-kitchen`
- Ref2VA 视频/音频参考需要 `ffmpeg` 和 `ffprobe`
- 安装 `requirements.txt` 中的 Python 依赖
- 满足 MiniMax-H3 运行需求的内存、显存和高速模型存储

## 📄 许可证

插件代码按 [Apache-2.0](LICENSE) 许可证发布；模型权重遵循其上游许可证。
源码归属及第三方声明见 [NOTICE.md](NOTICE.md)。

## 🔗 相关链接

[![RunningHub China](https://img.shields.io/badge/RunningHub-China-2F80ED)](https://www.runninghub.cn/?inviteCode=rh-v1367)
[![RunningHub International](https://img.shields.io/badge/RunningHub-International-7B61FF)](https://www.runninghub.ai/?inviteCode=rh-v1367)

- [MiniMax-H3 官方项目](https://github.com/MiniMax-AI/MiniMax-H3)
- [Hugging Face INT8 ConvRot 权重](https://huggingface.co/Gluttony10/MiniMax-H3-INT8-CONVROT)
- [ModelScope INT8 ConvRot 权重](https://modelscope.cn/models/Gluttony10/MiniMax-H3-INT8-CONVROT)

## 🙏 致谢

本项目基于 [MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3)，由 MiniMax-AI 开发。
