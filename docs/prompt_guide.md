# MiniMax-H3 提示词书写指导（官方文档整理）

来源（官方仓库 `MiniMaxAI/MiniMax-H3` 的 `docs/` 目录）：

- [VIDEO_PROMPT_WRITING_GUIDE_base_en.md](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md) — 基础模式（T2VA / I2VA / FL2VA / L2VA）
- [VIDEO_PROMPT_WRITING_GUIDE_ref_en.md](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md) — 全参考模式（Full-Reference）

> 全部字段正文一律用**英文**书写。只有两类内容保留原文：`<d>` 里的台词/歌词、画面中实际可见的文字。

---

## 第一部分 基础模式（T2VA / I2VA / FL2VA / L2VA）

### 1. 四种任务

| 任务 | 含义 |
|---|---|
| T2VA | 纯文本构建完整视听时间线 |
| I2VA | T2VA 正文 + 首帧指令 + 从首帧向前发展的视觉路径 |
| FL2VA | T2VA 正文 + 首尾帧指令 + 从首帧到尾帧的连续路径 |
| L2VA | T2VA 正文 + 尾帧指令 + 从合理的前置状态收敛到尾帧 |

### 2. 最终提示词结构

#### 2.1 第一部分：图像对齐指令（T2VA 没有，直接从三个核心字段开始）

I2VA：

```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.
```

FL2VA：

```text
How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot N) aligns with the S.SS-second mark of the target video.
```

L2VA：

```text
How the referenc