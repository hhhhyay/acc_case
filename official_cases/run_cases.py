#!/usr/bin/env python3
"""官方 cookbook 用例 runner —— 自动跑 curl + 判定 + 输出 JSON 报告。

所有系列的 smoke case 内嵌在 CASES_BY_SERIES 里（按 MD 文档提炼）。
"""
from __future__ import annotations
import argparse
import base64
import json
import os
import re
import sys
import time
import subprocess
import textwrap
from pathlib import Path

# 内嵌 64x64 纯色 PNG（base64），用于多模态用例，避免依赖外网图片 URL。
# 节点通常无外网，用 data: URL 最稳。
TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAT0lEQVR42u3PQQkAAAgEsEtiTiMaywi"
    "+hcEKLNXzWgQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQELgt"
    "9cOE8/JmApAAAAABJRU5ErkJggg=="
)
TINY_IMAGE_URL = "data:image/png;base64," + TINY_PNG_B64


def _make_tiny_wav_data_url(seconds: float = 0.6, sr: int = 16000) -> str:
    """运行时合成一段 440Hz 正弦 WAV，返回 data URL。

    避免依赖外网音频文件（评测节点通常无外网）。
    """
    import math
    import struct
    n = int(sr * seconds)
    frames = b"".join(
        struct.pack("<h", int(2000 * math.sin(2 * math.pi * 440 * i / sr)))
        for i in range(n)
    )
    header = (
        b"RIFF" + struct.pack("<I", 36 + len(frames)) + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16)
        + b"data" + struct.pack("<I", len(frames))
    )
    return "data:audio/wav;base64," + base64.b64encode(header + frames).decode()


TINY_AUDIO_URL = _make_tiny_wav_data_url()

# ---------------------------------------------------------------------------
# 多模态素材
#   official : 严格对齐官方文档示例的 URL（MD 文档 C-04 / 各系列示例）
#   offline  : 评测节点无外网时改用 base64（官方同样支持的形态，见 MD 第 84、338 行）
#   dir      : --media-dir 指定本地文件，转 base64
# ---------------------------------------------------------------------------
MEDIA_OFFICIAL: dict[str, str | None] = {
    "image": "https://example.com/chart.png",
    "video": "https://example.com/clip.mp4",
    "audio": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_en.wav",
}

MEDIA_OFFLINE: dict[str, str | None] = {
    "image": TINY_IMAGE_URL,
    "video": None,          # 视频无法内嵌合成，缺失时用例 SKIP 并注明
    "audio": TINY_AUDIO_URL,
}

MEDIA_PLACEHOLDER = {
    "__MEDIA_IMAGE__": "image",
    "__MEDIA_VIDEO__": "video",
    "__MEDIA_AUDIO__": "audio",
}

MEDIA_FILENAMES = {
    "image": ["test.png", "test.jpg", "test.jpeg"],
    "video": ["test.mp4", "test.avi", "test.mov"],
    "audio": ["test.wav", "test.mp3", "test.flac"],
}
MEDIA_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".mp4": "video/mp4", ".avi": "video/x-msvideo", ".mov": "video/quicktime",
    ".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac",
}


def resolve_media(mode: str = "official", media_dir: str | None = None) -> dict[str, str | None]:
    """按模式解析各模态素材 URL。

    mode:
      official - 官方文档示例 URL（默认）
      offline  - 内嵌 base64，适配无外网节点
      dir      - 从 media_dir 读本地文件转 base64，缺失的模态回落到 offline
    """
    if mode == "offline":
        return dict(MEDIA_OFFLINE)
    if mode == "dir":
        result = dict(MEDIA_OFFLINE)
        if not media_dir:
            print("[WARN] --media-mode dir 但未提供 --media-dir", file=sys.stderr)
            return result
        d = Path(media_dir)
        if not d.is_dir():
            print(f"[WARN] --media-dir 不存在: {media_dir}", file=sys.stderr)
            return result
        for modality, names in MEDIA_FILENAMES.items():
            for fn in names:
                p = d / fn
                if p.is_file():
                    mime = MEDIA_MIME.get(p.suffix.lower(), "application/octet-stream")
                    b64 = base64.b64encode(p.read_bytes()).decode()
                    result[modality] = f"data:{mime};base64,{b64}"
                    break
        return result
    return dict(MEDIA_OFFICIAL)


def detect_modalities(model_path: str | None) -> dict[str, bool | None]:
    """从 config.json 探测支持的模态。

    返回 {"image": True/False/None, "video": ..., "audio": ...}；None 表示无法判断。
    """
    unknown = {"image": None, "video": None, "audio": None}
    if not model_path:
        return unknown
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.is_file():
        return unknown
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return unknown

    archs = " ".join(cfg.get("architectures") or []).lower()
    cfg_text = json.dumps(cfg).lower()

    image_keys = ("vision_config", "image_token_id", "mm_vision_tower", "vision_tower")
    audio_keys = ("audio_config", "audio_token_id", "whisper", "speech")
    video_keys = ("video_token_id", "video_config")

    image = any(k in cfg for k in image_keys) or any(k in archs for k in ("vl", "vision", "omni", "multimodal"))
    audio = any(k in cfg for k in audio_keys) or "audio" in archs or "asr" in archs or "omni" in archs
    video = any(k in cfg for k in video_keys) or "video" in cfg_text

    # 有 model_type 但没有任何多模态线索 → 明确为纯文本
    if not (image or audio or video) and cfg.get("model_type"):
        return {"image": False, "video": False, "audio": False}
    return {
        "image": image if image else (False if cfg.get("model_type") else None),
        "video": video if video else (False if cfg.get("model_type") else None),
        "audio": audio if audio else (False if cfg.get("model_type") else None),
    }


def _resolve_media(obj, media: dict[str, str | None], missing: set | None = None):
    """递归把 __MEDIA_*__ 占位符替换成实际 URL，收集缺失模态到 missing。"""
    if missing is None:
        missing = set()
    if isinstance(obj, dict):
        return {k: _resolve_media(v, media, missing)[0] for k, v in obj.items()}, missing
    if isinstance(obj, list):
        return [_resolve_media(v, media, missing)[0] for v in obj], missing
    if isinstance(obj, str):
        modality = MEDIA_PLACEHOLDER.get(obj)
        if modality:
            url = media.get(modality)
            if url is None:
                missing.add(modality)
                return obj, missing
            return url, missing
    return obj, missing

# ---------------------------------------------------------------------------
# 所有 smoke cases —— 每个系列 5-10 条，覆盖 MD 文档的特征测试点
# ---------------------------------------------------------------------------

CASES_BY_SERIES: dict[str, list[dict]] = {

    # ======================================================================
    # 1. GLM 系列 (GLM5.3/5.2/5.1/5/4.7, zai-org)
    #    特征: reasoning_effort 三档 (max 默认 / high / low) + Multimodal image/video
    # ======================================================================
    "glm": [
        {
            "name": "basic_chat_max_default",
            "category": "basic",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Summarize sparse attention in one sentence."}],
                "max_tokens": 4096,
            },
            "expect": {"http": 200, "content_nonempty": True, "reasoning_nonempty": True},
            "desc": "Think Max (默认档, 省略 reasoning_effort)",
        },
        {
            "name": "think_low",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Summarize sparse attention in one sentence."}],
                "max_tokens": 4096,
                "chat_template_kwargs": {"reasoning_effort": "low"},
            },
            "expect": {"http": 200, "content_nonempty": True, "reasoning_nonempty": True},
            "desc": "Think Low — chat_template_kwargs.reasoning_effort=low",
        },
        {
            "name": "think_high",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Summarize sparse attention in one sentence."}],
                "temperature": 1,
                "max_tokens": 4096,
                "chat_template_kwargs": {"reasoning_effort": "high"},
            },
            "expect": {"http": 200, "content_nonempty": True, "reasoning_nonempty": True},
            "desc": "Think High",
        },
        {
            "name": "multimodal_image",
            "category": "multimodal",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "__MEDIA_IMAGE__"}},
                        {"type": "text", "text": "Describe the image briefly."},
                    ],
                }],
                "max_tokens": 256,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "多模态-图片输入",
            "requires_modality": "image",
        },
        {
            "name": "multimodal_video",
            "category": "multimodal",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": "__MEDIA_VIDEO__"}},
                        {"type": "text", "text": "Describe the video in one sentence."},
                    ],
                }],
                "max_tokens": 256,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "多模态-视频输入",
            "requires_modality": "video",
        },
        {
            "name": "models_endpoint",
            "category": "basic",
            "path": "/v1/models",
            "method": "GET",
            "expect": {"http": 200},
            "desc": "GET /v1/models",
        },
    ],

    # ======================================================================
    # 2. DeepSeek 系列 (V4.1, V4-Pro, V3.1/3.2, R1, R1-Distill)
    #    特征: reasoning_effort 数值化 (1-100) + thinking 默认 ON + tool_calling DSML
    # ======================================================================
    "deepseek": [
        {
            "name": "basic_default",
            "category": "basic",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What is 17*19? Return only the integer."}],
                "max_tokens": 4096,
            },
            "expect": {"http": 200, "content_nonempty": True, "reasoning_nonempty": True},
            "desc": "默认 (thinking ON, 数值化 effort 默认中档)",
        },
        {
            "name": "think_low_numeric",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What is 17*19?"}],
                "max_tokens": 4096,
                "chat_template_kwargs": {"thinking": True, "reasoning_effort": 25},
            },
            "expect": {"http": 200, "content_nonempty": True, "reasoning_nonempty": True},
            "desc": "思考档位 low(25) — chat_template_kwargs.reasoning_effort 整数预算",
        },
        {
            "name": "think_max_numeric",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What is 17*19? Return only the integer."}],
                "max_tokens": 4096,
                "chat_template_kwargs": {"thinking": True, "reasoning_effort": 100},
            },
            "expect": {"http": 200, "content_nonempty": True, "reasoning_nonempty": True},
            "desc": "思考档位 max(100)",
        },
        {
            "name": "non_think",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What is 17*19? Return only the integer."}],
                "max_tokens": 512,
                "chat_template_kwargs": {"thinking": False},
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "Non-think — thinking=false",
        },
        {
            "name": "tool_calling_weather",
            "category": "tool",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What's the weather in Beijing?"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the current weather in a city.",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                    },
                }],
                "max_tokens": 2048,
            },
            "expect": {"http": 200, "tool_calls_present": True, "finish_reason_in": ["tool_calls"]},
            "desc": "Tool calling (DSML 标签)",
            "skip_reason": "需要 --enable-auto-tool-choice --tool-call-parser deepseek_v31/v41",
        },
        {
            "name": "models_endpoint",
            "category": "basic",
            "path": "/v1/models",
            "method": "GET",
            "expect": {"http": 200},
            "desc": "GET /v1/models",
        },
    ],

    # ======================================================================
    # 3. Qwen 系列 (Qwen3.5/3.6/3.8/3/4/Coder/2.5) — 最庞大的发版系列
    #    特征: enable_thinking (非 thinking 模型) / reasoning_effort (thinking 模型)
    # ======================================================================
    "qwen": [
        {
            "name": "basic_chat_default",
            "category": "basic",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Explain tensor parallelism briefly."}],
                "max_completion_tokens": 256,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "基础对话 (默认配置)",
        },
        {
            "name": "think_on",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What is 15% of 240? Solve step by step."}],
                "max_completion_tokens": 1024,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "enable_thinking=true",
        },
        {
            "name": "think_off",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Explain tensor parallelism briefly."}],
                "temperature": 0,
                "max_completion_tokens": 256,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "enable_thinking=false (贪心采样)",
        },
        {
            "name": "sampling_two_modes",
            "category": "basic",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Give me three primes above 100."}],
                "temperature": 1.0,
                "top_p": 0.95,
                "max_completion_tokens": 512,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "官方推荐采样 (thinking 模式: temp=1.0 top_p=0.95)",
        },
        {
            "name": "sglang_top_level_effort",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "backends": ["sglang"],
            "json": {
                "messages": [{"role": "user", "content": "What is 15% of 240?"}],
                "reasoning_effort": "high",
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "presence_penalty": 0.0,
                "max_tokens": 2048,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "SGLang 顶层 reasoning_effort + top_k 扩展参数 (Qwen4 官方用例)",
        },
        {
            "name": "sglang_conflict_thinking_off_vs_effort",
            "category": "negative",
            "path": "/v1/chat/completions",
            "backends": ["sglang"],
            "model_match": "qwen[-_]?4|qwen4",
            "json": {
                "messages": [{"role": "user", "content": "Hi"}],
                "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "high"},
            },
            # Qwen4 官方明确：enable_thinking=false 与 reasoning_effort=high 矛盾 → 报错拒绝
            "expect": {"http_in": [400, 422, 500]},
            "desc": "负向: Qwen4 enable_thinking=false + reasoning_effort=high 应报错 (仅 SGLang + Qwen4)",
        },
        {
            "name": "tool_calling_basic",
            "category": "tool",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What's the weather in Beijing?"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the current weather for a city.",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                    },
                }],
                "tool_choice": "auto",
                "max_completion_tokens": 1024,
            },
            "expect": {"http": 200, "tool_calls_present": True, "finish_reason_in": ["tool_calls", "stop"]},
            "desc": "Tool calling — hermes parser (Qwen3 系列)",
            "skip_reason": "需要 --enable-auto-tool-choice --tool-call-parser hermes",
        },
        {
            "name": "multimodal_image",
            "category": "multimodal",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "__MEDIA_IMAGE__"}},
                        {"type": "text", "text": "Describe the image briefly."},
                    ],
                }],
                "max_completion_tokens": 256,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "多模态-图片输入（VL/Omni 模型）",
            "requires_modality": "image",
        },
        {
            "name": "multimodal_video",
            "category": "multimodal",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": "__MEDIA_VIDEO__"}},
                        {"type": "text", "text": "Describe the video in one sentence."},
                    ],
                }],
                "max_completion_tokens": 512,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "多模态-视频输入（VL/Omni 模型）",
            "requires_modality": "video",
        },
        {
            "name": "multimodal_audio",
            "category": "multimodal",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "audio_url", "audio_url": {"url": "__MEDIA_AUDIO__"}},
                        {"type": "text", "text": "转写这段音频，或描述你听到的内容。"},
                    ],
                }],
                "max_completion_tokens": 512,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "多模态-音频输入（Omni/ASR 模型）",
            "requires_modality": "audio",
        },
        {
            "name": "models_endpoint",
            "category": "basic",
            "path": "/v1/models",
            "method": "GET",
            "expect": {"http": 200},
            "desc": "GET /v1/models",
        },
    ],

    # ======================================================================
    # 3b. Qwen VL 系列 (Qwen3-VL, Qwen2.5-VL)
    # ======================================================================
    "qwen_vl": [
        {
            "name": "basic_chat",
            "category": "basic",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What is 15% of 240? Solve step by step."}],
                "max_completion_tokens": 1024,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "基础对话 (确认 thinking 机制)",
        },
        {
            "name": "multimodal_image",
            "category": "multimodal",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "__MEDIA_IMAGE__"}},
                        {"type": "text", "text": "Summarize this chart briefly."},
                    ],
                }],
                "max_completion_tokens": 512,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "多模态-图片输入",
            "requires_modality": "image",
        },
        {
            "name": "multimodal_video",
            "category": "multimodal",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": "__MEDIA_VIDEO__"}},
                        {"type": "text", "text": "Describe the video in one sentence."},
                    ],
                }],
                "max_completion_tokens": 512,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "多模态-视频输入",
            "requires_modality": "video",
        },
        {
            "name": "multimodal_audio",
            "category": "multimodal",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "audio_url", "audio_url": {"url": "__MEDIA_AUDIO__"}},
                        {"type": "text", "text": "转写这段音频，或描述你听到的内容。"},
                    ],
                }],
                "max_completion_tokens": 512,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "多模态-音频输入（Omni/ASR 类模型）",
            "requires_modality": "audio",
        },
        {
            "name": "think_off_greedy",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Explain tensor parallelism briefly."}],
                "temperature": 0,
                "max_completion_tokens": 256,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "enable_thinking=false 贪心采样",
        },
        {
            "name": "models_endpoint",
            "category": "basic",
            "path": "/v1/models",
            "method": "GET",
            "expect": {"http": 200},
            "desc": "GET /v1/models",
        },
    ],

    # ======================================================================
    # 3c. Qwen ASR
    # ======================================================================
    "qwen_asr": [
        {
            "name": "chat_audio_url",
            "category": "multimodal",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{
                    "role": "user",
                    "content": [{
                        "type": "audio_url",
                        "audio_url": {"url": "__MEDIA_AUDIO__"},
                    }],
                }],
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "多模态-音频输入 (需 vllm[audio])",
            "requires_modality": "audio",
        },
        {
            "name": "basic_chat_text",
            "category": "basic",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Say hello in Chinese."}],
                "max_completion_tokens": 64,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "纯文本基础对话 (确认服务健康)",
        },
        {
            "name": "models_endpoint",
            "category": "basic",
            "path": "/v1/models",
            "method": "GET",
            "expect": {"http": 200},
            "desc": "GET /v1/models",
        },
    ],

    # ======================================================================
    # 3d. Qwen Reranker
    # ======================================================================
    "qwen_reranker": [
        {
            "name": "rerank_basic",
            "category": "endpoint",
            "path": "/v1/rerank",
            "json": {
                "model": "",  # 填充在运行时
                "query": "Which city is the capital of China?",
                "documents": ["Beijing is the capital of China.", "Shanghai is a large city in China."],
                "top_n": 2,
            },
            "expect": {"http": 200, "rerank_results_count": 2},
            "desc": "/v1/rerank 基础用例",
        },
        {
            "name": "models_endpoint",
            "category": "basic",
            "path": "/v1/models",
            "method": "GET",
            "expect": {"http": 200},
            "desc": "GET /v1/models",
        },
    ],

    # ======================================================================
    # 3e. Qwen Embedding
    # ======================================================================
    "qwen_embedding": [
        {
            "name": "embeddings_basic",
            "category": "endpoint",
            "path": "/v1/embeddings",
            "json": {
                "model": "",  # 填充在运行时
                "input": ["The capital of China is Beijing.", "Gravity is a force that attracts two bodies."],
            },
            "expect": {"http": 200, "embeddings_count": 2},
            "desc": "/v1/embeddings 基础用例",
        },
        {
            "name": "models_endpoint",
            "category": "basic",
            "path": "/v1/models",
            "method": "GET",
            "expect": {"http": 200},
            "desc": "GET /v1/models",
        },
    ],

    # ======================================================================
    # 4. Kimi (K2.5/K2.6/K2.7-Code/K3)
    #    特征: reasoning_effort low/high/max (K3 恒思考)
    # ======================================================================
    "kimi": [
        {
            "name": "basic_chat",
            "category": "basic",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Hello!"}],
                "max_tokens": 256,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "基础对话",
        },
        {
            "name": "think_high",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What is 15% of 240?"}],
                "reasoning_effort": "high",
                "max_tokens": 1024,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "reasoning_effort=high",
        },
        {
            "name": "think_low",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What is 15% of 240?"}],
                "reasoning_effort": "low",
                "max_tokens": 512,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "reasoning_effort=low",
        },
        {
            "name": "models_endpoint",
            "category": "basic",
            "path": "/v1/models",
            "method": "GET",
            "expect": {"http": 200},
            "desc": "GET /v1/models",
        },
    ],

    # ======================================================================
    # 5. MiniMax (M2.5/M2.7/M3/M3.1-Flash/H3)
    #    特征: thinking_mode 三档 (enabled/disabled/adaptive) + reasoning_effort 五档 + H3 生图
    # ======================================================================
    "minimax": [
        {
            "name": "think_adaptive_default",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Prove there are infinitely many primes."}],
                "temperature": 1.0,
                "top_p": 0.95,
                "max_tokens": 2048,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "默认 thinking_mode=adaptive",
        },
        {
            "name": "think_enabled",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Prove there are infinitely many primes."}],
                "max_tokens": 2048,
                "chat_template_kwargs": {"thinking_mode": "enabled"},
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "thinking_mode=enabled",
        },
        {
            "name": "think_disabled",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Give me a one-line summary of relativity."}],
                "max_tokens": 256,
                "chat_template_kwargs": {"thinking_mode": "disabled"},
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "thinking_mode=disabled",
        },
        {
            "name": "models_endpoint",
            "category": "basic",
            "path": "/v1/models",
            "method": "GET",
            "expect": {"http": 200},
            "desc": "GET /v1/models",
        },
    ],

    # ======================================================================
    # 6. MiMo (V2-Flash/V2.5/V2.6, 小米)
    # ======================================================================
    "mimo": [
        {
            "name": "basic_chat",
            "category": "basic",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Hello MiMo!"}],
                "temperature": 1.0,
                "top_p": 0.95,
                "max_tokens": 512,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "基础对话 (checkpoint 默认采样)",
        },
        {
            "name": "think_on",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Solve step by step: What is 15% of 240?"}],
                "temperature": 1.0,
                "top_p": 0.95,
                "max_tokens": 2048,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "enable_thinking=true",
        },
        {
            "name": "think_off",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Give me a one-line summary of relativity."}],
                "temperature": 1.0,
                "top_p": 0.95,
                "max_tokens": 256,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "enable_thinking=false",
        },
        {
            "name": "models_endpoint",
            "category": "basic",
            "path": "/v1/models",
            "method": "GET",
            "expect": {"http": 200},
            "desc": "GET /v1/models",
        },
    ],

    # ======================================================================
    # 7. 腾讯 Hunyuan Hy4/Hy3
    #    Hy4: reasoning_effort high(默认)/no_think
    #    Hy3: reasoning_effort high/low/no_think (high=thinking, no_think=默认 即时)
    # ======================================================================
    "hy": [
        {
            "name": "basic_chat_default",
            "category": "basic",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What is 17 multiplied by 23?"}],
                "temperature": 0.9,
                "top_p": 1.0,
                "max_tokens": 512,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "基础对话 (默认 thinking=on, Hy4 默认档)",
        },
        {
            "name": "no_think",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What is 17 multiplied by 23?"}],
                "temperature": 0.9,
                "top_p": 1.0,
                "max_tokens": 256,
                "chat_template_kwargs": {"reasoning_effort": "no_think"},
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "reasoning_effort=no_think (直接回答)",
        },
        {
            "name": "skip_think_high",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What is 17 multiplied by 23? Solve step by step."}],
                "temperature": 0.9,
                "top_p": 1.0,
                "max_tokens": 2048,
                "chat_template_kwargs": {"reasoning_effort": "high"},
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "reasoning_effort=high (Hy3 默认档, Hy4 显式指定)",
            # SGLang 下 reasoning_effort 是请求顶层字段，不是 chat_template_kwargs
            "sglang_override": {
                "chat_template_kwargs": None,
                "reasoning_effort": "high",
            },
        },
        {
            "name": "sglang_reject_effort_max",
            "category": "negative",
            "path": "/v1/chat/completions",
            "backends": ["sglang"],
            "model_match": r"hy[-_]?3\b",
            "json": {
                "messages": [{"role": "user", "content": "Hi"}],
                "reasoning_effort": "max",
            },
            # Hy3 不支持 max 档，SGLang 应直接拒绝（4xx）
            "expect": {"http_in": [400, 422, 500]},
            "desc": "负向: Hy3 拒绝 reasoning_effort=max (仅 SGLang)",
        },
        {
            "name": "models_endpoint",
            "category": "basic",
            "path": "/v1/models",
            "method": "GET",
            "expect": {"http": 200},
            "desc": "GET /v1/models",
        },
    ],

    # ======================================================================
    # 8. Gemma 4 (Google)
    # ======================================================================
    "gemma": [
        {
            "name": "basic_chat",
            "category": "basic",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Write a poem about the ocean."}],
                "max_tokens": 512,
                "temperature": 0.7,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "基础对话",
        },
        {
            "name": "think_on",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What is 15% of 240? Solve step by step."}],
                "max_tokens": 2048,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "enable_thinking=true",
        },
        {
            "name": "models_endpoint",
            "category": "basic",
            "path": "/v1/models",
            "method": "GET",
            "expect": {"http": 200},
            "desc": "GET /v1/models",
        },
    ],

    # ======================================================================
    # 9. StepFun Step-5-Preview
    # ======================================================================
    "step": [
        {
            "name": "basic_chat",
            "category": "basic",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Hello!"}],
                "max_tokens": 4096,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "基础对话",
        },
        {
            "name": "think_low",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What is 15% of 240?"}],
                "max_tokens": 1024,
                "reasoning_effort": "low",
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "reasoning_effort=low",
        },
        {
            "name": "think_high",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "What is 15% of 240? Solve step by step."}],
                "max_tokens": 4096,
                "reasoning_effort": "high",
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "reasoning_effort=high",
        },
        {
            "name": "models_endpoint",
            "category": "basic",
            "path": "/v1/models",
            "method": "GET",
            "expect": {"http": 200},
            "desc": "GET /v1/models",
        },
    ],

    # ======================================================================
    # 10. Ling (inclusionAI)
    # ======================================================================
    "ling": [
        {
            "name": "basic_chat",
            "category": "basic",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Solve the problem step by step."}],
                "temperature": 0.0,
                "max_tokens": 4096,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "基础对话",
        },
        {
            "name": "think_on",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Solve the problem step by step."}],
                "temperature": 0.0,
                "max_tokens": 16384,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "enable_thinking=true",
        },
        {
            "name": "models_endpoint",
            "category": "basic",
            "path": "/v1/models",
            "method": "GET",
            "expect": {"http": 200},
            "desc": "GET /v1/models",
        },
    ],

    # ======================================================================
    # generic —— 所有无法识别系列的模型
    # ======================================================================
    "generic": [
        {
            "name": "basic_chat_greedy",
            "category": "basic",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Say hello in one word."}],
                "temperature": 0,
                "max_tokens": 32,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "基础对话 (贪心采样)",
        },
        {
            "name": "basic_chat_sample",
            "category": "basic",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "Say hello in one word."}],
                "temperature": 0.7,
                "max_tokens": 32,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "基础对话 (采样)",
        },
        {
            "name": "models_endpoint",
            "category": "basic",
            "path": "/v1/models",
            "method": "GET",
            "expect": {"http": 200},
            "desc": "GET /v1/models",
        },
    ],
}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def _curl(url: str, json_body: dict | None = None, method: str = "POST",
          timeout: int = 60, extra: str = "") -> tuple[int, str, float]:
    """用 requests 发 HTTP 请求（跨平台，Windows/Linux 都稳）。"""
    import requests as _r  # 懒导入，避免启动就报缺依赖
    t0 = time.time()
    try:
        resp = _r.request(
            method=method,
            url=url,
            json=json_body if method != "GET" else None,
            timeout=timeout,
            headers={"Content-Type": "application/json"} if method != "GET" else {},
        )
        latency = (time.time() - t0) * 1000
        return resp.status_code, resp.text, latency
    except _r.RequestException as e:
        latency = (time.time() - t0) * 1000
        return 0, f"requests error: {e}", latency


def detect_vision_capable(model_path: str | None) -> bool | None:
    """从模型 config.json 探测是否支持视觉输入。

    返回 True / False / None（无法判断）。
    """
    if not model_path:
        return None
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    # 显式视觉相关字段
    for key in ("vision_config", "image_token_id", "mm_vision_tower", "vision_tower"):
        if key in cfg:
            return True
    # architectures 里带 VL / Vision / Omni 的也算多模态
    archs = " ".join(cfg.get("architectures") or []).lower()
    if any(k in archs for k in ("vl", "vision", "omni", "multimodal")):
        return True
    # 有文本模型典型字段且明确无视觉 → 视为纯文本
    if cfg.get("model_type"):
        return False
    return None


def _judge(http_code: int, body: str, expect: dict) -> tuple[bool, list[str]]:
    """判定 case 是否通过，返回 (passed, reasons)"""
    reasons: list[str] = []
    passed = True

    # 负向用例：期望 4xx 拒绝（如 SGLang Hy3 拒绝 reasoning_effort=max）
    if expect.get("http_in"):
        allowed = expect["http_in"]
        if http_code not in allowed:
            passed = False
            reasons.append(f"HTTP {http_code} (期望 {allowed} 之一)")
        return passed, reasons

    expected_http = expect.get("http", 200)
    if http_code != expected_http:
        passed = False
        reasons.append(f"HTTP {http_code} (期望 {expected_http})")

    # 解析 body（尽量宽容）
    try:
        data = json.loads(body) if body else {}
    except json.JSONDecodeError:
        data = {}
        if expect.get("content_nonempty") or expect.get("tool_calls_present") or expect.get("reasoning_nonempty"):
            passed = False
            reasons.append(f"body 非 JSON: {body[:200]}")
        return passed, reasons

    # 判定规则
    msg = (data.get("choices") or [{}])[0].get("message", {})

    if expect.get("content_nonempty"):
        content = msg.get("content", "")
        if not content or not isinstance(content, str) or len(content.strip()) == 0:
            # 多模态响应可能 content 是 list
            if not (isinstance(content, list) and len(content) > 0):
                passed = False
                reasons.append(f"content 为空")

    if expect.get("reasoning_nonempty"):
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        if not reasoning or not isinstance(reasoning, str) or len(reasoning.strip()) == 0:
            passed = False
            reasons.append(f"reasoning_content 为空")

    if expect.get("tool_calls_present"):
        tool_calls = msg.get("tool_calls")
        if not tool_calls or len(tool_calls) == 0:
            passed = False
            reasons.append(f"tool_calls 为空")

    finish_reason = (data.get("choices") or [{}])[0].get("finish_reason")
    if expect.get("finish_reason_in") and finish_reason not in expect["finish_reason_in"]:
        passed = False
        reasons.append(f"finish_reason={finish_reason} (期望 {expect['finish_reason_in']})")

    if expect.get("rerank_results_count"):
        results = data.get("results", [])
        if len(results) != expect["rerank_results_count"]:
            passed = False
            reasons.append(f"rerank results={len(results)} (期望 {expect['rerank_results_count']})")

    if expect.get("embeddings_count"):
        embeds = data.get("data", [])
        if len(embeds) != expect["embeddings_count"]:
            passed = False
            reasons.append(f"embeddings={len(embeds)} (期望 {expect['embeddings_count']})")

    return passed, reasons


def run_series(series: str, served_model: str, base_url: str,
               timeout: int, only: str, report_dir: Path, backend: str = "vllm",
               vision_capable: bool | None = None,
               modalities: dict[str, bool | None] | None = None,
               media: dict[str, str | None] | None = None) -> dict:
    cases = CASES_BY_SERIES.get(series, CASES_BY_SERIES["generic"])
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    mods = modalities or {"image": vision_capable, "video": vision_capable, "audio": vision_capable}
    media = dict(media if media is not None else MEDIA_OFFICIAL)
    results = []
    for i, case in enumerate(cases):
        cat = case.get("category", "basic")
        # 后端过滤：case 可声明 backends 限定只在某些后端跑
        if case.get("backends") and backend not in case["backends"]:
            continue
        if only == "basic" and cat in ("endpoint",):
            continue  # 只跑 basic 时跳过专项端点
        if only == "endpoints" and cat != "endpoint":
            continue  # 只跑端点

        name = case["name"]
        method = case.get("method", "POST")
        path = case["path"]

        # 模态用例：先看模型是否支持该模态，再看素材是否齐备，任一不满足则 SKIP
        req_mod = case.get("requires_modality")
        if not req_mod and cat == "multimodal":
            req_mod = "image"  # 兼容老写法
        if req_mod:
            capable = mods.get(req_mod)
            if capable is False:
                reason = f"模型不支持 {req_mod} 模态（config.json 未声明）"
                results.append({"name": name, "category": cat, "status": "SKIP", "reason": reason})
                print(f"  [{i+1}/{len(cases)}] SKIP  {name}  ({reason})")
                continue
            if capable is None:
                reason = f"无法判定 {req_mod} 支持情况（未提供 --model-path）"
                results.append({"name": name, "category": cat, "status": "SKIP", "reason": reason})
                print(f"  [{i+1}/{len(cases)}] SKIP  {name}  ({reason})")
                continue
            if media.get(req_mod) is None:
                hint = {"image": "test.png", "video": "test.mp4", "audio": "test.wav"}.get(req_mod, "test.*")
                reason = f"缺少 {req_mod} 测试素材，请用 --media-dir 提供 {hint}"
                results.append({"name": name, "category": cat, "status": "SKIP", "reason": reason})
                print(f"  [{i+1}/{len(cases)}] SKIP  {name}  ({reason})")
                continue

        # 模型限定：某些用例是特定模型（如 Qwen4 / Hy3）的专属行为，
        # 套到其它模型上会产生误报，不匹配就 SKIP
        mm = case.get("model_match")
        if mm and not re.search(mm, served_model, re.IGNORECASE):
            reason = f"仅适用于模型 /{mm}/，当前 {served_model}"
            results.append({"name": name, "category": cat, "status": "SKIP", "reason": reason})
            print(f"  [{i+1}/{len(cases)}] SKIP  {name}  ({reason})")
            continue

        # URL 归一化：base_url 可能带 /v1（如 http://host:8000/v1），
        # 而 path 也已含 /v1/...，必须去掉重复的 /v1 前缀
        _root = base_url.rstrip("/")
        if _root.endswith("/v1"):
            _root = _root[: -len("/v1")]
        url = _root + path

        # 填充 model 名到 JSON (rerank/embedding 专项端点需要)
        body_json = json.loads(json.dumps(case.get("json") or {}))  # 深拷贝，避免污染 case 定义
        # 多模态占位符 -> 实际素材 URL / data URL
        body_json, missing = _resolve_media(body_json, media, set())
        if missing:
            reason = f"缺少 {sorted(missing)} 测试素材"
            results.append({"name": name, "category": cat, "status": "SKIP", "reason": reason})
            print(f"  [{i+1}/{len(cases)}] SKIP  {name}  ({reason})")
            continue
        # SGLang 后端覆盖：某些参数在 SGLang 下是请求顶层字段
        if backend == "sglang" and case.get("sglang_override"):
            for k, v in case["sglang_override"].items():
                if v is None:
                    body_json.pop(k, None)      # None 表示删除该字段
                else:
                    body_json[k] = v
        if "model" in body_json and body_json["model"] == "":
            body_json["model"] = served_model
        # chat/completions 端点显式加 model 字段（OpenAI 兼容端点需要）
        if path == "/v1/chat/completions" and method == "POST":
            body_json["model"] = served_model

        expect = case.get("expect", {"http": 200})

        skip_reason = case.get("skip_reason")
        if skip_reason:
            results.append({"name": name, "category": cat, "status": "SKIP", "reason": skip_reason})
            print(f"  [{i+1}/{len(cases)}] SKIP  {name}  ({skip_reason})")
            continue

        # 执行
        t0 = time.time()
        http_code, body, latency = _curl(url, body_json, method, timeout)
        total_ms = (time.time() - t0) * 1000 + latency
        passed, reasons = _judge(http_code, body, expect)

        # 落盘原始响应
        raw_file = report_dir / f"{i+1:02d}_{name}.raw"
        raw_file.write_text(f"# HTTP {http_code} ({total_ms:.0f}ms)\n{body}", encoding="utf-8")

        status = "PASS" if passed else "FAIL"
        results.append({
            "name": name,
            "category": cat,
            "status": status,
            "http": http_code,
            "latency_ms": round(total_ms, 0),
            "reasons": reasons,
            "raw_file": str(raw_file),
        })
        mark = "🟢" if passed else "🔴"
        reason_str = f" — {'; '.join(reasons)}" if reasons else ""
        print(f"  [{i+1}/{len(cases)}] {mark} {status} {name}  HTTP={http_code}  ms={total_ms:.0f}{reason_str}")

    return {
        "series": series,
        "backend": backend,
        "served_model": served_model,
        "base_url": base_url,
        "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "summary": {
            "total": len(results),
            "pass": sum(1 for r in results if r["status"] == "PASS"),
            "fail": sum(1 for r in results if r["status"] == "FAIL"),
            "skip": sum(1 for r in results if r["status"] == "SKIP"),
        },
        "results": results,
    }


MODEL_ROOT_CANDIDATES = [
    "/models", "/model",
    "/data/opendas/DL_DATA/llm-models",
    "./models", "models", ".",
]


def fetch_served_model(base_url: str, timeout: int = 15) -> dict | None:
    """查询 /v1/models，返回第一个模型的 {id, root, max_model_len}。

    服务自报的模型名和路径比手工指定更可靠，优先使用。
    """
    root_url = base_url.rstrip("/")
    if root_url.endswith("/v1"):
        root_url = root_url[: -len("/v1")]
    url = root_url + "/v1/models"
    code, body, _ = _curl(url, None, "GET", timeout)
    if code != 200 or not body:
        return None
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return None
    items = data.get("data") or []
    if not items:
        return None
    m = items[0]
    return {
        "id": m.get("id"),
        "root": m.get("root"),
        "max_model_len": m.get("max_model_len"),
    }


def locate_model_dir(model_path: str | None) -> str | None:
    """确认 model_path 可读（含 config.json）；不可读时按 basename 在常见根目录下查找。"""
    if not model_path:
        return None
    p = Path(model_path)
    if (p / "config.json").is_file():
        return str(p)
    name = p.name
    for root in MODEL_ROOT_CANDIDATES:
        cand = Path(root) / name
        if (cand / "config.json").is_file():
            print(f"[INFO] 模型路径不可读，改用 {cand}")
            return str(cand)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="",
                    help="不给则从服务自报的模型名自动识别")
    ap.add_argument("--served-model", default="",
                    help="不给则从服务 /v1/models 自动获取")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--only", choices=["all", "basic", "endpoints"], default="all")
    ap.add_argument("--report-dir", required=True)
    ap.add_argument("--curl-extra", default="")
    ap.add_argument("--cases-dir", default="")
    ap.add_argument("--backend", choices=["vllm", "sglang"], default="vllm",
                    help="推理后端；决定 SGLang 专有用例与参数形态（reasoning_effort 顶层等）")
    ap.add_argument("--model-path", default="",
                    help="本地模型目录；不给则用服务 /v1/models 的 root 字段")
    ap.add_argument("--media-mode", choices=["official", "offline", "dir"], default="official",
                    help="多模态素材来源：official=官方文档示例URL(默认) / offline=内嵌base64 / dir=本地文件")
    ap.add_argument("--media-dir", default="",
                    help="--media-mode dir 时读取 test.png/test.mp4/test.wav 的目录")
    ap.add_argument("--vision", choices=["auto", "yes", "no"], default="auto",
                    help="图片/视频能力：auto=从 config.json 探测，yes/no=强制")
    ap.add_argument("--audio", choices=["auto", "yes", "no"], default="auto",
                    help="音频能力：auto=从 config.json 探测，yes/no=强制")
    args = ap.parse_args()

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    # ---- 模型身份以服务自报为准（/v1/models），命令行仅作兜底 ----
    server_info = fetch_served_model(args.base_url, args.timeout)
    if server_info is None:
        print(f"[ERROR] 无法访问 {args.base_url}/v1/models，服务未就绪", file=sys.stderr)
        sys.exit(2)

    server_id = server_info.get("id") or ""
    server_root = server_info.get("root") or ""

    served_model = args.served_model or server_id
    if args.served_model and server_id and args.served_model != server_id:
        print(f"[WARN] --served-model={args.served_model} 与服务自报 {server_id} 不一致，以服务为准",
              file=sys.stderr)
        served_model = server_id

    # 模型路径：优先服务 root，其次命令行；都不可读则按 basename 搜常见根目录
    model_path = locate_model_dir(server_root) or locate_model_dir(args.model_path or None)
    if model_path is None:
        tried = server_root or args.model_path or "(空)"
        print(f"[WARN] 无法读取模型 config.json（尝试: {tried}），"
              f"将跳过模态能力探测，多模态用例记为 SKIP", file=sys.stderr)

    # ---- 系列识别：优先用服务自报模型名/root，命令行 --series 仅作强制覆盖 ----
    if args.series:
        series = args.series
        if series not in CASES_BY_SERIES:
            print(f"[WARN] 未知 series={series}, 回退到 generic", file=sys.stderr)
            series = "generic"
    else:
        import identify_model as _ident
        ident_src = server_id or server_root
        series = _ident.identify(ident_src)["series"]
        if series == "generic" and server_root:
            series = _ident.identify(server_root)["series"]

    modalities = detect_modalities(model_path)
    if args.vision == "yes":
        modalities["image"] = True
        modalities["video"] = True
    elif args.vision == "no":
        modalities["image"] = False
        modalities["video"] = False
    if args.audio == "yes":
        modalities["audio"] = True
    elif args.audio == "no":
        modalities["audio"] = False

    media = resolve_media(args.media_mode, args.media_dir or None)

    print(f"\n🚀 开始跑 official cookbook cases")
    print(f"   backend    = {args.backend}")
    print(f"   series     = {series}  (来源: {'--series' if args.series else '服务自报'})")
    print(f"   model      = {served_model}")
    print(f"   model-path = {model_path or '(不可读，跳过模态探测)'}")
    print(f"   modalities = image={modalities['image']} video={modalities['video']} audio={modalities['audio']}")
    print(f"   media-mode = {args.media_mode} (image={'有' if media['image'] else '无'} "
          f"video={'有' if media['video'] else '无'} audio={'有' if media['audio'] else '无'})")
    print(f"   url        = {args.base_url}")
    print(f"   timeout    = {args.timeout}s")
    print(f"   only       = {args.only}")
    print(f"   report_dir = {report_dir}")
    print()

    report = run_series(
        series=series,
        served_model=served_model,
        base_url=args.base_url,
        timeout=args.timeout,
        only=args.only,
        report_dir=report_dir,
        backend=args.backend,
        modalities=modalities,
        media=media,
    )

    # 写 JSON 报告
    (report_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 退出码: 有 FAIL 就 1
    fail = report["summary"]["fail"]
    if fail > 0:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
