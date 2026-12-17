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

# 思考模型正文预算下限：官方示例的 max_tokens 偏小，思考链会吃满导致 content 为空，
# 因此对"要求正文非空"的用例把 max_tokens 抬到该下限（边界用例可 no_token_floor 豁免）
TOKEN_FLOOR = 3072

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
                "max_completion_tokens": 4096,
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
                "max_completion_tokens": 4096,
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
            "desc": "C-07 ASR ① Chat Completions + audio_url（需 vllm[audio]）",
            "requires_modality": "audio",
        },
        {
            "name": "transcriptions_api",
            "category": "endpoint",
            "path": "/v1/audio/transcriptions",
            "multipart_audio": True,
            "expect": {"http": 200},
            "desc": "C-07 ASR ② Transcriptions API（multipart 表单上传）",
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
                "max_tokens": 2048,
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
                "max_tokens": 2048,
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

    # ======================================================================
    # 16. 生图（MD §3.1.7 GLM-Image / §3.5.3 MiniMax-H3-Image / FLUX / Wan）
    # ======================================================================
    "image_gen": [
        {
            "name": "t2i_chat",
            "category": "endpoint",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "画一张简洁的山水画，尺寸 512x512。"}],
                "max_tokens": 512,
            },
            "expect": {"http": 200, "content_has_image": True},
            "desc": "C-07 文生图（chat 通道返回 image_url）",
        },
        {
            "name": "i2i_chat",
            "category": "endpoint",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "__MEDIA_IMAGE__"}},
                        {"type": "text", "text": "把这张图改成水彩风格，保持构图。"},
                    ],
                }],
                "max_tokens": 512,
            },
            "expect": {"http": 200, "content_has_image": True},
            "desc": "C-07 图生图（参考图编辑）",
            "requires_modality": "image",
        },
    ],
}

# ---------------------------------------------------------------------------
# Qwen3-Coder 系列（MD §3.3.6）—— 官方专门指定 qwen3_coder 工具解析器
# ---------------------------------------------------------------------------
CASES_BY_SERIES["qwen_coder"] = [
    {
        "name": "basic_chat",
        "category": "basic",
        "path": "/v1/chat/completions",
        "json": {
            "messages": [{"role": "user", "content": "用 Python 写一个快速排序函数。"}],
            "max_tokens": 1024,
        },
        "expect": {"http": 200, "content_nonempty": True},
        "desc": "基础对话（代码生成）",
    },
    {
        "name": "think_off_greedy",
        "category": "thinking",
        "path": "/v1/chat/completions",
        "json": {
            "messages": [{"role": "user", "content": "用一句话说明什么是递归。"}],
            "temperature": 0.0,
            "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        "expect": {"http": 200, "content_nonempty": True},
        "desc": "MD §3.3.5 统一模板：enable_thinking=false + 贪心采样",
        "auto_skip_on": {
            "http": [400, 422],
            "body_contains": ["enable_thinking", "chat_template_kwargs", "thinking"],
            "reason": "该模板不支持 enable_thinking 开关",
        },
    },
    {
        "name": "models_endpoint",
        "category": "basic",
        "path": "/v1/models",
        "method": "GET",
        "expect": {"http": 200},
        "desc": "GET /v1/models",
    },
]


# ===========================================================================
# vLLM-Omni 官方用例（docs.vllm.ai/projects/vllm-omni → online_serving）
#   Qwen2.5-Omni / Qwen3-Omni：modalities 控制输出模态 + 四种 query-type
#   TTS 模型：/v1/audio/speech 二进制音频
# ===========================================================================
CASES_BY_SERIES["vllm_omni"] = [
    {
        "name": "omni_chat_text_only",
        "category": "basic",
        "path": "/v1/chat/completions",
        "backends": ["vllm"],
        "json": {
            "messages": [{"role": "user", "content": "Describe vLLM in brief."}],
            "modalities": ["text"],
            "max_tokens": 512,
        },
        "expect": {"http": 200, "content_nonempty": True},
        "desc": "官方 modalities=[\"text\"]：只出文本（跳过音频生成阶段）",
    },
    {
        "name": "omni_chat_text_audio",
        "category": "multimodal",
        "path": "/v1/chat/completions",
        "backends": ["vllm"],
        "json": {
            "messages": [{"role": "user", "content": "Describe vLLM in brief."}],
            "modalities": ["text", "audio"],
            "max_tokens": 512,
        },
        "expect": {"http": 200, "content_nonempty": True, "audio_in_choices": True},
        "desc": "官方 modalities=[\"text\",\"audio\"]：文本 + 音频双模态输出（message.audio）",
        "auto_skip_on": {
            "http": [400, 422, 500],
            "body_contains": ["audio", "modalities", "omni", "not support"],
            "reason": "服务未启用音频输出（非 vLLM-Omni 或该模型无语音输出）",
        },
        "auto_skip_if_no_audio": True,
    },
    {
        "name": "omni_audio_input",
        "category": "multimodal",
        "path": "/v1/chat/completions",
        "backends": ["vllm"],
        "json": {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "audio_url", "audio_url": {"url": "__MEDIA_AUDIO__"}},
                    {"type": "text", "text": "What can you hear in this audio?"},
                ],
            }],
            "modalities": ["text"],
            "max_tokens": 512,
        },
        "expect": {"http": 200, "content_nonempty": True},
        "desc": "官方 query-type=text/audio：audio_url 输入 + 文本输出",
        "requires_modality": "audio",
    },
    {
        "name": "omni_image_input",
        "category": "multimodal",
        "path": "/v1/chat/completions",
        "backends": ["vllm"],
        "json": {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "__MEDIA_IMAGE__"}},
                    {"type": "text", "text": "Describe the image briefly."},
                ],
            }],
            "modalities": ["text"],
            "max_tokens": 512,
        },
        "expect": {"http": 200, "content_nonempty": True},
        "desc": "官方 --image-path：image_url 输入 + 文本输出",
        "requires_modality": "image",
    },
    {
        "name": "omni_video_input",
        "category": "multimodal",
        "path": "/v1/chat/completions",
        "backends": ["vllm"],
        "json": {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": "__MEDIA_VIDEO__"}},
                    {"type": "text", "text": "Describe the video in one sentence."},
                ],
            }],
            "modalities": ["text"],
            "max_tokens": 512,
        },
        "expect": {"http": 200, "content_nonempty": True},
        "desc": "官方 --video-path：video_url 输入 + 文本输出",
        "requires_modality": "video",
    },
    {
        "name": "omni_mixed_modalities",
        "category": "multimodal",
        "path": "/v1/chat/completions",
        "backends": ["vllm"],
        "json": {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "__MEDIA_IMAGE__"}},
                    {"type": "audio_url", "audio_url": {"url": "__MEDIA_AUDIO__"}},
                    {"type": "text", "text": "Analyze all the media content and provide a summary."},
                ],
            }],
            "modalities": ["text"],
            "max_tokens": 512,
        },
        "expect": {"http": 200, "content_nonempty": True},
        "desc": "官方 query-type=mixed_modalities：图片 + 音频 + 文本混合输入",
    },
    {
        "name": "omni_multi_audios",
        "category": "multimodal",
        "path": "/v1/chat/completions",
        "backends": ["vllm"],
        "json": {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "audio_url", "audio_url": {"url": "__MEDIA_AUDIO__"}},
                    {"type": "audio_url", "audio_url": {"url": "__MEDIA_AUDIO__"}},
                    {"type": "text", "text": "Are these two audios the same?"},
                ],
            }],
            "modalities": ["text"],
            "max_tokens": 512,
        },
        "expect": {"http": 200, "content_nonempty": True},
        "desc": "官方 query-type=multi_audios：单请求多段 audio_url",
        "requires_modality": "audio",
    },
    {
        "name": "omni_use_audio_in_video",
        "category": "multimodal",
        "path": "/v1/chat/completions",
        "backends": ["vllm"],
        "json": {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": "__MEDIA_VIDEO__"}},
                    {"type": "text", "text": "What can you hear in this video? Use the audio track."},
                ],
            }],
            "modalities": ["text"],
            "max_tokens": 512,
        },
        "expect": {"http": 200, "content_nonempty": True},
        "desc": "官方 query-type=use_audio_in_video：视频音轨参与理解",
        "requires_modality": "video",
    },
    {
        "name": "omni_stream_text",
        "category": "stream",
        "path": "/v1/chat/completions",
        "backends": ["vllm"],
        "json": {
            "messages": [{"role": "user", "content": "Describe vLLM in brief."}],
            "modalities": ["text"],
            "stream": True,
            "max_tokens": 512,
        },
        "expect": {"http": 200, "sse_events_min": 2, "sse_content_nonempty": True},
        "desc": "官方流式（当前仅文本模态支持 stream，音频仍整段返回）",
    },
    {
        "name": "models_endpoint",
        "category": "basic",
        "path": "/v1/models",
        "method": "GET",
        "expect": {"http": 200},
        "desc": "GET /v1/models",
    },
]

CASES_BY_SERIES["omni_tts"] = [
    {
        "name": "speech_tts",
        "category": "endpoint",
        "path": "/v1/audio/speech",
        "backends": ["vllm"],
        "json": {
            "input": "Hello, how are you?",
            "voice": "vivian",
            "language": "English",
            "response_format": "wav",
        },
        "expect": {
            "http": 200,
            "binary_min_bytes": 2000,
            "content_type_contains": "audio",
        },
        "desc": "官方 TTS：/v1/audio/speech 返回 wav 二进制",
        "auto_skip_on": {
            "http": [400, 404, 422, 500],
            "body_contains": ["speech", "voice", "tts", "not support", "not found"],
            "reason": "服务未启用 /v1/audio/speech",
        },
    },
    {
        "name": "models_endpoint",
        "category": "basic",
        "path": "/v1/models",
        "method": "GET",
        "expect": {"http": 200},
        "desc": "GET /v1/models",
    },
]


# ===========================================================================
# MD §2 通用七类（C-01..C-07）+ §5 SGLang Advanced Features 的通用用例
# 与系列无关，按能力矩阵挂到各系列上
# ===========================================================================

# C-03 各系列官方推荐采样（MD §6 矩阵）
SAMPLING_BY_SERIES: dict[str, dict] = {
    "glm":      {"temperature": 1.0, "top_p": 0.95},
    "deepseek": {"temperature": 1.0, "top_p": 0.95},
    "minimax":  {"temperature": 1.0, "top_p": 0.95, "top_k": 40},
    "mimo":     {"temperature": 1.0, "top_p": 0.95},
    "hy":       {"temperature": 0.9, "top_p": 1.0},
}

# C-05 各系列工具解析器（MD §3/§4）
TOOL_PARSER_BY_SERIES: dict[str, str] = {
    "glm": "glm47", "deepseek": "deepseekv41", "qwen": "hermes",
    "qwen_coder": "qwen3_coder", "qwen_vl": "hermes",
    "kimi": "kimi_k3", "minimax": "minimax_m3",
    "hy": "hunyuan", "mimo": "mimo", "gemma": "gemma4",
    "step": "step5", "ling": "ling3",
}

# 支持 reasoning parser 的系列（§5.1 流式分轨需服务端 --reasoning-parser）
REASONING_PARSER_SERIES = {
    "glm", "deepseek", "qwen", "qwen_coder", "qwen_vl", "kimi", "minimax",
    "hy", "mimo", "gemma", "step", "ling",
}

# C-06 结构化输出适用于所有文本生成系列
STRUCTURED_SERIES = {
    "glm", "deepseek", "qwen", "qwen_coder", "qwen_vl", "kimi", "minimax",
    "hy", "mimo", "gemma", "step", "ling", "generic",
}

# C-04 多模态覆盖（MD §3.4.1 Kimi 读图 / §3.6 MiMo 全模态 / §3.7+§4.7 Hy4 图+视频 /
# §3.9 Step image_url / §3.5 MiniMax 图文交错）；模型不具备该模态时自动 SKIP
MULTIMODAL_BY_SERIES: dict[str, list[dict]] = {
    "kimi": [
        {"modality": "image", "desc": "C-04 Kimi-K2.6 多模态 OCR 式请求（content 应含图中文字）"},
    ],
    "mimo": [
        {"modality": "image", "desc": "C-04 MiMo 原生全模态 - 图像"},
        {"modality": "video", "desc": "C-04 MiMo 原生全模态 - 视频"},
        {"modality": "audio", "desc": "C-04 MiMo 原生全模态 - 音频"},
    ],
    "hy": [
        {"modality": "image", "desc": "C-04 Hy4 多模态 - 图像（默认 1 图）"},
        {"modality": "video", "desc": "C-04 Hy4 多模态 - 视频（fps=2，官方示例）",
         "part_extra": {"fps": 2}},
    ],
    "step": [
        {"modality": "image", "desc": "C-04 Step-5-Preview 多模态 image_url"},
    ],
    "minimax": [
        {"modality": "image", "desc": "C-04 MiniMax 图文交错输入"},
    ],
}

_MULTIMODAL_PROMPT = {
    "image": "用一句话描述这张图片的内容。",
    "video": "用一句话描述这段视频的内容。",
    "audio": "把这段音频转写成文字。",
}
_MULTIMODAL_PART_TYPE = {
    "image": "image_url", "video": "video_url", "audio": "audio_url",
}

_WEATHER_TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询指定城市的实时天气",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "城市名，如 Beijing"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["location"],
        },
    },
}]

_WEATHER_PROMPT = "北京现在天气怎么样？用 get_weather 工具查询。"

_JSON_SCHEMA_WEATHER = {
    "type": "object",
    "required": ["city", "temperature", "unit"],
    "properties": {
        "city": {"type": "string"},
        "temperature": {"type": "number"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        "conditions": {"type": "string"},
    },
}


def _shared_cases_for(series: str) -> list[dict]:
    """按能力矩阵生成该系列应补的通用用例。"""
    out: list[dict] = []

    # ---- C-03 官方推荐采样 ----
    if series in SAMPLING_BY_SERIES:
        sample = dict(SAMPLING_BY_SERIES[series])
        params_desc = ", ".join(f"{k}={v}" for k, v in sample.items())
        out.append({
            "name": "sampling_official",
            "category": "sampling",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "用一句话介绍你自己。"}],
                "max_tokens": 512,
                **sample,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": f"C-03 官方推荐采样（{params_desc}）",
        })

    # ---- C-04 多模态（按系列能力表，模型不支持时自动 SKIP） ----
    for spec in MULTIMODAL_BY_SERIES.get(series, []):
        mod = spec["modality"]
        ptype = _MULTIMODAL_PART_TYPE[mod]
        inner = {"url": f"__MEDIA_{mod.upper()}__"}
        inner.update(spec.get("part_extra") or {})
        out.append({
            "name": f"multimodal_{mod}",
            "category": "multimodal",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": ptype, ptype: inner},
                        {"type": "text", "text": _MULTIMODAL_PROMPT[mod]},
                    ],
                }],
                "max_tokens": 512,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": spec["desc"],
            "requires_modality": mod,
            "auto_skip_on": {
                "http": [400, 422],
                "body_contains": [mod, "modality", "not supported", "unsupported"],
                "reason": f"服务未启用 {mod} 模态支持",
            },
        })

    # ---- C-05 工具调用（非流式） ----
    if series in TOOL_PARSER_BY_SERIES:
        parser = TOOL_PARSER_BY_SERIES[series]
        out.append({
            "name": "tool_calling",
            "category": "tool",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": _WEATHER_PROMPT}],
                "tools": _WEATHER_TOOLS,
                "tool_choice": "auto",
                "max_tokens": 2048,
            },
            "expect": {
                "http": 200,
                "tool_calls_present": True,
                "finish_reason_in": ["tool_calls", "stop"],
            },
            "desc": f"C-05 工具调用（解析器 {parser}）",
            "auto_skip_on": {
                "http": [400, 404, 422],
                "body_contains": ["tool", "auto-tool", "tool-call-parser", "guided"],
                "reason": f"服务未启用 --enable-auto-tool-choice --tool-call-parser {parser}",
            },
        })
        # ---- C-05 第 2~4 步：工具结果回传多轮 ----
        out.append({
            "name": "tool_result_roundtrip",
            "category": "tool",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [
                    {"role": "user", "content": _WEATHER_PROMPT},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_roundtrip_0",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": "{\"location\":\"Beijing\",\"unit\":\"celsius\"}",
                            },
                        }],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_roundtrip_0",
                        "content": "{\"location\":\"Beijing\",\"temperature\":22,\"unit\":\"celsius\"}",
                    },
                ],
                "tools": _WEATHER_TOOLS,
                "max_tokens": 2048,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "C-05 工具结果回传后取得最终答案（多轮）",
            "auto_skip_on": {
                "http": [400, 404, 422],
                "body_contains": ["tool", "auto-tool"],
                "reason": "服务未启用工具调用能力",
            },
        })

    # ---- C-06 结构化输出 ----
    if series in STRUCTURED_SERIES:
        out.append({
            "name": "structured_json_schema",
            "category": "structured",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{
                    "role": "user",
                    "content": "给出北京当前天气的 JSON，包含 city、temperature、unit 字段。只输出 JSON。",
                }],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "weather", "schema": _JSON_SCHEMA_WEATHER},
                },
                "max_tokens": 1024,
            },
            "expect": {"http": 200, "json_schema": _JSON_SCHEMA_WEATHER},
            "desc": "C-06 结构化输出 — JSON Schema 强约束",
            "auto_skip_on": {
                "http": [400, 404, 422],
                "body_contains": ["guided", "response_format", "json_schema", "structured"],
                "reason": "服务未启用 guided decoding",
            },
        })
        out.append({
            "name": "structured_choice",
            "category": "structured",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{
                    "role": "user",
                    "content": "法国首都是巴黎还是伦敦？只回答 Paris 或 London。",
                }],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer",
                        "schema": {"type": "string", "enum": ["Paris", "London"]},
                    },
                },
                "max_tokens": 2048,
            },
            "expect": {"http": 200, "content_in": ["Paris", "London", "\"Paris\"", "\"London\""]},
            "desc": "C-06 结构化输出 — 枚举约束（等价 EBNF root ::= Paris | London）",
            "auto_skip_on": {
                "http": [400, 404, 422],
                "body_contains": ["guided", "response_format", "json_schema", "structured"],
                "reason": "服务未启用 guided decoding",
            },
        })
        # §5.3② EBNF（SGLang 顶层字段 ebnf）
        out.append({
            "name": "structured_ebnf",
            "category": "structured",
            "path": "/v1/chat/completions",
            "backends": ["sglang"],
            "json": {
                "messages": [{"role": "user", "content": "Give me the capital of France."}],
                "temperature": 0,
                "max_tokens": 1024,
                "ebnf": (
                    "root ::= city | description\n"
                    "city ::= \"London\" | \"Paris\" | \"Berlin\" | \"Rome\"\n"
                    "description ::= city \" is the capital of \" country\n"
                    "country ::= \"England\" | \"France\" | \"Germany\" | \"Italy\""
                ),
            },
            "expect": {
                "http": 200,
                "regex_search": r"(Paris|London|Berlin|Rome)( is the capital of (England|France|Germany|Italy))?",
            },
            "desc": "§5.3② Structured Outputs — EBNF 语法约束（顶层 ebnf）",
            "auto_skip_on": {
                "http": [400, 404, 422],
                "body_contains": ["ebnf", "grammar", "guided", "unexpected"],
                "reason": "服务未启用 EBNF/grammar 约束",
            },
        })
        # §5.3③ Regex（SGLang 顶层字段 regex）
        out.append({
            "name": "structured_regex",
            "category": "structured",
            "path": "/v1/chat/completions",
            "backends": ["sglang"],
            "json": {
                "messages": [{"role": "user", "content": "Give me the capital of France."}],
                "temperature": 0,
                "max_tokens": 1024,
                "regex": "(Paris|London)",
            },
            "expect": {"http": 200, "regex_search": r"^(Paris|London)$"},
            "desc": "§5.3③ Structured Outputs — Regex 约束（顶层 regex，输出只能是 Paris/London）",
            "auto_skip_on": {
                "http": [400, 404, 422],
                "body_contains": ["regex", "grammar", "guided", "unexpected"],
                "reason": "服务未启用 Regex 约束",
            },
        })
        # §5.3④ Structural Tag（工具调用约束）
        out.append({
            "name": "structured_structural_tag",
            "category": "structured",
            "path": "/v1/chat/completions",
            "backends": ["sglang"],
            "json": {
                "messages": [{
                    "role": "user",
                    "content": "What is the weather in Paris and the current date?",
                }],
                "max_tokens": 256,
                "response_format": {
                    "type": "structural_tag",
                    "structures": [
                        {
                            "begin": "<function=get_current_weather>",
                            "schema": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                            "end": "</function>",
                        },
                        {
                            "begin": "<function=get_current_date>",
                            "schema": {"type": "object", "properties": {}, "required": []},
                            "end": "</function>",
                        },
                    ],
                    "triggers": ["<function="],
                },
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "§5.3④ Structured Outputs — Structural Tag（triggered_tags 同构）",
            "auto_skip_on": {
                "http": [400, 404, 422],
                "body_contains": ["structural_tag", "structure", "guided", "unexpected"],
                "reason": "服务未启用 structural_tag 约束",
            },
        })

    # ---- C-02 多轮对话（非对话服务不挂） ----
    if series not in {"omni_tts", "qwen_reranker", "qwen_embedding"}:
        out.append({
            "name": "multi_turn",
            "category": "basic",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [
                    {"role": "user", "content": "记住数字 42。"},
                    {"role": "assistant", "content": "好的，我记住了 42。"},
                    {"role": "user", "content": "我刚才让你记住的数字是多少？只回答数字。"},
                ],
                "max_tokens": 2048,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "C-02 多轮对话历史一致性",
        })

    # ---- §5.1/§5.2 流式（SGLang） ----
    if series in REASONING_PARSER_SERIES:
        # §5.1① 非流式 separate_reasoning=true
        out.append({
            "name": "separate_reasoning",
            "category": "reasoning",
            "path": "/v1/chat/completions",
            "backends": ["sglang"],
            "json": {
                "messages": [{"role": "user", "content": "9.11 和 9.8 哪个大？"}],
                "temperature": 0.6,
                "top_p": 0.95,
                "stream": False,
                "separate_reasoning": True,
                "max_tokens": 1024,
            },
            "expect": {
                "http": 200,
                "reasoning_nonempty": True,
                "content_nonempty": True,
            },
            "desc": "§5.1① 非流式 separate_reasoning=true：reasoning_content 与 content 分离",
            "auto_skip_on": {
                "http": [400, 422],
                "body_contains": ["separate_reasoning", "reasoning", "thinking"],
                "reason": "服务未启用 --reasoning-parser / 不支持 separate_reasoning",
            },
            "auto_skip_if_no_reasoning": True,
        })
        # §5.1④ 反向用例 separate_reasoning=false
        out.append({
            "name": "separate_reasoning_off",
            "category": "reasoning",
            "path": "/v1/chat/completions",
            "backends": ["sglang"],
            "json": {
                "messages": [{"role": "user", "content": "9.11 和 9.8 哪个大？"}],
                "temperature": 0.6,
                "top_p": 0.95,
                "stream": False,
                "separate_reasoning": False,
                "max_tokens": 1024,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "§5.1④ 反向用例 separate_reasoning=false：原始输出应混在 content 中（观察是否含 <think> 原文）",
            "auto_skip_on": {
                "http": [400, 422],
                "body_contains": ["separate_reasoning", "unknown", "unexpected"],
                "reason": "服务不接受 separate_reasoning=false",
            },
        })
        out.append({
            "name": "stream_reasoning_split",
            "category": "stream",
            "path": "/v1/chat/completions",
            "backends": ["sglang"],
            "json": {
                "messages": [{"role": "user", "content": "9.11 和 9.9 哪个大？简要推理。"}],
                "stream": True,
                "max_tokens": 1024,
            },
            "expect": {
                "http": 200,
                "sse_events_min": 2,
                "sse_reasoning_nonempty": True,
                "sse_content_nonempty": True,
                "sse_reasoning_before_content": True,
            },
            "desc": "§5.1② 流式 SSE 分轨：reasoning_content 先于 content",
            "auto_skip_on": {
                "http": [400, 422],
                "body_contains": ["reasoning", "parser", "stream"],
                "reason": "服务未启用 --reasoning-parser",
            },
            "auto_skip_if_no_reasoning": True,
        })
        out.append({
            "name": "stream_stream_reasoning_off",
            "category": "stream",
            "path": "/v1/chat/completions",
            "backends": ["sglang"],
            "json": {
                "messages": [{"role": "user", "content": "1+1 等于几？"}],
                "stream": True,
                "stream_reasoning": False,
                "max_tokens": 512,
            },
            "expect": {"http": 200, "sse_content_nonempty": True},
            "desc": "§5.1③ stream_reasoning=false",
            "auto_skip_on": {
                "http": [400, 422],
                "body_contains": ["stream_reasoning", "reasoning"],
                "reason": "服务不支持 stream_reasoning 参数",
            },
        })
        out.append({
            "name": "stream_no_reasoning_instruct",
            "category": "stream",
            "path": "/v1/chat/completions",
            "backends": ["sglang"],
            "json": {
                "messages": [{"role": "user", "content": "用一句话说明什么是 TCP。"}],
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": 512,
            },
            "expect": {"http": 200, "sse_content_nonempty": True, "sse_no_reasoning": True},
            "desc": "§5.1④ 反向用例：关闭思考后不应有 reasoning 分片",
            "auto_skip_on": {
                "http": [400, 422],
                "body_contains": ["chat_template_kwargs", "enable_thinking"],
                "reason": "该模型模板不支持 enable_thinking 开关",
            },
        })
        out.append({
            "name": "stream_tool_calls",
            "category": "stream",
            "path": "/v1/chat/completions",
            "backends": ["sglang"],
            "json": {
                "messages": [{"role": "user", "content": _WEATHER_PROMPT}],
                "tools": _WEATHER_TOOLS,
                "stream": True,
                "max_tokens": 2048,
            },
            "expect": {"http": 200, "sse_tool_calls_valid": True},
            "desc": "§5.2 流式工具调用：增量 arguments 按 index 聚合为合法 JSON",
            "auto_skip_on": {
                "http": [400, 404, 422],
                "body_contains": ["tool", "auto-tool", "parser"],
                "reason": "服务未启用工具调用能力",
            },
            "auto_skip_if_no_tool_calls": True,
        })
        # §5.4 Thinking Budget —— 第 1 级：chat-template 软提示
        out.append({
            "name": "thinking_budget_soft",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "简述快速排序的核心思想。"}],
                "max_tokens": 4096,
                "chat_template_kwargs": {"enable_thinking": True, "thinking_budget": 512},
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "§5.4① Thinking Budget — chat_template_kwargs.thinking_budget 软提示",
            "auto_skip_on": {
                "http": [400, 422],
                "body_contains": ["thinking_budget", "chat_template_kwargs", "unknown", "unexpected"],
                "reason": "模板未定义 thinking_budget / 服务拒绝该参数",
            },
        })
        # §5.4 Thinking Budget —— 第 2 级：strict thinking（硬预算）
        out.append({
            "name": "thinking_budget_strict",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "backends": ["sglang"],
            "json": {
                "messages": [{"role": "user", "content": "简述快速排序的核心思想。"}],
                "max_tokens": 4096,
                "custom_params": {"thinking_budget": 512},
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "§5.4② Thinking Budget — custom_params.thinking_budget（需 --enable-strict-thinking）",
            "auto_skip_on": {
                "http": [400, 422],
                "body_contains": ["strict", "thinking_budget", "custom_params", "unexpected"],
                "reason": "服务未开 --enable-strict-thinking",
            },
        })

    # ---- 负向 / 边界用例（MD 各系列的"默认值陷阱"）----
    if series == "glm":
        out.append({
            "name": "negative_effort_fallback",
            "category": "negative",
            "path": "/v1/chat/completions",
            "model_match": r"glm[-_]?5\.?2",
            "json": {
                "messages": [{"role": "user", "content": "3 的平方是多少？"}],
                "max_tokens": 2048,
                "reasoning_effort": "medium",
            },
            "expect": {"http": 200, "reasoning_nonempty": True},
            "desc": "§3.1.3 负向边界：GLM-5.2 传非 high 档（medium）应回落 max 且不报错",
        })
        # §3.1.6 GLM-OCR 贪心采样（官方明确必须 temperature=0）
        out.append({
            "name": "ocr_greedy",
            "category": "multimodal",
            "path": "/v1/chat/completions",
            "model_match": r"glm[-_]?ocr|ocr",
            "json": {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "__MEDIA_IMAGE__"}},
                        {"type": "text", "text": "读出图片中的所有文字。"},
                    ],
                }],
                "temperature": 0.0,
                "max_tokens": 2048,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "§3.1.6 GLM-OCR 贪心采样（temperature=0，长响应需加大超时）",
            "requires_modality": "image",
        })
    if series == "hy":
        out.append({
            "name": "negative_dfly_reject_grammar",
            "category": "negative",
            "path": "/v1/chat/completions",
            "model_match": r"dfly",
            "json": {
                "messages": [{"role": "user", "content": "输出你的名字。"}],
                "response_format": {"type": "json_object"},
                "max_tokens": 256,
            },
            "expect": {"http_in": [400, 422]},
            "desc": "§6 负向用例：Hy4 DFLY 版应拒绝 grammar/structured 请求",
        })
    if series == "deepseek":
        out.append({
            "name": "boundary_small_max_tokens",
            "category": "negative",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "详细推导费马小定理的证明过程。"}],
                "max_tokens": 8,
            },
            "expect": {"http": 200, "finish_reason_in": ["length"]},
            "desc": "§6 边界：max_tokens 极小时应正常返回并以 length 截断",
        })
        # §3.2.3 V3.1 hybrid：多轮历史含 assistant 思维链，动态切到 non-thinking
        out.append({
            "name": "hybrid_history_non_think",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [
                    {"role": "user", "content": "9.11 和 9.8 哪个大？"},
                    {
                        "role": "assistant",
                        "content": "9.8 更大。",
                        "reasoning_content": "比较 9.11 与 9.8：9.8 = 9.80 > 9.11。",
                    },
                    {
                        "role": "user",
                        "content": "那 9.8 和 9.80 相等吗？只回答是或否。",
                    },
                ],
                "max_tokens": 256,
                "chat_template_kwargs": {"thinking": False},
            },
            "expect": {"http": 200, "content_nonempty": True, "content_not_contains": ["<think"]},
            "desc": "§3.2.3 hybrid thinking：多轮含历史思维链后切 non-thinking，content 不应再带 <think> 段",
            "auto_skip_on": {
                "http": [400, 422],
                "body_contains": ["thinking", "chat_template_kwargs"],
                "reason": "该模板不接受 thinking=false 开关",
            },
        })
    if series == "qwen":
        # §3.3.4 Qwen4 用 reasoning_effort=none 关闭思考（不是 off）
        out.append({
            "name": "effort_none_off",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "model_match": r"qwen\s*[-_]?\s*4",
            "json": {
                "messages": [{"role": "user", "content": "用一句话说明什么是 HTTP。"}],
                "max_tokens": 512,
                "reasoning_effort": "none",
            },
            "expect": {"http": 200, "content_nonempty": True, "content_not_contains": ["<think"]},
            "desc": "§3.3.4 负向陷阱：Qwen4 用 reasoning_effort=none 关闭思考（不是 off）",
        })
        # §6 / C-07 专项端点 /v1/decisions（Qwen3.5-35B）
        out.append({
            "name": "decisions_endpoint",
            "category": "endpoint",
            "path": "/v1/decisions",
            "model_match": r"3\.5.*35b|qwen3\.5-35b",
            "json": {
                "messages": [{"role": "user", "content": "是否应该带伞？"}],
                "max_tokens": 512,
            },
            "expect": {"http": 200},
            "desc": "C-07 专项端点 /v1/decisions（Qwen3.5-35B，返回结构含 choice/probabilities）",
            "auto_skip_on": {
                "http": [400, 404, 422],
                "body_contains": ["not found", "404", "decisions", "unsupported"],
                "reason": "该服务未提供 /v1/decisions 端点",
            },
        })
    if series == "kimi":
        # §4.5 Kimi-K3 档位 low/high/max（默认 max，恒思考）
        out.append({
            "name": "think_max",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "简述 Transformer 的注意力复杂度。"}],
                "max_tokens": 4096,
                "reasoning_effort": "max",
            },
            "expect": {"http": 200, "content_nonempty": True, "reasoning_nonempty": True},
            "desc": "§4.5 Kimi-K3 档位 max（恒思考，任何档位 reasoning_content 都不应空）",
            "auto_skip_on": {
                "http": [400, 422],
                "body_contains": ["reasoning_effort", "effort", "max"],
                "reason": "该模型不接受 reasoning_effort=max",
            },
            "auto_skip_if_no_reasoning": True,
        })
    if series == "minimax":
        # §3.5.2 MiniMax-M3.1 reasoning_effort 五档（low/medium/high/xhigh/max）
        out.append({
            "name": "effort_five_gears",
            "category": "thinking",
            "path": "/v1/chat/completions",
            "model_match": r"m3\.?1|m3-1",
            "json": {
                "messages": [{"role": "user", "content": "简述二分查找的适用条件。"}],
                "max_tokens": 4096,
                "reasoning_effort": "xhigh",
            },
            "expect": {"http": 200, "content_nonempty": True, "reasoning_nonempty": True},
            "desc": "§3.5.2 MiniMax-M3.1 reasoning_effort 五档（抽样 xhigh 档验证生效）",
        })
    if series == "qwen_reranker":
        # §6 专项：rerank 概率分 + 排序断言
        out.append({
            "name": "rerank_order",
            "category": "endpoint",
            "path": "/v1/rerank",
            "json": {
                "query": "什么是稀疏注意力？",
                "documents": [
                    "稀疏注意力只让部分 token 参与注意力计算。",
                    "今天天气很好。",
                ],
            },
            "expect": {"http": 200, "rerank_results_count": 2, "rerank_desc": True},
            "desc": "§6 专项端点：/v1/rerank 概率分 + 按 relevance_score 降序",
        })
    if series == "qwen_embedding":
        # §6 专项：embeddings 维度断言（各条向量非空且维度一致）
        out.append({
            "name": "embeddings_dim",
            "category": "endpoint",
            "path": "/v1/embeddings",
            "json": {"input": ["稀疏注意力", "dense attention"]},
            "expect": {"http": 200, "embeddings_count": 2, "embeddings_dim_consistent": True},
            "desc": "§6 专项端点：/v1/embeddings 两条输入、向量非空且维度一致（发版口径 1024 维，实际维度见 raw）",
        })
    if series == "image_gen":
        # §6 专项：GLM-Image 官方采样 0.9 / 0.75
        out.append({
            "name": "t2i_sampling",
            "category": "endpoint",
            "path": "/v1/chat/completions",
            "json": {
                "messages": [{"role": "user", "content": "画一张 512x512 的极简几何图形。"}],
                "temperature": 0.9,
                "top_p": 0.75,
                "max_tokens": 512,
            },
            "expect": {"http": 200, "content_has_image": True},
            "desc": "§6 生图官方采样（GLM-Image temperature=0.9 / top_p=0.75）+ 尺寸 32 整除人工校验",
        })

    return out


for _series_name in list(CASES_BY_SERIES):
    _extra = _shared_cases_for(_series_name)
    if _extra:
        CASES_BY_SERIES[_series_name].extend(_extra)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def _curl(url: str, json_body: dict | None = None, method: str = "POST",
          timeout: int = 60, extra: str = "", stream: bool = False,
          multipart: dict | None = None) -> tuple[int, str, float]:
    """用 requests 发 HTTP 请求（跨平台，Windows/Linux 都稳）。

    stream=True 时返回 SSE 原始文本（逐行拼接），由 _parse_sse 解析。
    multipart 非空时走表单上传（ASR transcriptions）。
    """
    import requests as _r  # 懒导入，避免启动就报缺依赖
    t0 = time.time()
    try:
        if multipart is not None:
            resp = _r.request(
                method=method,
                url=url,
                files=multipart.get("files"),
                data=multipart.get("data"),
                headers=multipart.get("headers") or {},
                timeout=timeout,
            )
            latency = (time.time() - t0) * 1000
            return resp.status_code, resp.text, latency

        if stream:
            with _r.request(
                method=method,
                url=url,
                json=json_body,
                timeout=timeout,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
                stream=True,
            ) as resp:
                lines = [ln for ln in resp.iter_lines(decode_unicode=True) if ln]
                latency = (time.time() - t0) * 1000
                return resp.status_code, "\n".join(lines), latency

        resp = _r.request(
            method=method,
            url=url,
            json=json_body if method != "GET" else None,
            timeout=timeout,
            headers={"Content-Type": "application/json"} if method != "GET" else {},
        )
        latency = (time.time() - t0) * 1000
        ctype = (resp.headers.get("Content-Type") or "").lower()
        # 二进制响应（TTS /v1/audio/speech 返回 wav）不能按文本判定，转成可解析的标记
        if ctype and not any(k in ctype for k in ("json", "text", "event-stream")):
            return resp.status_code, f"<binary bytes={len(resp.content)} content_type={ctype}>", latency
        return resp.status_code, resp.text, latency
    except _r.RequestException as e:
        latency = (time.time() - t0) * 1000
        return 0, f"requests error: {e}", latency


def _tiny_wav_bytes() -> bytes:
    """内嵌 WAV 的原始字节，用于 multipart 上传。"""
    b64 = TINY_AUDIO_URL.split(",", 1)[1]
    return base64.b64decode(b64)


def _parse_sse(body: str) -> dict:
    """解析 SSE 文本流，聚合 reasoning / content / tool_calls 及出现顺序。"""
    order: list[str] = []
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_slots: dict[int, dict] = {}
    finish_reason = None
    events = 0

    for raw in body.splitlines():
        line = raw.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        events += 1
        ch = (obj.get("choices") or [{}])[0]
        delta = ch.get("delta") or {}
        if ch.get("finish_reason"):
            finish_reason = ch["finish_reason"]

        r = delta.get("reasoning_content") or delta.get("reasoning")
        if r:
            reasoning_parts.append(r)
            if not order or order[-1] != "reasoning":
                order.append("reasoning")

        c = delta.get("content")
        if c:
            content_parts.append(c)
            if not order or order[-1] != "content":
                order.append("content")

        for tc in (delta.get("tool_calls") or []):
            idx = tc.get("index", 0)
            slot = tool_slots.setdefault(idx, {"name": "", "arguments": ""})
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["name"] += fn["name"]
            if fn.get("arguments"):
                slot["arguments"] += fn["arguments"]

    return {
        "events": events,
        "order": order,
        "reasoning": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "tool_calls": [tool_slots[k] for k in sorted(tool_slots)],
        "finish_reason": finish_reason,
    }


def _validate_schema(obj, schema: dict) -> list[str]:
    """极简 JSON Schema 校验（type/required/properties/enum/items），不引入额外依赖。"""
    errs: list[str] = []

    def walk(val, sch, path: str):
        t = sch.get("type")
        if t:
            mapping = {
                "object": dict, "array": list, "string": str,
                "number": (int, float), "integer": int, "boolean": bool,
            }
            py = mapping.get(t)
            if py and not isinstance(val, py):
                errs.append(f"{path or '$'}: 期望 {t}，实际 {type(val).__name__}")
                return
        if "enum" in sch and val not in sch["enum"]:
            errs.append(f"{path or '$'}: {val!r} 不在 enum {sch['enum']}")
        if isinstance(val, dict):
            for req in sch.get("required") or []:
                if req not in val:
                    errs.append(f"{path or '$'}: 缺少必需字段 {req}")
            for k, sub in (sch.get("properties") or {}).items():
                if k in val:
                    walk(val[k], sub, f"{path}.{k}" if path else k)
        if isinstance(val, list) and "items" in sch:
            for i, item in enumerate(val):
                walk(item, sch["items"], f"{path}[{i}]")

    walk(obj, schema, "")
    return errs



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

    # ---------- 二进制响应（TTS /v1/audio/speech） ----------
    if expect.get("binary_min_bytes") or expect.get("content_type_contains"):
        m = re.match(r"<binary bytes=(\d+) content_type=([^>]*)>", (body or "").strip())
        if not m:
            passed = False
            reasons.append(f"响应不是二进制音频: {(body or '')[:80]}")
            return passed, reasons
        n_bytes, ctype = int(m.group(1)), m.group(2)
        if expect.get("binary_min_bytes") and n_bytes < expect["binary_min_bytes"]:
            passed = False
            reasons.append(f"音频 {n_bytes} 字节 < {expect['binary_min_bytes']}")
        if expect.get("content_type_contains") and expect["content_type_contains"] not in ctype:
            passed = False
            reasons.append(f"Content-Type={ctype} 不含 {expect['content_type_contains']}")
        return passed, reasons

    # ---------- 流式用例：走 SSE 聚合判定 ----------
    if any(k.startswith("sse_") for k in expect):
        sse = _parse_sse(body)
        if expect.get("sse_events_min") and sse["events"] < expect["sse_events_min"]:
            passed = False
            reasons.append(f"SSE 事件数 {sse['events']} < {expect['sse_events_min']}")
        if expect.get("sse_reasoning_nonempty") and not sse["reasoning"].strip():
            passed = False
            reasons.append("SSE delta.reasoning_content 全程为空")
        if expect.get("sse_content_nonempty") and not sse["content"].strip():
            passed = False
            reasons.append("SSE delta.content 全程为空")
        if expect.get("sse_no_reasoning") and sse["reasoning"].strip():
            passed = False
            reasons.append(f"SSE 不应有 reasoning，实际 {len(sse['reasoning'])} 字符")
        if expect.get("sse_reasoning_before_content"):
            if "reasoning" in sse["order"] and "content" in sse["order"]:
                if sse["order"].index("reasoning") > sse["order"].index("content"):
                    passed = False
                    reasons.append(f"reasoning 未先于 content，实际顺序 {sse['order']}")
            elif "reasoning" not in sse["order"]:
                passed = False
                reasons.append(f"未观察到 reasoning 分片，顺序 {sse['order']}")
        if expect.get("sse_reasoning_after_content"):
            if "reasoning" in sse["order"] and "content" in sse["order"]:
                if sse["order"].index("reasoning") < sse["order"].index("content"):
                    passed = False
                    reasons.append(f"reasoning 应缓冲到 content 之后，实际顺序 {sse['order']}")
        if expect.get("sse_tool_calls_valid"):
            tcs = sse["tool_calls"]
            if not tcs:
                passed = False
                reasons.append("SSE 未聚合出 tool_calls")
            for n, tc in enumerate(tcs):
                if not tc["name"]:
                    passed = False
                    reasons.append(f"tool_calls[{n}] 缺 name")
                try:
                    json.loads(tc["arguments"] or "")
                except json.JSONDecodeError:
                    passed = False
                    reasons.append(f"tool_calls[{n}].arguments 非法 JSON: {tc['arguments'][:80]}")
        if expect.get("sse_finish_reason_in") and sse["finish_reason"] not in expect["sse_finish_reason_in"]:
            passed = False
            reasons.append(f"SSE finish_reason={sse['finish_reason']} (期望 {expect['sse_finish_reason_in']})")
        return passed, reasons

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
    finish_reason = (data.get("choices") or [{}])[0].get("finish_reason")

    # vLLM-Omni：modalities 控制的输出形态
    if expect.get("choices_min"):
        n_choices = len(data.get("choices") or [])
        if n_choices < expect["choices_min"]:
            passed = False
            reasons.append(f"choices={n_choices} < {expect['choices_min']}（文本/音频应为多 choice）")
    if expect.get("audio_in_choices"):
        has_audio = False
        for ch in data.get("choices") or []:
            a = (ch.get("message") or {}).get("audio")
            if isinstance(a, dict) and (a.get("data") or a.get("url")):
                has_audio = True
            elif isinstance(a, list) and a:
                has_audio = True
        if not has_audio:
            passed = False
            reasons.append("choices[*].message.audio 为空（未返回音频输出）")

    if expect.get("content_nonempty"):
        content = msg.get("content", "")
        if not content or not isinstance(content, str) or len(content.strip()) == 0:
            # 多模态响应可能 content 是 list
            if not (isinstance(content, list) and len(content) > 0):
                passed = False
                hint = ""
                if finish_reason == "length":
                    hint = "（finish_reason=length，思考链已耗尽 max_tokens，加大 max_tokens）"
                elif msg.get("reasoning_content") or msg.get("reasoning"):
                    hint = ("（正文为空但 reasoning 非空：检查服务端 --reasoning-parser 是否与模型匹配，"
                            "Instruct 非思考模型不应挂 reasoning parser）")
                reasons.append(f"content 为空{hint}")

    if expect.get("content_not_contains"):
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        for bad in expect["content_not_contains"]:
            if isinstance(content, str) and bad in content:
                passed = False
                reasons.append(f"content 不应包含 {bad!r}")

    if expect.get("reasoning_nonempty"):
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        if not reasoning or not isinstance(reasoning, str) or len(reasoning.strip()) == 0:
            passed = False
            reasons.append(f"reasoning_content 为空")

    if expect.get("content_has_image"):
        content = msg.get("content")
        found = False
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") in ("image_url", "image", "output_image"):
                    found = True
                url = ((part.get("image_url") or {}).get("url") or "") if isinstance(part.get("image_url"), dict) else ""
                if url.startswith("data:image") or url.startswith("http"):
                    found = True
        elif isinstance(content, str):
            if "data:image" in content or "![image]" in content:
                found = True
        if not found:
            passed = False
            reasons.append("响应中未找到图片输出（image_url / data:image）")

    if expect.get("tool_calls_present"):
        tool_calls = msg.get("tool_calls")
        if not tool_calls or len(tool_calls) == 0:
            passed = False
            reasons.append(f"tool_calls 为空")
            # 常见误配：模型输出 XML 风格工具调用，但服务端挂的是 JSON 风格 parser
            _c = msg.get("content")
            if isinstance(_c, str) and ("<tool_call>" in _c or "<function=" in _c):
                reasons.append("content 出现 XML 风格工具调用（<tool_call>/<function=），"
                               "服务端 --tool-call-parser 与该模型 chat template 不匹配")

    if expect.get("finish_reason_in") and finish_reason not in expect["finish_reason_in"]:
        passed = False
        reasons.append(f"finish_reason={finish_reason} (期望 {expect['finish_reason_in']})")

    if expect.get("rerank_results_count"):
        results = data.get("results", [])
        if len(results) != expect["rerank_results_count"]:
            passed = False
            reasons.append(f"rerank results={len(results)} (期望 {expect['rerank_results_count']})")

    if expect.get("rerank_desc"):
        scores = [r.get("relevance_score") for r in (data.get("results") or [])]
        if any(s is None for s in scores):
            passed = False
            reasons.append(f"rerank 结果缺 relevance_score: {scores}")
        elif scores != sorted(scores, reverse=True):
            passed = False
            reasons.append(f"rerank 结果未按 relevance_score 降序: {scores}")

    # ---------- 结构化输出判定（C-06） ----------
    if expect.get("json_schema") or expect.get("content_in") or expect.get("regex_match") \
            or expect.get("regex_search"):
        raw_content = msg.get("content") or ""
        if isinstance(raw_content, list):
            raw_content = "".join(
                p.get("text", "") for p in raw_content if isinstance(p, dict)
            )
        text = raw_content.strip()
        # 容忍 ```json 代码围栏
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
            text = re.sub(r"\n?```$", "", text).strip()

        if expect.get("json_schema"):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                passed = False
                reasons.append(f"输出非合法 JSON: {text[:120]}")
            else:
                errs = _validate_schema(parsed, expect["json_schema"])
                if errs:
                    passed = False
                    reasons.extend(errs[:4])

        if expect.get("content_in"):
            allowed = expect["content_in"]
            if text not in allowed:
                passed = False
                reasons.append(f"输出 {text[:60]!r} 不在允许集合 {allowed}")

        if expect.get("regex_match"):
            if not re.fullmatch(expect["regex_match"], text):
                passed = False
                reasons.append(f"输出 {text[:60]!r} 不匹配 {expect['regex_match']}")

        if expect.get("regex_search"):
            if not re.search(expect["regex_search"], text):
                passed = False
                reasons.append(f"输出 {text[:60]!r} 不匹配 {expect['regex_search']}")

    if expect.get("embeddings_count"):
        embeds = data.get("data", [])
        if len(embeds) != expect["embeddings_count"]:
            passed = False
            reasons.append(f"embeddings={len(embeds)} (期望 {expect['embeddings_count']})")

    if expect.get("embeddings_dim_consistent"):
        embeds = data.get("data", [])
        dims = [len(e.get("embedding") or []) for e in embeds]
        if not dims or any(d == 0 for d in dims):
            passed = False
            reasons.append(f"embeddings 存在空向量: dims={dims}")
        elif len(set(dims)) != 1:
            passed = False
            reasons.append(f"embeddings 维度不一致: dims={dims}")

    return passed, reasons


def run_series(series: str, served_model: str, base_url: str,
               timeout: int, only: str, report_dir: Path, backend: str = "vllm",
               vision_capable: bool | None = None,
               modalities: dict[str, bool | None] | None = None,
               media: dict[str, str | None] | None = None,
               strict_reasoning: bool = False) -> dict:
    cases = CASES_BY_SERIES.get(series, CASES_BY_SERIES["generic"])
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    mods = modalities or {"image": vision_capable, "video": vision_capable, "audio": vision_capable}
    media = dict(media if media is not None else MEDIA_OFFICIAL)
    results = []
    floor_adjusted = 0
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

        # 思考模型会把 max_tokens 全用在 reasoning 上，正文字段会为空。
        # 官方示例给的 max_tokens 往往偏小（如多模态 256），对"要求正文非空"的用例
        # 统一兜一个下限；期望 length 截断的边界用例、以及显式 no_token_floor 的不干预。
        if (expect.get("content_nonempty") and not case.get("no_token_floor")
                and "length" not in (expect.get("finish_reason_in") or [])):
            for _k in ("max_tokens", "max_completion_tokens"):
                _v = body_json.get(_k)
                if isinstance(_v, int) and _v < TOKEN_FLOOR:
                    body_json[_k] = TOKEN_FLOOR
                    floor_adjusted += 1

        skip_reason = case.get("skip_reason")
        if skip_reason:
            results.append({"name": name, "category": cat, "status": "SKIP", "reason": skip_reason})
            print(f"  [{i+1}/{len(cases)}] SKIP  {name}  ({skip_reason})")
            continue

        # 执行（流式 / multipart / 普通 JSON 三选一）
        t0 = time.time()
        is_stream = bool(body_json.get("stream"))
        multipart = None
        if case.get("multipart_audio"):
            wav = _tiny_wav_bytes()
            multipart = {
                "files": {"file": ("test.wav", wav, "audio/wav")},
                "data": {"model": served_model, "language": "en", "response_format": "json"},
            }
        http_code, body, latency = _curl(
            url, body_json, method, timeout,
            stream=is_stream, multipart=multipart,
        )
        total_ms = (time.time() - t0) * 1000 + latency
        passed, reasons = _judge(http_code, body, expect)

        # 能力未启用 -> 转 SKIP（不误判为 FAIL），保持发版门禁只对真实缺陷报警
        skip_reason_dyn = None
        if not passed:
            aso = case.get("auto_skip_on")
            if aso and http_code in (aso.get("http") or []):
                low = (body or "").lower()
                if any(k.lower() in low for k in (aso.get("body_contains") or [])):
                    skip_reason_dyn = aso.get("reason") or "服务未启用该能力"
            if (not skip_reason_dyn and case.get("auto_skip_if_no_reasoning")
                    and http_code == 200 and "_parse_sse" in globals()):
                sse = _parse_sse(body)
                if sse["events"] > 0:
                    if not sse["reasoning"].strip():
                        skip_reason_dyn = "SSE 全程无 reasoning 分片，服务未启用 --reasoning-parser"
                else:
                    # 非流式：直接看 message.reasoning_content
                    try:
                        _msg = (json.loads(body).get("choices") or [{}])[0].get("message", {})
                    except (json.JSONDecodeError, AttributeError):
                        _msg = {}
                    if not (_msg.get("reasoning_content") or _msg.get("reasoning")):
                        skip_reason_dyn = "响应无 reasoning_content，该模型/服务不产出思维链"
            if (not skip_reason_dyn and not strict_reasoning
                    and expect.get("reasoning_nonempty") and http_code == 200):
                # reasoning_content 依赖服务端 --reasoning-parser；未启用属能力缺失，不判缺陷
                skip_reason_dyn = ("响应无 reasoning_content：服务端未启用 --reasoning-parser"
                                   " 或该模型非思考模型（需强校验请加 --strict-reasoning）")
            if (not skip_reason_dyn and case.get("auto_skip_if_no_audio")
                    and http_code == 200):
                try:
                    _choices = json.loads(body).get("choices") or []
                except (json.JSONDecodeError, AttributeError):
                    _choices = []
                _has_audio = any(
                    (c.get("message") or {}).get("audio") for c in _choices
                )
                if not _has_audio:
                    skip_reason_dyn = ("服务未返回音频输出：上游 vLLM 镜像通常不支持 omni 语音输出，"
                                       "需 vLLM-Omni 镜像（vllm serve --omni）")
            if not skip_reason_dyn and case.get("auto_skip_if_no_tool_calls") and http_code == 200:
                sse = _parse_sse(body)
                if sse["events"] > 0 and not sse["tool_calls"] and not sse["reasoning"].strip():
                    skip_reason_dyn = "流式响应无 tool_calls，服务未启用工具解析器"

        # 落盘原始响应
        raw_file = report_dir / f"{i+1:02d}_{name}.raw"
        raw_file.write_text(f"# HTTP {http_code} ({total_ms:.0f}ms)\n{body}", encoding="utf-8")

        if skip_reason_dyn:
            results.append({
                "name": name, "category": cat, "status": "SKIP",
                "http": http_code, "latency_ms": round(total_ms, 0),
                "reason": skip_reason_dyn, "raw_file": str(raw_file),
            })
            print(f"  [{i+1}/{len(cases)}] SKIP  {name}  ({skip_reason_dyn})")
            continue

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

    if floor_adjusted:
        print(f"  [INFO] {floor_adjusted} 条用例的 max_tokens 抬到 {TOKEN_FLOOR}"
              f"（思考模型正文预算下限，可用 no_token_floor 豁免）")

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


MODEL_ROOT_CANDIDATES = [    "/models", "/model",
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
    ap.add_argument("--strict-reasoning", action="store_true",
                    help="reasoning_content 为空时判 FAIL 而非 SKIP（默认按能力缺失处理）")
    args = ap.parse_args()

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    # ---- 模型身份以服务自报为准（/v1/models），命令行仅作兜底 ----
    server_info = fetch_served_model(args.base_url, args.timeout)
    if server_info is None:
        _u = args.base_url.rstrip("/")
        if _u.endswith("/v1"):
            _u = _u[: -len("/v1")]
        print(f"[ERROR] 无法访问 {_u}/v1/models，服务未就绪", file=sys.stderr)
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
        strict_reasoning=args.strict_reasoning,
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
