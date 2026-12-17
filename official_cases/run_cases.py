#!/usr/bin/env python3
"""官方 cookbook 用例 runner —— 自动跑 curl + 判定 + 输出 JSON 报告。

所有系列的 smoke case 内嵌在 CASES_BY_SERIES 里（按 MD 文档提炼）。
"""
from __future__ import annotations
import argparse
import json
import os
import re
import sys
import time
import subprocess
import textwrap
from pathlib import Path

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
                        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
                        {"type": "text", "text": "Describe the image briefly."},
                    ],
                }],
                "max_tokens": 256,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "Multimodal image input",
            "skip_if_no_image_test": True,  # 需要本地 image_url 可用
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
                        {"type": "image_url", "image_url": {"url": "https://example.com/chart.png"}},
                        {"type": "text", "text": "Summarize this chart briefly."},
                    ],
                }],
                "max_completion_tokens": 512,
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "Multimodal image_url",
            "skip_if_no_image_test": True,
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
                        "audio_url": {"url": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_en.wav"},
                    }],
                }],
            },
            "expect": {"http": 200, "content_nonempty": True},
            "desc": "Chat completions + audio_url (需 vllm[audio])",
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
            "name": "think_high",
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


def _judge(http_code: int, body: str, expect: dict) -> tuple[bool, list[str]]:
    """判定 case 是否通过，返回 (passed, reasons)"""
    reasons: list[str] = []
    passed = True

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
               timeout: int, only: str, report_dir: Path) -> dict:
    cases = CASES_BY_SERIES.get(series, CASES_BY_SERIES["generic"])
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for i, case in enumerate(cases):
        cat = case.get("category", "basic")
        if only == "basic" and cat in ("endpoint",):
            continue  # 只跑 basic 时跳过专项端点
        if only == "endpoints" and cat != "endpoint":
            continue  # 只跑端点

        name = case["name"]
        method = case.get("method", "POST")
        path = case["path"]
        # URL 归一化：base_url 可能带 /v1（如 http://host:8000/v1），
        # 而 path 也已含 /v1/...，必须去掉重复的 /v1 前缀
        _root = base_url.rstrip("/")
        if _root.endswith("/v1"):
            _root = _root[: -len("/v1")]
        url = _root + path

        # 填充 model 名到 JSON (rerank/embedding 专项端点需要)
        body_json = case.get("json") or {}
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--served-model", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--only", choices=["all", "basic", "endpoints"], default="all")
    ap.add_argument("--report-dir", required=True)
    ap.add_argument("--curl-extra", default="")
    ap.add_argument("--cases-dir", default="")
    args = ap.parse_args()

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    series = args.series
    if series not in CASES_BY_SERIES:
        print(f"[WARN] 未知 series={series}, 回退到 generic", file=sys.stderr)
        series = "generic"

    print(f"\n🚀 开始跑 official cookbook cases")
    print(f"   series     = {series}")
    print(f"   model      = {args.served_model}")
    print(f"   url        = {args.base_url}")
    print(f"   timeout    = {args.timeout}s")
    print(f"   only       = {args.only}")
    print(f"   report_dir = {report_dir}")
    print()

    report = run_series(
        series=series,
        served_model=args.served_model,
        base_url=args.base_url,
        timeout=args.timeout,
        only=args.only,
        report_dir=report_dir,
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
