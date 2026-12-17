#!/usr/bin/env python3
"""模型路径/名称 → 官方 cookbook 系列识别。"""
from __future__ import annotations
import sys, json, os, re

SERIES_RULES: list[dict] = [
    # ------- vLLM-Omni：TTS 模型（必须在 omni / qwen 之前）-------
    {"series": "omni_tts",
     "patterns": [r"\bqwen3[-_]?tts\b", r"\btts\b", r"cosyvoice", r"chatterbox",
                  r"breeze[-_]?tts", r"[-_]auk\b"],
     "confidence": "exact", "features": ["audio_speech_endpoint", "text_to_speech"]},

    # ------- 生图模型（必须在 glm / minimax 之前，否则会被误判为对话模型）-------
    {"series": "image_gen",
     "patterns": [r"glm[-_]?image", r"h3[-_]?image", r"\bflux\b", r"\bwan[-_]?2", r"[-_]image\b"],
     "confidence": "exact", "features": ["t2i", "i2i", "chat_image_output"]},

    # ------- vLLM-Omni：omni-modality 对话模型（必须在 qwen 之前）-------
    {"series": "vllm_omni",
     "patterns": [r"\bomni\b", r"minicpm[-_]?o\b", r"cosmos3", r"\bbagel\b"],
     "confidence": "exact",
     "features": ["modalities_text_audio", "audio_output", "mixed_modalities"]},

    # ------- 专用端点（reranker/embedding 必须在 qwen 基础系列之前）-------
    {"series": "qwen_reranker", "patterns": [r"\breranker\b", r"bge[-_]?reranker"], "confidence": "exact",
     "features": ["rerank_endpoint"]},
    {"series": "qwen_embedding", "patterns": [r"\bembedding\b"], "confidence": "exact",
     "features": ["embeddings_endpoint"]},

    # ------- GLM -------
    {"series": "glm", "patterns": [r"glm[-_]?ocr", r"glm[-_]?image"], "confidence": "exact",
     "features": ["thinking_auto", "image", "ocr"]},
    {"series": "glm", "patterns": [r"zai[-_]?org", r"\bglm\s*[-_]?\s*5\.3", r"\bglm\s*[-_]?\s*5\.2",
                                    r"\bglm\s*[-_]?\s*5\.1", r"\bglm\s*[-_]?\s*5\b",
                                    r"\bglm\s*[-_]?\s*4\.7", r"glm[-_]?4[-_]?32b"],
     "confidence": "exact", "features": ["reasoning_effort_three", "multimodal_image_video"]},

    # ------- DeepSeek -------
    {"series": "deepseek", "patterns": [r"deepseek[-_]?r1", r"\bdeepseek[-_]?v[34]", r"dpsk[-_]"],
     "confidence": "exact", "features": ["reasoning_effort_numeric", "tool_calling_dsml", "hybrid_thinking"]},

    # ------- Qwen 分支优先级: VL / ASR / Coder 必须在 qwen 基础系列前 -------
    {"series": "qwen_vl", "patterns": [r"qwen\s*[-_]?\s*\d\s*[-_]?\s*vl", r"\bqwen\s*[-_]?\s*vl\b"],
     "confidence": "exact", "features": ["reasoning_effort_xhigh_high_low", "multimodal_image"]},
    {"series": "qwen_asr", "patterns": [r"qwen\s*[-_]?\s*\d\s*[-_]?\s*asr", r"\bqwen\s*[-_]?\s*asr\b"],
     "confidence": "exact", "features": ["audio_url", "transcriptions_api"]},
    {"series": "qwen_coder", "patterns": [r"qwen\s*[-_]?\s*\d\s*[-_]?\s*coder", r"\bqwen\s*[-_]?\s*coder\b"],
     "confidence": "exact", "features": ["enable_thinking", "tool_calling_qwen3_coder"]},
    {"series": "qwen", "patterns": [r"\bqwen\b", r"qwq[-_]?32b", r"\bqwen\d", r"\bqwen\s*[-_]?\s*2\.5",
                                    r"\bqwen\s*[-_]?\s*2\b"],
     "confidence": "exact", "features": ["enable_thinking", "reasoning_effort_xhigh_high_low"]},

    # ------- Kimi -------
    {"series": "kimi", "patterns": [r"\bkimi[-_]?k[23]", r"moonshotai"],
     "confidence": "exact", "features": ["reasoning_effort_low_high_max", "multimodal_image"]},

    # ------- MiniMax -------
    {"series": "minimax", "patterns": [r"\bminimax[-_]?m\d", r"\bminimax[-_]?h3", r"minimaxai"],
     "confidence": "exact", "features": ["thinking_mode_three", "reasoning_effort_five", "image_generation"]},

    # ------- MiMo -------
    {"series": "mimo", "patterns": [r"\bmimo[-_]?v2", r"\bmimo[-_]?v2\b", r"xiaomi.*mimo", r"xiaomimi"],
     "confidence": "exact", "features": ["enable_thinking_bool", "reasoning_parser_mimo"]},

    # ------- 腾讯 Hunyuan -------
    {"series": "hy", "patterns": [r"\bhy[-_]?[34]\b", r"hunyuan", r"tencent.*hy[34]"],
     "confidence": "exact", "features": ["reasoning_effort_high_nothink", "multimodal_image_video"]},

    # ------- Gemma -------
    {"series": "gemma", "patterns": [r"\bgemma[-_]?4\b", r"google.*gemma"],
     "confidence": "exact", "features": ["enable_thinking_bool", "tool_calling_gemma4"]},

    # ------- StepFun -------
    {"series": "step", "patterns": [r"step[-_]?5\b", r"stepfun"],
     "confidence": "exact", "features": ["reasoning_effort_low_medium_high", "reasoning_parser_step5"]},

    # ------- Ling -------
    {"series": "ling", "patterns": [r"ling[-_]?1t", r"inclusion[\-_]ai", r"ling[-_]?3\b"],
     "confidence": "exact", "features": ["enable_thinking_bool", "reasoning_parser_ling3"]},
]


def identify(model_path: str) -> dict:
    m = model_path.lower()
    for rule in SERIES_RULES:
        for p in rule["patterns"]:
            if re.search(p, m):
                return {"series": rule["series"], "matched_pattern": p,
                        "confidence": rule["confidence"], "features": rule["features"]}
    # basename fallback
    base = os.path.basename(m)
    if base != m:
        for rule in SERIES_RULES:
            for p in rule["patterns"]:
                if re.search(p, base):
                    return {"series": rule["series"], "matched_pattern": p,
                            "confidence": "partial", "features": rule["features"]}
    return {"series": "generic", "matched_pattern": None, "confidence": "none",
            "features": ["basic_chat", "basic_sampling"]}


def main():
    if len(sys.argv) < 2:
        print("usage: identify_model.py <model> [--json]", file=sys.stderr); sys.exit(1)
    args = sys.argv[1:]
    model = [a for a in args if a != "--json"][0] if "--json" in args else args[0]
    as_json = "--json" in args
    info = identify(model)
    if as_json:
        print(json.dumps({"model": model, **info}, ensure_ascii=False, indent=2))
    else:
        print(f"model={model}")
        print(f"series   = {info['series']}")
        print(f"match    = {info['matched_pattern']}")
        print(f"confidence = {info['confidence']}")
        print(f"features = {', '.join(info['features'])}")


if __name__ == "__main__":
    main()
