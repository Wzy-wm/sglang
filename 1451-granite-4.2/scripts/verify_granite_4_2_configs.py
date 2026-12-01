#!/usr/bin/env python3
"""Verify Granite 4.2 (3B / 8B / 30B) config loading and SGLang GraniteForCausalLM resolution.

Runs offline on CPU or on NPU nodes (only requires config.json files or ModelScope/HF access).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXPECTED_SPECS = {
    "granite-4.2-3b": {
        "repo_id": "ibm-granite/granite-4.2-3b",
        "hidden_size": 2560,
        "num_hidden_layers": 40,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "attention_multiplier": 0.015625,
        "rope_theta": 10000000,
    },
    "granite-4.2-8b": {
        "repo_id": "ibm-granite/granite-4.2-8b",
        "hidden_size": 4096,
        "num_hidden_layers": 40,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "attention_multiplier": 0.0078125,
        "rope_theta": 10000000,
    },
    "granite-4.2-30b": {
        "repo_id": "ibm-granite/granite-4.2-30b",
        "hidden_size": 4096,
        "num_hidden_layers": 64,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "attention_multiplier": 0.0078125,
        "rope_theta": 50000000,
    },
}


def verify_variant(name: str, model_dir: Path | None, spec: dict) -> dict:
    from transformers import AutoConfig
    from sglang.srt.models.granite import GraniteForCausalLM, granite_layer_attn_params
    from sglang.srt.models.registry import ModelRegistry

    source = str(model_dir) if model_dir and model_dir.exists() else spec["repo_id"]
    cfg = AutoConfig.from_pretrained(source, trust_remote_code=True)

    arch = cfg.architectures[0]
    model_cls, _ = ModelRegistry.resolve_model_cls(cfg.architectures)
    assert model_cls is GraniteForCausalLM, f"{name}: expected GraniteForCausalLM, got {model_cls}"
    assert cfg.model_type == "granite", f"{name}: unexpected model_type={cfg.model_type}"
    assert cfg.hidden_size == spec["hidden_size"], f"{name}: hidden_size mismatch"
    assert cfg.num_hidden_layers == spec["num_hidden_layers"], f"{name}: layers mismatch"
    assert cfg.num_attention_heads == spec["num_attention_heads"], f"{name}: heads mismatch"
    assert cfg.num_key_value_heads == spec["num_key_value_heads"], f"{name}: kv_heads mismatch"
    assert abs(cfg.attention_multiplier - spec["attention_multiplier"]) < 1e-9

    sliding_window, rope_theta, has_sink = granite_layer_attn_params(cfg, layer_id=0)
    assert sliding_window == -1, f"{name}: expected dense (-1), got sliding_window={sliding_window}"
    assert rope_theta == spec["rope_theta"], f"{name}: rope_theta={rope_theta} != {spec['rope_theta']}"
    assert has_sink is False, f"{name}: unexpected has_sink={has_sink}"

    return {
        "variant": name,
        "source": source,
        "architecture": arch,
        "resolved_class": model_cls.__name__,
        "model_type": cfg.model_type,
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "attention_multiplier": cfg.attention_multiplier,
        "rope_theta": rope_theta,
        "sliding_window_size": sliding_window,
        "has_sink": has_sink,
        "status": "passed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Granite 4.2 3B/8B/30B config loading in SGLang")
    parser.add_argument(
        "--models-root",
        default="/root/.cache/modelscope/hub/models/ibm-granite",
        help="Directory containing granite-4.2-{3b,8b,30b} subdirectories",
    )
    parser.add_argument("--output", default=None, help="Optional JSON report path")
    args = parser.parse_args()

    root = Path(args.models_root)
    results = []
    for name, spec in EXPECTED_SPECS.items():
        res = verify_variant(name, root / name, spec)
        results.append(res)
        print(f"[PASS] {name}: class={res['resolved_class']} layers={res['num_hidden_layers']} "
              f"attn_mult={res['attention_multiplier']} rope_theta={res['rope_theta']}")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
