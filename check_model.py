"""Check whether a model can be used before putting it in config.yaml.

    python check_model.py                                  # the model in config.yaml
    python check_model.py openai/whisper-small             # another model (metadata only)
    python check_model.py openai/whisper-small --full      # also download, load and smoke-test it
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace

from backend.config import ConfigError, load_config
from backend.model_loader import ModelValidationError, check_model, load_engine


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("model_id", nargs="?")
    p.add_argument("--backend", choices=["auto", "infer_py", "nemo_onnx", "ctranslate2", "transformers"])
    p.add_argument("--full", action="store_true", help="download, load and smoke-test the model")
    a = p.parse_args()
    try:
        mc = load_config().model
    except ConfigError as e:
        print(f"[config] {e}")
        return 2
    if a.model_id:
        mc = replace(mc, id=a.model_id, revision=None)
    if a.backend:
        mc = replace(mc, backend=a.backend)
    try:
        print(json.dumps(check_model(mc), ensure_ascii=False, indent=2))
        if a.full:
            eng = load_engine(mc, progress=lambda s: print(f"... {s}"))
            print("OK:", json.dumps(eng.describe(), ensure_ascii=False))
    except ModelValidationError as e:
        print(f"ใช้ไม่ได้ [{e.stage}]: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
