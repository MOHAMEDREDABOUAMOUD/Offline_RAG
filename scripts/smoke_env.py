"""Check that the local models work before building on them.

Runs two checks and prints PASS or FAIL for each:
1. MiniLM loads from the local folder (no network) and returns 384-dim vectors
2. Ollama answers a short prompt on 127.0.0.1

Usage:
    python scripts/smoke_env.py
    python scripts/smoke_env.py --skip-llm
    python scripts/smoke_env.py --model qwen2.5:1.5b

Exit code is 0 only if every check that ran passed.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Must be set before transformers / huggingface_hub are imported.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

EXPECTED_DIM = 384


def check_embeddings(model_path: Path) -> bool:
    print(f"[embeddings] loading {model_path}")
    if not (model_path / "config.json").is_file():
        print(f"FAIL  no model found in {model_path}")
        return False

    from sentence_transformers import SentenceTransformer

    start = time.perf_counter()
    model = SentenceTransformer(str(model_path), device="cpu")
    load_s = time.perf_counter() - start

    sentences = [
        "The laboratory closes at 6 pm.",
        "When must I leave the lab?",
        "Bananas are rich in potassium.",
    ]
    vectors = model.encode(sentences, normalize_embeddings=True)
    dim = vectors.shape[1]
    related = float(vectors[0] @ vectors[1])
    unrelated = float(vectors[0] @ vectors[2])

    print(f"      load {load_s:.1f}s, dim {dim}")
    print(f"      similarity related={related:.3f} unrelated={unrelated:.3f}")
    if dim != EXPECTED_DIM:
        print(f"FAIL  expected {EXPECTED_DIM} dimensions, got {dim}")
        return False
    if related <= unrelated:
        print("FAIL  related sentences should score higher than unrelated ones")
        return False
    print("PASS  embeddings")
    return True


def check_llm(base_url: str, model: str, timeout: float) -> bool:
    import httpx

    print(f"[llm] {base_url} model={model}")
    try:
        version = httpx.get(f"{base_url}/api/version", timeout=5).json()["version"]
    except httpx.HTTPError as exc:
        print(f"FAIL  Ollama is not reachable ({exc.__class__.__name__}). Is it running?")
        return False
    print(f"      ollama {version}")

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with one short sentence: what is RAG?"}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.1, "num_ctx": 4096},
    }
    start = time.perf_counter()
    try:
        resp = httpx.post(f"{base_url}/api/chat", json=payload, timeout=timeout)
    except httpx.TimeoutException:
        print(f"FAIL  no answer within {timeout:.0f}s")
        return False
    elapsed = time.perf_counter() - start

    if resp.status_code != 200:
        print(f"FAIL  HTTP {resp.status_code}: {resp.text[:200]}")
        return False

    data = resp.json()
    text = data.get("message", {}).get("content", "").strip()
    tokens = data.get("eval_count", 0)
    gen_s = data.get("eval_duration", 0) / 1e9
    rate = f"{tokens / gen_s:.1f} tok/s" if gen_s else "n/a"

    print(f"      answer: {text[:200]!r}")
    print(f"      total {elapsed:.1f}s, {tokens} tokens, {rate}")
    if not text:
        print("FAIL  empty answer")
        return False
    print("PASS  llm")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--embedding-path",
        type=Path,
        default=Path(os.environ.get("EMBEDDING_MODEL_PATH", "models/embedding")),
    )
    parser.add_argument(
        "--base-url", default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11434")
    )
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", "qwen3.5:4b"))
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("LLM_TIMEOUT", 300)))
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args()

    results = [check_embeddings(args.embedding_path)]
    if not args.skip_llm:
        results.append(check_llm(args.base_url.rstrip("/"), args.model, args.timeout))

    print("\nall checks passed" if all(results) else "\nsome checks failed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
