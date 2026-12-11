from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Literal

import httpx
import tyro
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

BACKENDS = {
    "parcc": {
        "base_url_env": "LITELLM_BASE_URL",
        "base_url_default": "https://litellm.parcc.upenn.edu/v1",
        "api_key_env": "LITELLM_KEY",
    },
    "openai": {
        "base_url_env": "OPENAI_BASE_URL",
        "base_url_default": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
    },
}


@dataclass
class Args:
    """Arguments for launching the model proxy server (mirrors the vLLM launcher's interface)."""

    backend: Literal["parcc", "openai"] = "parcc"
    """Which upstream to forward to: 'parcc' (PARCC litellm proxy) or 'openai'
    (OpenAI API directly)."""

    model: str | None = None
    """Underlying model name to forward to -- a PARCC model_name (see litellm
    /v1/model/info) if --backend parcc, or an OpenAI model id (e.g. gpt-5.1) if
    --backend openai. Also the name clients should use in the `model` field --
    there's no separate served-model-name here, matching how the vLLM launcher
    is invoked (--model only). Not required when --list-models is set."""

    host: str = "0.0.0.0"
    port: int = 8000
    log_file: str | None = None

    list_models: bool = False
    """Print the models available on the selected backend and exit, instead of
    starting the server."""


def _resolve_backend(backend: str) -> tuple[str, str]:
    """Return (base_url, api_key) for the given backend, reading env vars."""
    cfg = BACKENDS[backend]
    api_key = os.environ.get(cfg["api_key_env"], "")
    if not api_key:
        raise RuntimeError(
            f"{cfg['api_key_env']} is required for --backend {backend}. "
            f"export {cfg['api_key_env']}=..."
        )
    base_url = os.environ.get(cfg["base_url_env"], cfg["base_url_default"])
    return base_url, api_key


def _build_app(args: Args, base_url: str, api_key: str) -> FastAPI:
    app = FastAPI()
    started_at = time.time()

    @app.get("/v1/models")
    async def list_models():
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": args.model,
                        "object": "model",
                        "created": int(started_at),
                        "owned_by": f"{args.backend}-proxy",
                    }
                ],
            }
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        # Whatever model name the client sends, forward under the real
        # upstream model this proxy was started with.
        body["model"] = args.model

        # OpenAI's newer models reject `max_tokens` in favor of
        # `max_completion_tokens`; PARCC/litellm still accepts max_tokens.
        if args.backend == "openai" and "max_tokens" in body:
            body["max_completion_tokens"] = body.pop("max_tokens")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        url = f"{base_url}/chat/completions"
        print(f"making request to {url} with {body} and {headers}")

        if not body.get("stream", False):
            async with httpx.AsyncClient(timeout=600.0) as client:
                resp = await client.post(url, json=body, headers=headers)
            return JSONResponse(status_code=resp.status_code, content=resp.json())

        async def event_stream():
            async with httpx.AsyncClient(timeout=600.0) as client:
                async with client.stream(
                    "POST", url, json=body, headers=headers
                ) as resp:
                    async for chunk in resp.aiter_bytes():
                        yield chunk

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


def list_available_models(backend: str, base_url: str, api_key: str) -> None:
    """Fetch and print models available on the selected backend."""
    headers = {"Authorization": f"Bearer {api_key}"}

    if backend == "parcc":
        url = f"{base_url}/model/info"
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(url, headers=headers)
            resp.raise_for_status()
            data = resp.json().get("data", [])

        if not data:
            print("No models returned by litellm /v1/model/info.")
            return

        rows = []
        for entry in data:
            name = entry.get("model_name", "?")
            info = entry.get("model_info", {}) or {}
            in_cost = info.get("input_cost_per_token")
            out_cost = info.get("output_cost_per_token")
            max_in = info.get("max_input_tokens")
            rows.append((name, in_cost, out_cost, max_in))

        # de-dupe while preserving order (some model_names appear multiple
        # times, e.g. load-balanced aliases pointing at the same backend)
        seen = set()
        deduped = []
        for row in rows:
            if row[0] not in seen:
                seen.add(row[0])
                deduped.append(row)
        deduped.sort(key=lambda r: r[0])

        name_w = max(len(r[0]) for r in deduped) + 2
        print(
            f"{'model_name':<{name_w}}{'input $/tok':<14}{'output $/tok':<14}{'max_input_tokens':<16}"
        )
        for name, in_cost, out_cost, max_in in deduped:
            in_str = f"{in_cost:.2e}" if in_cost is not None else "-"
            out_str = f"{out_cost:.2e}" if out_cost is not None else "-"
            max_str = str(max_in) if max_in is not None else "-"
            print(f"{name:<{name_w}}{in_str:<14}{out_str:<14}{max_str:<16}")

    else:  # openai
        url = f"{base_url}/models"
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(url, headers=headers)
            resp.raise_for_status()
            data = resp.json().get("data", [])

        if not data:
            print("No models returned by OpenAI /v1/models.")
            return

        names = sorted(entry.get("id", "?") for entry in data)
        name_w = max(len(n) for n in names) + 2
        print(f"{'model_id':<{name_w}}")
        for name in names:
            print(f"{name:<{name_w}}")


def main(args: Args) -> None:
    base_url, api_key = _resolve_backend(args.backend)

    if args.list_models:
        list_available_models(args.backend, base_url, api_key)
        return

    if not args.model:
        raise RuntimeError("--model is required unless --list-models is set")

    app = _build_app(args, base_url, api_key)

    log_handle: int | None = None
    if args.log_file:
        log_handle = os.open(
            args.log_file, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644
        )
        os.dup2(log_handle, sys.stdout.fileno())
        os.dup2(log_handle, sys.stderr.fileno())

    print(
        f"Serving '{args.model}' via backend='{args.backend}' on "
        f"http://{args.host}:{args.port}  (-> {base_url})"
    )

    try:
        # uvicorn.run already installs SIGINT/SIGTERM handlers for graceful
        # shutdown; unlike the vLLM launcher, there's no child process here to
        # forward signals to -- this process *is* the server.
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        if log_handle is not None:
            os.close(log_handle)


if __name__ == "__main__":
    main(tyro.cli(Args))
