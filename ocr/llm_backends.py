"""Vision-LLM backends with one interface: ``backend.generate(prompt, images, max_new_tokens) -> str``.

The interface matches ``ocr.vlm.VLM``, so ``ocr.transcribe`` / ``ocr.judge`` work with any of them.
A backend is chosen by a spec string ``<provider>:<model>``:

    anthropic:claude-opus-5-5          Claude via the Anthropic API   (ANTHROPIC_API_KEY)
    openai:gpt-5.1                     OpenAI                         (OPENAI_API_KEY)
    gemini:gemini-2.5-pro              Google, OpenAI-compatible API  (GEMINI_API_KEY)
    openrouter:qwen/qwen3-vl-235b...   OpenRouter                     (OPENROUTER_API_KEY)
    ollama:qwen2.5vl:7b                local Ollama server
    local:Qwen/Qwen3-VL-8B-Instruct    Hugging Face model on the local GPU (ocr.vlm.VLM)

Model names other than the Claude default are examples; use whatever the provider currently offers.
"""
import base64
import io
import os
import re
import threading
import time

from PIL import Image

# provider -> (base_url, env var with the key); used for OpenAI-compatible endpoints
OPENAI_COMPATIBLE = {
    "openai": (None, "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
}


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def encode_image(img: Image.Image, quality: int = 92) -> str:
    """Grayscale JPEG as base64: scans are b/w, and this keeps tiles far below the 5 MB API limit."""
    buf = io.BytesIO()
    img.convert("L").save(buf, format="JPEG", quality=quality)
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


def slug(spec: str) -> str:
    """File-system safe name for a backend spec (``anthropic:claude-opus-5-5`` -> ``anthropic_claude-opus-5-5``)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", spec).strip("_")


class _CallInfo:
    """Per-thread ``last_served_by`` / ``last_usage`` so one backend can be shared by worker threads."""

    def __init__(self):
        self._local = threading.local()

    @property
    def last_served_by(self):
        return getattr(self._local, "served_by", None)

    @last_served_by.setter
    def last_served_by(self, value):
        self._local.served_by = value

    @property
    def last_usage(self):
        return getattr(self._local, "usage", None)

    @last_usage.setter
    def last_usage(self, value):
        self._local.usage = value


class Refusal(RuntimeError):
    """The model declined the request; retrying the same input would not help."""


class AnthropicBackend(_CallInfo):
    """Claude through the official SDK. Streams (long outputs), adaptive thinking, effort configurable.

    Server-side refusal fallback is enabled: if Claude declines a page, the API re-runs it on a
    fallback model. ``last_served_by`` records which model actually answered, so such tiles can be
    told apart in the comparison.
    """

    max_side = 2576  # longest image edge the current Claude models accept without downscaling

    def __init__(self, model: str, effort: str = "medium"):
        import anthropic

        super().__init__()
        _load_env()
        self.spec = f"anthropic:{model}"
        self.model = model
        self.effort = effort
        self.client = anthropic.Anthropic(max_retries=5)

    def generate(self, prompt: str, images=(), max_new_tokens: int = 16000) -> str:
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": encode_image(im)}} for im in images]
        content.append({"type": "text", "text": prompt})
        with self.client.beta.messages.stream(
            model=self.model,
            max_tokens=max_new_tokens,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": content}],
        ) as stream:
            msg = stream.get_final_message()
        self.last_served_by = msg.model
        self.last_usage = {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}
        if msg.stop_reason == "refusal":
            raise Refusal(f"{self.model} refused: {getattr(msg.stop_details, 'category', None)}")
        text = "".join(b.text for b in msg.content if b.type == "text").strip()
        if msg.stop_reason == "max_tokens":
            text += "\n[TRUNCATED: max_tokens reached]"
        return text


class OpenAICompatibleBackend(_CallInfo):
    """OpenAI or any OpenAI-compatible endpoint (Gemini, OpenRouter, Ollama, vLLM, ...)."""

    max_side = 2576

    def __init__(self, provider: str, model: str, base_url: str = None, api_key_env: str = None):
        from openai import OpenAI

        super().__init__()
        _load_env()
        default_url, default_env = OPENAI_COMPATIBLE.get(provider, (None, None))
        key_env = api_key_env or default_env
        key = os.environ.get(key_env) if key_env else "unused"
        if key_env and not key:
            raise SystemExit(f"{provider}: set {key_env} in .env or the environment")
        self.spec = f"{provider}:{model}"
        self.provider = provider
        self.model = model
        self.client = OpenAI(base_url=base_url or default_url, api_key=key, max_retries=5)

    def generate(self, prompt: str, images=(), max_new_tokens: int = 16000) -> str:
        content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encode_image(im)}"}}
                   for im in images]
        content.append({"type": "text", "text": prompt})
        # OpenAI's reasoning models only accept max_completion_tokens; compatible servers expect max_tokens
        limit = {"max_completion_tokens" if self.provider == "openai" else "max_tokens": max_new_tokens}
        resp = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": content}], **limit)
        self.last_served_by = resp.model
        self.last_usage = None
        if resp.usage:
            self.last_usage = {"input_tokens": resp.usage.prompt_tokens, "output_tokens": resp.usage.completion_tokens}
        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        if choice.finish_reason == "length":
            text += "\n[TRUNCATED: max_tokens reached]"
        return text


class LocalBackend(_CallInfo):
    """Adapter for the local Hugging Face VLM (GPU)."""

    max_side = 2560

    def __init__(self, model: str, load_4bit: bool = False):
        from .vlm import VLM

        super().__init__()
        self.spec = f"local:{model}"
        self.vlm = VLM(model, load_4bit)
        self.model = model

    def generate(self, prompt: str, images=(), max_new_tokens: int = 4096) -> str:
        self.last_served_by = self.model
        return self.vlm.generate(prompt, list(images), max_new_tokens=max_new_tokens)


def make_backend(spec: str, effort: str = "medium", base_url: str = None):
    provider, _, model = spec.partition(":")
    if not model:
        raise SystemExit(f"backend spec must look like <provider>:<model>, got {spec!r}")
    if provider == "anthropic":
        return AnthropicBackend(model, effort)
    if provider == "local":
        return LocalBackend(model)
    if provider in OPENAI_COMPATIBLE or base_url:
        return OpenAICompatibleBackend(provider, model, base_url)
    raise SystemExit(f"unknown provider {provider!r} (anthropic, openai, gemini, openrouter, ollama, local)")


def with_retry(fn, tries: int = 3, wait: float = 10.0):
    """Retry a whole call a few times on top of the SDK retries (e.g. truncated streams)."""
    for i in range(tries):
        try:
            return fn()
        except Refusal:
            raise
        except Exception:  # noqa: BLE001 - re-raised after the last try
            if i == tries - 1:
                raise
            time.sleep(wait * (i + 1))
