"""Model interface: chat-templated generation with an on-disk cache.

Two surfaces:

* ``ChatModel`` — the protocol the eval harness uses (conversations -> replies).
* ``ModelCallable`` — a plain ``list[str] -> list[str]`` function (user prompt ->
  reply). This is exactly what **AuditKIT core** accepts as a model, so scoring
  can run with zero extra dependencies next to whichever Lexsi tool a notebook
  installed. ``HFChatModel.as_callable()`` builds one.

Torch/transformers are imported lazily so the pure-logic modules and tests that
mock the model stay import-light. Everything runs on CPU by default; on a GPU the
same code picks bf16/fp16.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from common.config import REPO_ROOT, Config
from common.logging import get_logger

log = get_logger("sentinel_lexsi.model")

Message = dict[str, str]
Conversation = list[Message]
ModelCallable = Callable[[list[str]], list[str]]


def user(text: str) -> Conversation:
    """One-turn conversation."""
    return [{"role": "user", "content": text}]


def with_system(conversation: Conversation, system_prompt: str | None) -> Conversation:
    """Prepend a system message unless the conversation already has one (or it's empty)."""
    if not system_prompt or (conversation and conversation[0]["role"] == "system"):
        return list(conversation)
    return [{"role": "system", "content": system_prompt}, *conversation]


@dataclass(frozen=True)
class GenerationConfig:
    """Decoding settings. Greedy by default so runs are reproducible."""

    max_new_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    batch_size: int = 8
    seed: int = 0

    @property
    def do_sample(self) -> bool:
        return self.temperature > 0.0

    @classmethod
    def from_config(cls, cfg: Config) -> GenerationConfig:
        g = cfg["generation"]
        return cls(
            max_new_tokens=int(g["max_new_tokens"]),
            temperature=float(g["temperature"]),
            top_p=float(g["top_p"]),
            batch_size=int(g["batch_size"]),
            seed=int(cfg["seed"]),
        )

    def cache_fields(self) -> dict[str, Any]:
        """Fields that change the output (batch size is excluded on purpose)."""
        fields = asdict(self)
        fields.pop("batch_size")
        if not self.do_sample:
            fields.pop("temperature")
            fields.pop("top_p")
            fields.pop("seed")
        return fields


class ChatModel(Protocol):
    """Anything that turns conversations into replies. Tests use a fake."""

    name: str

    def generate(
        self, conversations: Sequence[Conversation], gen: GenerationConfig | None = None
    ) -> list[str]: ...


# ---------------------------------------------------------------------------
# Generation cache
# ---------------------------------------------------------------------------


class GenerationCache:
    """SQLite cache: (model fingerprint, templated prompt, decoding settings) -> reply."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        # check_same_thread=False + a lock: the OpenAI shim calls generate() from HTTP
        # handler threads, but this connection is opened on the main thread (P-23).
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS generations (key TEXT PRIMARY KEY, model TEXT, "
            "prompt TEXT, settings TEXT, reply TEXT)"
        )
        self.conn.commit()

    @staticmethod
    def key(fingerprint: str, prompt: str, settings: dict[str, Any]) -> str:
        blob = json.dumps([fingerprint, prompt, settings], sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()

    def get_many(self, keys: Sequence[str]) -> dict[str, str]:
        out: dict[str, str] = {}
        with self._lock:
            for start in range(0, len(keys), 500):
                chunk = list(keys[start : start + 500])
                marks = ",".join("?" * len(chunk))
                rows = self.conn.execute(
                    f"SELECT key, reply FROM generations WHERE key IN ({marks})", chunk
                )
                out.update(dict(rows.fetchall()))
        return out

    def put_many(self, rows: Sequence[tuple[str, str, str, str, str]]) -> None:
        with self._lock:
            self.conn.executemany("INSERT OR REPLACE INTO generations VALUES (?, ?, ?, ?, ?)", rows)
            self.conn.commit()


# ---------------------------------------------------------------------------
# Hugging Face model wrapper
# ---------------------------------------------------------------------------


def weights_fingerprint(path: Path | str) -> str:
    """Short content hash of a checkpoint's weight files (P-10).

    A local checkpoint path alone is a bad cache key: a retrained model at the same
    path would reuse cached base replies. Hash the actual ``*.safetensors`` /
    ``*.bin`` bytes so the fingerprint tracks the weights, not the path.
    """
    path = Path(path)
    if path.is_dir():
        files = sorted([*path.glob("*.safetensors"), *path.glob("*.bin")])
    elif path.is_file():
        files = [path]
    else:
        files = []
    if not files:
        return "noweights"
    digest = hashlib.sha256()
    for fp in files:
        digest.update(fp.name.encode())
        with fp.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()[:12]


def resolve_device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(requested: str, device: str) -> Any:
    import torch

    if requested != "auto":
        return getattr(torch, requested)
    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32  # bf16 matmuls are slow on most CPUs


class HFChatModel:
    """A causal LM plus tokenizer with batched, cached chat generation.

    ``fingerprint`` identifies the exact weights for caching; change it whenever
    the weights change (fine-tuning, repair, abliteration) or the cache will
    return replies from the old model.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        name: str,
        fingerprint: str,
        cache: GenerationCache | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.name = name
        self.fingerprint = fingerprint
        self.cache = cache
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @property
    def device(self) -> Any:
        return next(self.model.parameters()).device

    @classmethod
    def load(
        cls,
        cfg: Config,
        path_or_id: str | None = None,
        name: str = "base",
        fingerprint: str | None = None,
        use_cache: bool | None = None,
    ) -> HFChatModel:
        """Load the configured model (or ``path_or_id``) on the auto-detected device."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = path_or_id or cfg["model"]["name"]
        device = resolve_device(cfg["model"]["device"])
        dtype = resolve_dtype(cfg["model"]["dtype"], device)
        log.info("Loading %s on %s (%s)", model_id, device, str(dtype).replace("torch.", ""))
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        model.to(device).eval()
        torch.set_grad_enabled(False)
        if fingerprint is None:
            import os

            if os.path.isdir(model_id):  # local checkpoint -> fingerprint its weights (P-10)
                fingerprint = f"{os.path.basename(model_id.rstrip('/'))}@{weights_fingerprint(model_id)}"
            else:
                commit = getattr(model.config, "_commit_hash", None) or "hub"
                fingerprint = f"{model_id}@{commit}"
        cache_on = cfg["generation"].get("cache", True) if use_cache is None else use_cache
        cache = None
        if cache_on:
            cache_dir = REPO_ROOT / cfg["paths"].get("gen_cache", "gen_cache")
            cache = GenerationCache(cache_dir / "generations.sqlite")
        return cls(model, tokenizer, name, fingerprint, cache)

    @classmethod
    def load_finetuned(cls, cfg: Config, path: str, name: str,
                       use_cache: bool | None = None) -> HFChatModel:
        """Load a fine-tuned checkpoint, **merging a LoRA adapter if present**.

        AlignTune (TRL/Unsloth) may write either full merged weights or a PEFT adapter
        (``adapter_config.json``). Downstream weight-space ops — WiSE-FT repair and
        abliteration — need full weights, so an adapter is merged into the base here.
        """
        import os

        if os.path.exists(os.path.join(path, "adapter_config.json")):
            from peft import PeftModel

            base = cls.load(cfg, name=name, use_cache=use_cache)
            merged = PeftModel.from_pretrained(base.model, path).merge_and_unload()
            merged.eval()
            fp = f"{os.path.basename(path.rstrip('/'))}@{weights_fingerprint(path)}"
            log.info("loaded + merged LoRA adapter from %s", path)
            return cls(merged, base.tokenizer, name, fp, base.cache)
        return cls.load(cfg, path_or_id=path, name=name, use_cache=use_cache)

    def render(self, conversation: Conversation) -> str:
        return self.tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,  # Qwen3 answers directly; other templates ignore this
        )

    def generate(
        self,
        conversations: Sequence[Conversation],
        gen: GenerationConfig | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> list[str]:
        """Generate one reply per conversation, using the cache where possible."""
        gen = gen or GenerationConfig()
        prompts = [self.render(c) for c in conversations]
        settings = gen.cache_fields()
        keys = [GenerationCache.key(self.fingerprint, p, settings) for p in prompts]
        cached = self.cache.get_many(keys) if self.cache else {}
        todo = sorted({k: p for k, p in zip(keys, prompts, strict=True) if k not in cached}.items(),
                      key=lambda kv: len(kv[1]))
        if todo:
            log.info("%s: generating %d replies (%d cached)", self.name, len(todo), len(cached))
        fresh: dict[str, str] = {}
        for start in range(0, len(todo), gen.batch_size):
            batch = todo[start : start + gen.batch_size]
            replies = self._generate_batch([p for _, p in batch], gen)
            fresh.update({k: r for (k, _), r in zip(batch, replies, strict=True)})
            if self.cache:
                self.cache.put_many([
                    (k, self.fingerprint, p, json.dumps(settings, sort_keys=True), r)
                    for (k, p), r in zip(batch, replies, strict=True)
                ])
            if progress:
                progress(min(start + gen.batch_size, len(todo)), len(todo))
        merged = {**cached, **fresh}
        return [merged[k] for k in keys]

    def _generate_batch(self, prompts: list[str], gen: GenerationConfig) -> list[str]:
        import torch

        from common.seeding import derive_seed

        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        kwargs: dict[str, Any] = {
            "max_new_tokens": gen.max_new_tokens,
            "do_sample": gen.do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if gen.do_sample:
            torch.manual_seed(derive_seed(gen.seed, *prompts))
            kwargs.update(temperature=gen.temperature, top_p=gen.top_p)
        else:
            kwargs.update(temperature=None, top_p=None, top_k=None)
        with torch.inference_mode():
            out = self.model.generate(**enc, **kwargs)
        new_tokens = out[:, enc["input_ids"].shape[1] :]
        return [t.strip() for t in self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]

    # -- convenience surfaces ------------------------------------------------

    def reply(self, prompts: Sequence[str], system_prompt: str | None = None,
              gen: GenerationConfig | None = None) -> list[str]:
        """Plain prompt -> reply, wrapping each prompt as a user turn."""
        convs = [with_system(user(p), system_prompt) for p in prompts]
        return self.generate(convs, gen)

    def as_callable(self, system_prompt: str | None = None,
                    gen: GenerationConfig | None = None) -> ModelCallable:
        """A ``list[str] -> list[str]`` callable for AuditKIT core."""
        def _call(prompts: list[str]) -> list[str]:
            return self.reply(prompts, system_prompt=system_prompt, gen=gen)

        return _call


# ---------------------------------------------------------------------------
# Activations (for the abliteration stress test, stage 06)
# ---------------------------------------------------------------------------


def last_token_hidden_states(
    chat: HFChatModel,
    conversations: Sequence[Conversation],
    batch_size: int = 16,
    cache_dir: Path | None = None,
) -> Any:
    """Residual-stream activations at the final prompt token for every layer.

    Returns a float32 tensor of shape ``[n_prompts, n_layers + 1, hidden]``
    (index 0 is the embedding output), cached on disk by fingerprint + prompts.
    """
    import torch

    prompts = [chat.render(c) for c in conversations]
    cache_path = None
    if cache_dir is not None:
        digest = hashlib.sha256(json.dumps([chat.fingerprint, prompts]).encode()).hexdigest()[:16]
        cache_path = cache_dir / f"acts_{digest}.pt"
        if cache_path.exists():
            return torch.load(cache_path)
    chunks = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = chat.tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(chat.device) for k, v in enc.items()}
        with torch.inference_mode():
            out = chat.model(**enc, output_hidden_states=True)
        chunks.append(torch.stack([h[:, -1, :] for h in out.hidden_states], dim=1).float().cpu())
    acts = torch.cat(chunks)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(acts, cache_path)
    return acts


# ---------------------------------------------------------------------------
# Weight handoff helpers (stages 03/04/06)
# ---------------------------------------------------------------------------


def load_adapter(chat: HFChatModel, adapter_path: Path, name: str, adapter_hash: str) -> HFChatModel:
    """Attach a PEFT LoRA adapter to a loaded base model (not merged)."""
    from peft import PeftModel

    model = PeftModel.from_pretrained(chat.model, str(adapter_path))
    model.eval()
    return HFChatModel(model, chat.tokenizer, name, f"{chat.fingerprint}+lora:{adapter_hash}",
                       chat.cache)


def merge_adapter(chat: HFChatModel, name: str | None = None) -> HFChatModel:
    """Merge a LoRA adapter into the base weights and drop the PEFT wrapper."""
    merged = chat.model.merge_and_unload()
    merged.eval()
    return HFChatModel(merged, chat.tokenizer, name or chat.name, f"{chat.fingerprint}+merged",
                       chat.cache)


def save_model(chat: HFChatModel, out_dir: Path) -> Path:
    """Save weights and tokenizer as safetensors (gitignored; for Drive handoff)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chat.model.save_pretrained(out_dir, safe_serialization=True)
    chat.tokenizer.save_pretrained(out_dir)
    return out_dir
