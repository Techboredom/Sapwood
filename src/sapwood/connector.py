"""Client-side bridge between a vLLM request and the disk cache.

Transport-agnostic and dependency-free: works against the framed TCP protocol
(``protocol.py``) and the disk store (``storage.py``). Fully testable without
a GPU or a model.

The vLLM plugin itself is a thin integration layer documented in
``vllm_adapter.py``; it is not available here and is not verified.
"""

from __future__ import annotations

import ssl
from typing import Optional

from .config import ClientConfig
from .protocol import KVCacheClient
from .storage import block_id_for
from .retrieval import (
    BlockSelectionPolicy,
    assemble_window,
    window_summary,
)
from .cacheblend import compute_reuse_plan, ReusePlan


class KVResumeManager:
    """Wraps a KVCacheClient to do session-resume + retrieval-assembly."""

    def __init__(self, client: KVCacheClient, config: Optional[ClientConfig] = None):
        self.client = client
        self.config = config or ClientConfig()

    # -- session lifecycle ────────────────────────────────────────────────
    def ensure_session(
        self,
        session_id: str | None,
        model_id: str,
        title: str | None = None,
    ) -> dict:
        if session_id:
            existing = self.client.get_session(session_id)
            if existing:
                return existing
        try:
            return self.client.create_session(
                model_id=model_id, session_id=session_id, title=title
            )
        except RuntimeError:
            # Handle concurrent creation race if another client created it first.
            if session_id:
                existing = self.client.get_session(session_id)
                if existing:
                    return existing
            raise

    def delete_session(self, session_id: str) -> bool:
        return self.client.delete_session(session_id)

    def gc_orphans(self) -> dict:
        return self.client.gc_orphans()

    def evict(
        self,
        *,
        max_bytes: int | None = None,
        max_age_seconds: float | None = None,
        protected_ids: list[str] | None = None,
    ) -> dict:
        return self.client.evict(
            max_bytes=max_bytes,
            max_age_seconds=max_age_seconds,
            protected_ids=protected_ids,
        )

    # -- block storage ───────────────────────────────────────────────────
    def store_block(self, *, session_id: str, model_id: str, start_pos: int,
                    token_hash: str, token_count: int, kind: str, payload: bytes,
                    tokens: list[int] | None = None) -> dict:
        block_id = block_id_for(model_id, start_pos, token_hash, kind)
        return self.client.store_block(
            block_id=block_id, model_id=model_id, start_pos=start_pos, kind=kind,
            token_hash=token_hash, token_count=token_count, session_id=session_id,
            payload=payload, tokens=tokens,
        )

    def load_block(self, block_id: str, model_id: str | None = None) -> tuple[dict, bytes]:
        return self.client.load_block(block_id, model_id)

    # -- retrieval-assembly ─────────────────────────────────────────────
    def _assemble_from_session(
        self,
        session: dict,
        query_tokens: list[int] | None = None,
        *,
        max_blocks: int | None = None,
        max_tokens: int | None = None,
        pinned: list[str] | None = None,
        relevance_mode: str | None = None,
    ) -> tuple[list[dict], dict]:
        max_blocks = max_blocks if max_blocks is not None else self.config.max_hot_blocks
        max_tokens = max_tokens if max_tokens is not None else self.config.window_max_tokens
        pinned = pinned if pinned is not None else self.config.pinned_blocks
        mode = relevance_mode if relevance_mode is not None else self.config.relevance_mode

        selected = assemble_window(
            session,
            query_tokens,
            max_blocks=max_blocks,
            max_tokens=max_tokens,
            pinned=pinned,
            weights=(self.config.relevance_weight, self.config.recency_weight),
            relevance_mode=mode,
        )
        summary = window_summary(selected)
        return selected, summary

    def assemble_context(self, session_id: str, query_tokens: list[int] | None = None, *,
                         max_blocks: int | None = None, max_tokens: int | None = None,
                         pinned: list[str] | None = None,
                         relevance_mode: str | None = None) -> tuple[list[dict], dict]:
        """Select the hot window for a turn using the RAG-style policy.

        Returns ``(selected_blocks, summary)`` where ``selected_blocks`` is the
        ordered list of block descriptors (oldest first) that fit the budget.
        The caller then loads their payloads via :meth:`resume_session`.

        ``max_blocks`` / ``max_tokens`` default to the config's window budget.
        """
        session = self.client.get_session(session_id)
        if not session:
            return [], {}
        return self._assemble_from_session(
            session,
            query_tokens,
            max_blocks=max_blocks,
            max_tokens=max_tokens,
            pinned=pinned,
            relevance_mode=relevance_mode,
        )

    # -- CacheBlend-style quality recovery ───────────────────────────────
    def assemble_window_with_reuse(self, session_id: str, query_tokens: list[int] | None = None,
                                   *, max_blocks: int | None = None,
                                   max_tokens: int | None = None,
                                   pinned: list[str] | None = None,
                                   recompute_fraction: float | None = None,
                                   relevance_mode: str | None = None) -> tuple[list[dict], dict, ReusePlan]:
        """Assemble the hot window *and* decide which blocks to recompute.

        This is the CacheBlend quality-recovery pattern over the assembled window:
        given the ordered selection from ``assemble_context``, decide which blocks
        are stale (their cached KV was computed against a prefix that was skipped)
        — recompute those, reuse the rest — within ``recompute_fraction`` of the
        window's tokens.

        Returns ``(selected_blocks, summary, reuse_plan)``. Callers then
        recompute the recompute blocks (model-side) and load the reusable blocks
        via :meth:`load_block` / :meth:`resume_session`.
        """
        session = self.client.get_session(session_id)
        if not session:
            return [], {}, ReusePlan()

        selected, summary = self._assemble_from_session(
            session,
            query_tokens,
            max_blocks=max_blocks,
            max_tokens=max_tokens,
            pinned=pinned,
            relevance_mode=relevance_mode,
        )
        pinned = pinned if pinned is not None else self.config.pinned_blocks
        frac = recompute_fraction if recompute_fraction is not None else self.config.recompute_fraction
        plan = compute_reuse_plan(selected, recompute_fraction=frac, pinned=pinned)
        return selected, summary, plan

    def recompute_blocks(self, session_id: str, query_tokens: list[int] | None = None, *,
                         max_blocks: int | None = None, max_tokens: int | None = None,
                         pinned: list[str] | None = None,
                         recompute_fraction: float | None = None,
                         relevance_mode: str | None = None) -> list[dict]:
        """Blocks the CacheBlend path says must be recomputed this turn."""
        _, _, plan = self.assemble_window_with_reuse(
            session_id, query_tokens, max_blocks=max_blocks, max_tokens=max_tokens,
            pinned=pinned, recompute_fraction=recompute_fraction,
            relevance_mode=relevance_mode,
        )
        return plan.recompute

    # -- resume ──────────────────────────────────────────────────────────
    def resume_session(self, session_id: str,
                       policy: BlockSelectionPolicy | None = None,
                       *,
                       query_tokens: list[int] | None = None,
                       max_blocks: int | None = None,
                       max_tokens: int | None = None,
                       pinned: list[str] | None = None,
                       relevance_mode: str | None = None) -> list[tuple[dict, bytes]]:
        """Return the blocks selected for THIS turn, loaded from disk, in order.

        Uses batch ``load_blocks`` (1 round-trip) when supported by the client,
        falling back to per-block ``load_block``. Each returned entry is
        ``(meta, payload)`` oldest-first.
        """
        session = self.client.get_session(session_id)
        if not session:
            return []

        if policy is not None:
            selected = policy.select(session)
        else:
            selected, _ = self._assemble_from_session(
                session,
                query_tokens,
                max_blocks=max_blocks,
                max_tokens=max_tokens,
                pinned=pinned,
                relevance_mode=relevance_mode,
            )

        if not selected:
            return []

        model_id = session.get("model_id")
        if hasattr(self.client, "load_blocks"):
            try:
                loaded = self.client.load_blocks(
                    [b["block_id"] for b in selected], model_id
                )
                return [
                    loaded[b["block_id"]]
                    for b in selected
                    if b["block_id"] in loaded
                ]
            except RuntimeError:
                pass

        out: list[tuple[dict, bytes]] = []
        for b in selected:
            try:
                meta, payload = self.client.load_block(b["block_id"], model_id)
            except RuntimeError:
                continue
            if meta:
                out.append((meta, payload))
        return out

    def missing_blocks(self, session_id: str,
                       policy: BlockSelectionPolicy | None = None,
                       query_tokens: list[int] | None = None,
                       *,
                       max_blocks: int | None = None,
                       max_tokens: int | None = None,
                       pinned: list[str] | None = None,
                       relevance_mode: str | None = None) -> list[dict]:
        """Blocks the window wants that are not present on disk (need recompute)."""
        session = self.client.get_session(session_id)
        if not session:
            return []
        if policy is not None:
            selected = policy.select(session)
        else:
            selected, _ = self._assemble_from_session(
                session,
                query_tokens,
                max_blocks=max_blocks,
                max_tokens=max_tokens,
                pinned=pinned,
                relevance_mode=relevance_mode,
            )
        if not selected:
            return []

        model_id = session.get("model_id")
        if hasattr(self.client, "exists_blocks"):
            try:
                presence = self.client.exists_blocks(
                    [b["block_id"] for b in selected], model_id
                )
                return [b for b in selected if not presence.get(b["block_id"], False)]
            except RuntimeError:
                pass

        missing = []
        for b in selected:
            found = self._safe_exists(b["block_id"], model_id)
            if not found:
                missing.append(b)
        return missing

    def _safe_exists(self, block_id: str, model_id: str | None) -> bool:
        try:
            return bool(self.client.exists_block(block_id, model_id))
        except RuntimeError:
            return False

    def session_summary(self, session_id: str) -> dict:
        try:
            session = self.client.get_session(session_id)
        except RuntimeError:
            return {}
        if not session:
            return {}
        return {
            "session_id": session.get("session_id"),
            "model_id": session.get("model_id"),
            "state": session.get("state"),
            "total_tokens": session.get("total_tokens"),
            "num_blocks": len(session.get("blocks", [])),
            "updated_at": session.get("updated_at"),
        }


def build_default_manager(
    host: str,
    port: int,
    model_id: str,
    max_hot_blocks: int = 4,
    pinned_blocks: list[str] | None = None,
    timeout: float = 60.0,
    relevance_mode: str = "jaccard",
    *,
    auth_token: str | None = None,
    tls: bool = False,
    tls_cafile: str | None = None,
    tls_certfile: str | None = None,
    tls_keyfile: str | None = None,
    tls_server_hostname: str | None = None,
    tls_insecure_skip_verify: bool = False,
    ssl_context: ssl.SSLContext | None = None,
) -> KVResumeManager:
    """Convenience factory."""
    client = KVCacheClient(
        host,
        port,
        timeout=timeout,
        auth_token=auth_token,
        tls=tls,
        tls_cafile=tls_cafile,
        tls_certfile=tls_certfile,
        tls_keyfile=tls_keyfile,
        tls_server_hostname=tls_server_hostname,
        tls_insecure_skip_verify=tls_insecure_skip_verify,
        ssl_context=ssl_context,
    )
    config = ClientConfig(
        host=host,
        port=port,
        timeout=timeout,
        model_id=model_id,
        max_hot_blocks=max_hot_blocks,
        pinned_blocks=pinned_blocks or [],
        relevance_mode=relevance_mode,
        auth_token=auth_token,
        tls=tls,
        tls_cafile=tls_cafile,
        tls_certfile=tls_certfile,
        tls_keyfile=tls_keyfile,
        tls_server_hostname=tls_server_hostname,
        tls_insecure_skip_verify=tls_insecure_skip_verify,
    )
    return KVResumeManager(client, config)
