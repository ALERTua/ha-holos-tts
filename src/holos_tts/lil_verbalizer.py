"""
Verbalizer: the ONNX graphs of lilnormalizer-uk. A tagger finds the spans to read, and a decoder writes only them.

The runner follows ``lilnormalizer/onnx_infer.py`` of https://github.com/skypro1111/lilnormalizer-uk
(MIT License, Copyright (c) 2026 Serhii Kravchenko).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from huggingface_hub import hf_hub_download

from .engine import execution_providers, require_cuda, session_options
from .text import halve_for_verbalizer

if TYPE_CHECKING:
    from collections.abc import Sequence

LOG = logging.getLogger(__name__)

MODEL_REPO = "skypro1111/lilnormalizer-uk"
MODEL_REVISION = "a9e6f5febef5d05157d62aeaf80ed19bdbb4121e"
CONFIG_FILE = "onnx/config.json"
GRAPH_FILES = ("onnx/encoder.onnx", "onnx/spans.onnx", "onnx/decoder_step.onnx")
BOS_ID = 1
EOS_ID = 2
# each character that the vocabulary lacks goes in as its UTF-8 bytes, one token for each byte
BYTE0_ID = 4
FIRST_CHAR_ID = BYTE0_ID + 256
# the model saw at most this many characters at once
MAX_CHARS = 320
# the tags of a BIOES chain over the characters
OUTSIDE, BEGIN, INSIDE, END, SINGLE = range(5)
# the decoder gets two conditioning steps before BOS
PREFIX_STEPS = 2


@dataclass(frozen=True)
class Span:
    """A run of characters ``start:end`` of the text, in characters and in tokens."""

    start: int
    end: int
    token_start: int
    token_end: int


class Vocabulary:
    """The characters of the model, with the UTF-8 byte tokens for each other character."""

    def __init__(self, chars: str) -> None:
        self._chars = chars
        self._ids = {char: FIRST_CHAR_ID + index for index, char in enumerate(chars)}

    def encode(self, text: str) -> tuple[list[int], list[int]]:
        """Return the token ids, and for each token the index of its character."""
        ids: list[int] = []
        offsets: list[int] = []
        for index, char in enumerate(text):
            token = self._ids.get(char)
            pieces = [token] if token is not None else [BYTE0_ID + byte for byte in char.encode()]
            ids.extend(pieces)
            offsets.extend([index] * len(pieces))

        return ids, offsets

    def decode(self, ids: Sequence[int]) -> str:
        """Return the text of ``ids`` up to EOS. A run of byte tokens decodes as UTF-8."""
        text: list[str] = []
        pending = bytearray()
        for token in ids:
            if token == EOS_ID:
                break

            if BYTE0_ID <= token < FIRST_CHAR_ID:
                pending.append(token - BYTE0_ID)
                continue

            text.append(pending.decode(errors="replace"))
            pending.clear()
            if token >= FIRST_CHAR_ID:
                text.append(self._chars[token - FIRST_CHAR_ID])

        text.append(pending.decode(errors="replace"))
        return "".join(text)


def viterbi(emissions: np.ndarray, crf: tuple[np.ndarray, np.ndarray, np.ndarray]) -> list[int]:
    """Return the best tag path for ``emissions`` (tokens, tags) and the CRF transition, start and end scores."""
    transitions, start, end = crf
    tags = transitions.shape[0]
    score = start + emissions[0]
    back: list[np.ndarray] = []
    for emission in emissions[1:]:
        candidates = score[:, None] + transitions
        best = candidates.argmax(axis=0)
        score = candidates[best, np.arange(tags)] + emission
        back.append(best)

    path = [int((score + end).argmax())]
    for best in reversed(back):
        path.append(int(best[path[-1]]))

    return path[::-1]


def spans_from_tags(tags: Sequence[int]) -> list[tuple[int, int]]:
    """Return the token runs ``start:end`` of a BIOES tag list. A run without its end tag drops out."""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for index, tag in enumerate(tags):
        if tag == SINGLE:
            spans.append((index, index + 1))
            start = None
        elif tag == BEGIN:
            start = index
        elif tag == END and start is not None:
            spans.append((start, index + 1))
            start = None
        elif tag == OUTSIDE:
            start = None

    return spans


def splice(text: str, spans: Sequence[tuple[Span, str]]) -> str:
    """Replace each span by its words, from the end of the text, so the earlier offsets stay valid."""
    for span, words in sorted(spans, key=lambda item: item[0].start, reverse=True):
        text = text[: span.start] + words + text[span.end :]

    return text


class LilVerbalizer:
    """Rewrite one sentence with its numbers, symbols and Latin words as Ukrainian words."""

    def __init__(
        self,
        device: str = "cpu",
        threads: int = 0,
        cache_dir: Path | None = None,  # noqa: ARG002 - the signature of Verbalizer
    ) -> None:
        import onnxruntime as ort  # noqa: PLC0415

        LOG.info("Loading the lilnormalizer verbalizer model on %s", device)
        config_path = hf_hub_download(MODEL_REPO, CONFIG_FILE, revision=MODEL_REVISION)
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self._vocabulary = Vocabulary(config["vocab_chars"])
        crf = config["crf"]
        self._crf = (
            np.asarray(crf["trans"], dtype=np.float32),
            np.asarray(crf["start"], dtype=np.float32),
            np.asarray(crf["end"], dtype=np.float32),
        )
        self._context = int(config["ctx"])
        self._layers = int(config["dec_layers"])
        self._heads = int(config["heads"])
        self._head_size = int(config["dh"])
        self._width = int(config["d"])
        self._max_decode = int(config["max_decode"])

        options = session_options(ort, threads, cpu=device == "cpu")
        providers = execution_providers(ort, device)
        # the outputs of these graphs are dense arrays, so the sessions skip the SparseTensor case of the stubs
        sessions: list[Any] = [
            ort.InferenceSession(
                hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION), options, providers=providers
            )
            for name in GRAPH_FILES
        ]
        if device == "cuda":
            for session in sessions:
                require_cuda(session, "VERBALIZER_DEVICE", "verbalizer")

        self._encoder, self._spans, self._decoder = sessions

    def __call__(self, text: str) -> str:
        """Return ``text`` with its numbers, symbols and Latin words written as words."""
        text = text.strip()
        if len(text) <= MAX_CHARS:
            return self._normalize(text)

        parts = halve_for_verbalizer(text)
        if len(parts) == 1:
            return self._normalize(text)

        return " ".join(self(part) for part in parts)

    def _normalize(self, text: str) -> str:
        if not text:
            return ""

        ids, offsets = self._vocabulary.encode(text)
        ids_array = np.asarray([ids], dtype=np.int64)
        mask = np.ones_like(ids_array, dtype=bool)
        hidden, emissions = self._encoder.run(None, {"ids": ids_array, "mask": mask})
        spans = [
            Span(offsets[start], min(offsets[end - 1] + 1, len(text)), start, end)
            for start, end in spans_from_tags(viterbi(emissions[0], self._crf))
        ]
        if not spans:
            return text

        words = self._decode(spans, hidden, mask)
        return splice(text, list(zip(spans, words, strict=True)))

    def _step(
        self, tokens: np.ndarray, state: dict[str, Any], *, position: int, prefix: np.ndarray | None = None
    ) -> Any:
        """Run one decoder step for each active span; ``prefix`` is a conditioning vector instead of a token."""
        past_k, past_v = state["past_k"], state["past_v"]
        return self._decoder.run(
            None,
            {
                "tok_id": tokens,
                "prefix_vec": prefix if prefix is not None else np.zeros((len(tokens), self._width), np.float32),
                "use_prefix": np.asarray([prefix is not None]),
                "pos": np.asarray([position], dtype=np.int64),
                "past_k": past_k,
                "past_v": past_v,
                # the first step has no past, and its past tensors hold one dummy position
                "past_valid": np.full((past_k.shape[3],), position > 0),
                "cross_k": state["cross_k"],
                "cross_v": state["cross_v"],
                "mem_mask": state["mem_mask"],
            },
        )

    def _decode(self, spans: list[Span], hidden: np.ndarray, mask: np.ndarray) -> list[str]:
        """Return the words of each span: greedy decoding of all spans together, each until its EOS."""
        count, length = len(spans), hidden.shape[1]
        window = max(
            min(length, span.token_end + self._context) - max(0, span.token_start - self._context) for span in spans
        )
        outputs = self._spans.run(
            None,
            {
                "hidden": hidden,
                "mask": mask,
                "sb": np.zeros(count, dtype=np.int64),
                "ss": np.asarray([span.token_start for span in spans], dtype=np.int64),
                "se": np.asarray([span.token_end for span in spans], dtype=np.int64),
                "win_w": np.asarray([window], dtype=np.int64),
            },
        )
        prefix, mem_mask, cross_k, cross_v = outputs[6:10]
        empty = np.zeros((self._layers, count, self._heads, 1, self._head_size), dtype=np.float32)
        state = {"past_k": empty, "past_v": empty, "cross_k": cross_k, "cross_v": cross_v, "mem_mask": mem_mask}
        no_tokens = np.zeros(count, dtype=np.int64)
        for position in range(PREFIX_STEPS):
            _, keys, values = self._step(no_tokens, state, position=position, prefix=prefix[:, position, :])
            if position == 0:
                state["past_k"], state["past_v"] = keys, values
            else:
                state["past_k"] = np.concatenate([state["past_k"], keys], axis=3)
                state["past_v"] = np.concatenate([state["past_v"], values], axis=3)

        limits = [min(16 * (span.token_end - span.token_start) + 32, self._max_decode) for span in spans]
        active = list(range(count))
        tokens = np.full(count, BOS_ID, dtype=np.int64)
        words: list[list[int]] = [[] for _ in spans]
        position = PREFIX_STEPS
        while active:
            logits, keys, values = self._step(tokens, state, position=position)
            state["past_k"] = np.concatenate([state["past_k"], keys], axis=3)
            state["past_v"] = np.concatenate([state["past_v"], values], axis=3)
            step = position - PREFIX_STEPS
            best = logits.argmax(axis=-1)
            keep = [
                row for row, span_index in enumerate(active) if step < limits[span_index] and int(best[row]) != EOS_ID
            ]
            for row in keep:
                words[active[row]].append(int(best[row]))

            if len(keep) < len(active):
                rows = np.asarray(keep, dtype=np.int64)
                for name in ("past_k", "past_v", "cross_k", "cross_v"):
                    state[name] = state[name][:, rows]
                state["mem_mask"] = state["mem_mask"][rows]
                active = [active[row] for row in keep]

            tokens = best[keep].astype(np.int64)
            position += 1

        return [self._vocabulary.decode(ids) for ids in words]
