"""
Verbalizer: the float32 ONNX graph of gemma-3-270m-uk-verbalizer, greedy, with each digit token banned.

Its pruned ``tokenizer.model`` gives the ids of ``tokenizer.json``, so neither tokenizers nor transformers is needed.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

import numpy as np
from huggingface_hub import hf_hub_download

from .engine import execution_providers, require_cuda, session_options

if TYPE_CHECKING:
    from pathlib import Path

LOG = logging.getLogger(__name__)

MODEL_REPO = "skypro1111/gemma-3-270m-uk-verbalizer"
MODEL_REVISION = "6771e190c394f4d83080650a1c4497be53264b97"
MODEL_FILE = "onnx/model.onnx"
TOKENIZER_FILE = "tokenizer.model"
PAD_ID = 0
EOS_ID = 1
BOS_ID = 2
UNKNOWN_ID = 3
START_OF_TURN_ID = 6
END_OF_TURN_ID = 7
END_IDS = frozenset({EOS_ID, END_OF_TURN_ID})
# sentencepiece writes these pieces as text, and the model card decodes without them
SPECIAL_IDS = frozenset({PAD_ID, EOS_ID, BOS_ID, UNKNOWN_ID, START_OF_TURN_ID, END_OF_TURN_ID})
MAX_NEW_TOKENS = 192
PAST_PREFIX = "past_key_values"
PRESENT_PREFIX = "present"

# The model counts repeated digits badly ("000000" gives four zeros), so a bare identifier skips the model
SPELL_DIGITS_FROM = 7
_DIGIT_WORDS = ("нуль", "один", "два", "три", "чотири", "п'ять", "шість", "сім", "вісім", "дев'ять")
_BARE_NUMBER = re.compile(r"\s*([0-9]+)\s*")

# The model reads a long amount better in groups of three. A letter, a digit or one of these marks next to the
# number makes it a part of a code, a date, a time or a path, and "№" before it makes it a number of a document.
_GLUE = r"\w:/.\-"
_FREE_BEFORE = rf"(?<![{_GLUE}№])"
_FREE_AFTER = rf"(?![{_GLUE}])"
_LONG_AMOUNT = re.compile(rf"{_FREE_BEFORE}([0-9]{{10,13}}){_FREE_AFTER}")
_SPACED_NUMBER = re.compile(rf"{_FREE_BEFORE}([0-9]{{1,4}}(?: [0-9]{{1,4}})+){_FREE_AFTER}")
EVEN_GROUP_DIGITS = (5, 15)
# words of a card, an account, a phone or a document: such a sentence reads its numbers in its own way
NOT_AN_AMOUNT_WORDS = (
    r"картк",
    r"карта",
    r"cvv",
    r"iban",
    r"айбан",
    r"на рахунок",
    r"телефон",
    r"дзвон",
    r"код\b",
    r"паспорт",
    r"ідентифікатор",
    r"імей",
    r"imei",
)
_NOT_AN_AMOUNT = re.compile("|".join(NOT_AN_AMOUNT_WORDS), re.IGNORECASE)


def spell_bare_number(text: str) -> str | None:
    """Return the digits of a bare identifier as words: 7 or more digits, or a leading zero. Else return None."""
    match = _BARE_NUMBER.fullmatch(text)
    if match is None:
        return None

    digits = match[1]
    if len(digits) >= SPELL_DIGITS_FROM or (len(digits) > 1 and digits[0] == "0"):
        return " ".join(_DIGIT_WORDS[int(digit)] for digit in digits)

    return None


def _groups_of_three(digits: str) -> str:
    head = len(digits) % 3 or 3
    return " ".join([digits[:head], *(digits[start : start + 3] for start in range(head, len(digits), 3))])


def _is_code(digits: str) -> bool:
    """Tell if a leading zero or the country code 380 marks the number as a phone number or a code."""
    return digits.startswith(("0", "380"))


def _even_thousands(match: re.Match[str]) -> str:
    number = match[1]
    groups = number.split(" ")
    digits = number.replace(" ", "")
    is_card = len(groups) >= 3 and all(len(group) == 4 for group in groups)  # noqa: PLR2004 - groups of a card
    is_even = len(groups[0]) <= 3 and all(len(group) == 3 for group in groups[1:])  # noqa: PLR2004 - thousands
    low, high = EVEN_GROUP_DIGITS
    if is_card or is_even or _is_code(digits) or not low <= len(digits) <= high:
        return number

    return _groups_of_three(digits)


def group_big_numbers(text: str) -> str:
    """Put spaces between the thousands of an amount: a run of 10 to 13 digits, or a number with uneven groups."""
    if _NOT_AN_AMOUNT.search(text):
        return text

    text = _LONG_AMOUNT.sub(lambda match: match[1] if _is_code(match[1]) else _groups_of_three(match[1]), text)
    return _SPACED_NUMBER.sub(_even_thousands, text)


class _Decoder:
    """Greedy decoding of the ONNX graph with its key-value cache."""

    def __init__(self, session: Any, banned: np.ndarray) -> None:
        self._session = session
        self._input_shapes = {node.name: node.shape for node in session.get_inputs()}
        self._past_names = [name for name in self._input_shapes if name.startswith(PAST_PREFIX)]
        self._output_names = [node.name for node in session.get_outputs()]
        self._banned = banned

    def _empty_past(self) -> dict[str, np.ndarray]:
        # the batch axis is 1, and the sequence axis is empty before the prompt
        return {
            name: np.zeros(
                [1 if axis == 0 else size if isinstance(size, int) else 0 for axis, size in enumerate(shape)],
                dtype=np.float32,
            )
            for name, shape in ((name, self._input_shapes[name]) for name in self._past_names)
        }

    def __call__(self, prompt: list[int]) -> tuple[list[int], bool]:
        """Return the new tokens, and whether the model ended the output before ``MAX_NEW_TOKENS``."""
        past = self._empty_past()
        step = prompt
        length = 0
        tokens: list[int] = []
        for _ in range(MAX_NEW_TOKENS):
            length += len(step)
            feeds = {
                "input_ids": np.array([step], dtype=np.int64),
                "attention_mask": np.ones((1, length), dtype=np.int64),
                **past,
            }
            results = dict(zip(self._output_names, self._session.run(None, feeds), strict=True))
            logits = results["logits"][0, -1].astype(np.float32)
            logits[self._banned] = -np.inf
            token = int(np.argmax(logits))
            if token in END_IDS:
                return tokens, True

            tokens.append(token)
            past = {name: results[name.replace(PAST_PREFIX, PRESENT_PREFIX, 1)] for name in self._past_names}
            step = [token]

        return tokens, False


class GemmaVerbalizer:
    """Rewrite one sentence with its numbers, symbols and Latin words as Ukrainian words."""

    def __init__(
        self,
        device: str = "cpu",
        threads: int = 0,
        cache_dir: Path | None = None,  # noqa: ARG002 - the signature of Verbalizer
    ) -> None:
        import onnxruntime as ort  # noqa: PLC0415
        import sentencepiece  # noqa: PLC0415

        LOG.info("Loading the gemma verbalizer model on %s", device)
        providers = execution_providers(ort, device)
        tokenizer = hf_hub_download(MODEL_REPO, TOKENIZER_FILE, revision=MODEL_REVISION)
        self._sp = sentencepiece.SentencePieceProcessor(model_file=tokenizer)
        banned = [
            piece_id
            for piece_id in range(self._sp.get_piece_size())
            if any(char.isdigit() for char in self._sp.id_to_piece(piece_id))
        ]
        session = ort.InferenceSession(
            hf_hub_download(MODEL_REPO, MODEL_FILE, revision=MODEL_REVISION),
            session_options(ort, threads, cpu=device == "cpu"),
            providers=providers,
        )
        if device == "cuda":
            require_cuda(session, "VERBALIZER_DEVICE", "verbalizer")

        self._decode = _Decoder(session, np.array(banned, dtype=np.int64))
        self._prompt_end = [END_OF_TURN_ID, *self._sp.encode("\n"), START_OF_TURN_ID, *self._sp.encode("model\n")]

    def __call__(self, text: str) -> str:
        """Return ``text`` with its numbers, symbols and Latin words written as words."""
        text = text.strip()
        if not text:
            return ""

        spelled = spell_bare_number(text)
        if spelled is not None:
            return spelled

        prompt = [BOS_ID, START_OF_TURN_ID, *self._sp.encode(f"user\n{group_big_numbers(text)}"), *self._prompt_end]
        tokens, complete = self._decode(prompt)
        if not complete:
            LOG.warning("The verbalizer reached its limit of %s tokens for %r", MAX_NEW_TOKENS, text)

        return self._sp.decode([token for token in tokens if token not in SPECIAL_IDS]).strip()
