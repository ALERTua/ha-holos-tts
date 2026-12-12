import itertools
import json

import numpy as np
import onnxruntime as ort
import pytest

from holos_tts import lil_verbalizer
from holos_tts.lil_verbalizer import (
    LilVerbalizer,
    Span,
    Vocabulary,
    spans_from_tags,
    splice,
    viterbi,
)

# the ids and the tags of the model, written out so that a wrong constant in the module fails the tests
BOS, EOS, BYTE0, FIRST_CHAR = 1, 2, 4, 260
O, B, I, E, S = range(5)  # noqa: E741 - the names of the BIOES tags
CHARS = " .,:абвдеиклмнопрстуцяшіїь'0123456789"
LAYERS, HEADS, HEAD_SIZE, WIDTH = 2, 1, 2, 4
REVISION = "a9e6f5febef5d05157d62aeaf80ed19bdbb4121e"


def test_a_known_character_is_one_token_and_another_is_its_utf8_bytes():
    vocabulary = Vocabulary("аб")

    ids, offsets = vocabulary.encode("бє а")

    # "є" is two bytes (d1 94), and the space is one byte (20)
    assert ids == [FIRST_CHAR + 1, BYTE0 + 0xD1, BYTE0 + 0x94, BYTE0 + 0x20, FIRST_CHAR]
    assert offsets == [0, 1, 1, 2, 3]


def test_decode_joins_the_bytes_skips_the_special_ids_and_stops_at_eos():
    vocabulary = Vocabulary("аб")
    ids = [BOS, FIRST_CHAR, BYTE0 + 0xD1, BYTE0 + 0x94, 0, FIRST_CHAR + 1, BYTE0 + 0x21, EOS, FIRST_CHAR]
    assert vocabulary.decode(ids) == "аєб!"


def test_decode_replaces_a_broken_byte_run():
    assert Vocabulary("а").decode([BYTE0 + 0xD1, FIRST_CHAR]) == "�а"


@pytest.mark.parametrize("seed", range(5))
def test_viterbi_finds_the_best_path_of_all(seed):
    rng = np.random.default_rng(seed)
    emissions, transitions = rng.normal(size=(4, 3)), rng.normal(size=(3, 3))
    start, end = rng.normal(size=3), rng.normal(size=3)

    def score(path: tuple[int, ...]) -> float:
        steps = sum(transitions[a, b] for a, b in itertools.pairwise(path))
        return start[path[0]] + sum(emissions[t, tag] for t, tag in enumerate(path)) + steps + end[path[-1]]

    best = max(itertools.product(range(3), repeat=4), key=score)
    assert viterbi(emissions, (transitions, start, end)) == list(best)


def test_viterbi_of_one_token():
    assert viterbi(np.array([[0.0, 2.0]]), (np.zeros((2, 2)), np.zeros(2), np.array([3.0, 0.0]))) == [0]


@pytest.mark.parametrize(
    ("tags", "spans"),
    [
        ([O, S, O, B, I, E, O], [(1, 2), (3, 6)]),
        ([B, E, S, B, E], [(0, 2), (2, 3), (3, 5)]),
        ([O, I, E, O], []),
        ([B, I, O, E], []),
        ([B, I, B, E], [(2, 4)]),
        ([], []),
    ],
)
def test_spans_of_the_tags(tags, spans):
    assert spans_from_tags(tags) == spans


def test_splice_replaces_each_span_from_the_end():
    text = "о 7:30 і 5 грн"
    spans = [(Span(9, 14, 0, 0), "п'ять гривень"), (Span(2, 6, 0, 0), "сьомій тридцять")]
    assert splice(text, spans) == "о сьомій тридцять і п'ять гривень"


class FakeEncoder:
    """Tag each run of digits as one span: S for one digit, B, I and E for more."""

    def __init__(self):
        self.digit_ids = {FIRST_CHAR + CHARS.index(digit) for digit in "0123456789"}

    def run(self, _names, feeds):
        ids = feeds["ids"][0].tolist()
        digits = [token in self.digit_ids for token in ids]
        emissions = np.zeros((1, len(ids), 5), dtype=np.float32)
        for index, digit in enumerate(digits):
            before = index > 0 and digits[index - 1]
            after = index + 1 < len(ids) and digits[index + 1]
            tag = (B if after else S) if not before else (I if after else E)
            emissions[0, index, tag if digit else O] = 10.0
        return [np.zeros((1, len(ids), WIDTH), dtype=np.float32), emissions]


class FakeSpans:
    """Mark the cross-attention keys of span j with j, so the decoder knows the span of each row."""

    def __init__(self):
        self.feeds = []

    def run(self, _names, feeds):
        self.feeds.append(feeds)
        count, window = len(feeds["ss"]), int(feeds["win_w"][0])
        cross = np.zeros((LAYERS, count, HEADS, window, HEAD_SIZE), dtype=np.float32)
        for j in range(count):
            cross[:, j] = j
        heads = [np.zeros((count, 3), dtype=np.float32)] * 6
        prefix = np.zeros((count, 2, WIDTH), dtype=np.float32)
        return [*heads, prefix, np.ones((count, window), dtype=bool), cross, cross + 0]


class FakeDecoder:
    """Write the script of each span, then EOS. A span with the script None never ends."""

    def __init__(self, scripts):
        self.scripts = scripts
        self.written: dict[int, int] = {}
        self.feeds = []

    def run(self, _names, feeds):
        self.feeds.append(feeds)
        rows = len(feeds["tok_id"])
        logits = np.zeros((rows, FIRST_CHAR + len(CHARS)), dtype=np.float32)
        for row in range(rows):
            span = int(feeds["cross_k"][0, row, 0, 0, 0])
            script = self.scripts[span]
            if feeds["use_prefix"][0]:
                continue
            step = self.written.get(span, 0)
            self.written[span] = step + 1
            token = FIRST_CHAR + CHARS.index("а") if script is None else (script[step] if step < len(script) else EOS)
            logits[row, token] = 1.0
        keys = np.zeros((LAYERS, rows, HEADS, 1, HEAD_SIZE), dtype=np.float32)
        return [logits, keys, keys]


def ids_of(text):
    return [FIRST_CHAR + CHARS.index(char) for char in text]


class Hub:
    def __init__(self, tmp_path, scripts):
        self.downloads = []
        self.config = tmp_path / "config.json"
        self.config.write_text(
            json.dumps(
                {
                    "vocab_chars": CHARS,
                    "crf": {"trans": np.zeros((5, 5)).tolist(), "start": [0.0] * 5, "end": [0.0] * 5},
                    "ctx": 48,
                    "dec_layers": LAYERS,
                    "heads": HEADS,
                    "dh": HEAD_SIZE,
                    "d": WIDTH,
                    "max_decode": 256,
                }
            ),
            encoding="utf-8",
        )
        self.encoder, self.spans, self.decoder = FakeEncoder(), FakeSpans(), FakeDecoder(scripts)
        self.sessions = []

    def download(self, repo, filename, *, revision):
        assert repo == lil_verbalizer.MODEL_REPO
        self.downloads.append((filename, revision))
        return str(self.config) if filename.endswith(".json") else f"/hub/{filename}"

    def session(self, path, options, providers):
        graph = {"/hub/onnx/encoder.onnx": self.encoder, "/hub/onnx/spans.onnx": self.spans}.get(path, self.decoder)
        graph.options, graph.providers = options, providers
        graph.get_providers = lambda: providers
        self.sessions.append(path)
        return graph


@pytest.fixture
def hub(monkeypatch, tmp_path):
    def make(scripts=()) -> Hub:
        fake = Hub(tmp_path, list(scripts))
        monkeypatch.setattr(lil_verbalizer, "hf_hub_download", fake.download)
        monkeypatch.setattr(ort, "InferenceSession", fake.session)
        monkeypatch.setattr(ort, "preload_dlls", lambda: None)
        return fake

    return make


def test_the_config_and_the_three_graphs_come_from_the_pinned_commit(hub):
    fake = hub()

    LilVerbalizer(threads=3)

    assert fake.downloads == [
        ("onnx/config.json", REVISION),
        ("onnx/encoder.onnx", REVISION),
        ("onnx/spans.onnx", REVISION),
        ("onnx/decoder_step.onnx", REVISION),
    ]
    assert fake.sessions == ["/hub/onnx/encoder.onnx", "/hub/onnx/spans.onnx", "/hub/onnx/decoder_step.onnx"]
    assert fake.decoder.providers == ["CPUExecutionProvider"]
    assert fake.decoder.options.intra_op_num_threads == 3
    assert fake.decoder.options.enable_cpu_mem_arena is False


@pytest.mark.parametrize("text", ["Двері відчинені.", "  ", ""])
def test_a_text_without_spans_stays_as_it_is(hub, text):
    fake = hub()
    assert LilVerbalizer()(text) == text.strip()
    assert fake.spans.feeds == []
    assert fake.decoder.feeds == []


def test_each_span_gets_its_own_words(hub):
    fake = hub([ids_of("сім"), ids_of("п'ять")])

    assert LilVerbalizer()("о 7, а 15.") == "о сім, а п'ять."

    feeds = fake.spans.feeds[0]
    assert feeds["ss"].tolist() == [2, 7]
    assert feeds["se"].tolist() == [3, 9]
    assert feeds["sb"].tolist() == [0, 0]
    # the widest window of a span with 48 tokens of context on each side, cut at the text
    assert feeds["win_w"].tolist() == [10]


def test_the_decoder_gets_the_prefix_then_bos_then_its_own_tokens(hub):
    fake = hub([ids_of("сім")])

    LilVerbalizer()("о 7.")

    steps = fake.decoder.feeds
    assert [bool(step["use_prefix"][0]) for step in steps] == [True, True, False, False, False, False]
    assert [int(step["pos"][0]) for step in steps] == [0, 1, 2, 3, 4, 5]
    assert [step["tok_id"].tolist() for step in steps[2:]] == [[BOS], *([token] for token in ids_of("сім"))]
    # the first step has one empty past position that it must not attend to, and each later step attends to all
    assert [step["past_valid"].tolist() for step in steps] == [
        [False],
        [True],
        [True, True],
        [True, True, True],
        [True, True, True, True],
        [True, True, True, True, True],
    ]


def test_a_finished_span_leaves_the_batch(hub):
    fake = hub([ids_of("а"), ids_of("бвд")])

    assert LilVerbalizer()("1 і 2.") == "а і бвд."

    rows = [len(step["tok_id"]) for step in fake.decoder.feeds]
    # two prefix steps, BOS and the first token for both spans, then only the longer one
    assert rows == [2, 2, 2, 2, 1, 1]
    assert [step["cross_k"].shape[1] for step in fake.decoder.feeds[4:]] == [1, 1]
    assert [step["past_k"].shape[1] for step in fake.decoder.feeds[4:]] == [1, 1]


def test_a_span_that_never_ends_stops_at_its_limit(hub):
    hub([None])
    # one digit is one token: at most 16 * 1 + 32 tokens
    assert LilVerbalizer()("о 7.") == f"о {'а' * 48}."


def test_a_text_longer_than_the_window_goes_in_halves(hub, monkeypatch):
    hub()
    verbalizer = LilVerbalizer()
    parts = []
    monkeypatch.setattr(verbalizer, "_normalize", lambda text: parts.append(text) or text.upper())
    clause = "а" * 200

    assert verbalizer(f"{clause}, {clause}") == f"{clause.upper()}, {clause.upper()}"
    assert parts == [f"{clause},", clause]


def test_a_long_text_without_a_gap_goes_in_whole(hub, monkeypatch):
    hub()
    verbalizer = LilVerbalizer()
    parts = []
    monkeypatch.setattr(verbalizer, "_normalize", lambda text: parts.append(text) or text)
    word = "а" * 400

    assert verbalizer(word) == word
    assert parts == [word]


def test_cuda_puts_the_cuda_provider_first(hub):
    fake = hub()
    fake_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    LilVerbalizer("cuda")

    assert fake.decoder.providers == fake_providers
    assert fake.decoder.options.enable_cpu_mem_arena is True


def test_cuda_without_the_cuda_provider_is_an_error(hub, monkeypatch):
    fake = hub()
    session = fake.session
    monkeypatch.setattr(
        ort, "InferenceSession", lambda path, options, providers: session(path, options, providers[-1:])
    )

    with pytest.raises(RuntimeError, match=r"VERBALIZER_DEVICE=cuda.*CPUExecutionProvider.*verbalizer"):
        LilVerbalizer("cuda")
