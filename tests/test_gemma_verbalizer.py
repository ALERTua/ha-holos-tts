import logging

import numpy as np
import onnxruntime as ort
import pytest
import sentencepiece

from holos_tts import gemma_verbalizer
from holos_tts.gemma_verbalizer import MAX_NEW_TOKENS, GemmaVerbalizer, _Decoder, group_big_numbers, spell_bare_number

VOCAB = 12
# the ids of the model card, written out so that a wrong constant in the module fails the tests
END_OF_TURN = 7


@pytest.mark.parametrize(
    ("text", "spelled"),
    [
        ("1234567", "один два три чотири п'ять шість сім"),
        ("10000001", "один нуль нуль нуль нуль нуль нуль один"),
        ("000000", "нуль нуль нуль нуль нуль нуль"),
        ("007", "нуль нуль сім"),
        ("  918273645  ", "дев'ять один вісім два сім три шість чотири п'ять"),
        ("123456", None),
        ("42", None),
        ("2026", None),
        ("0", None),
        ("10 000 001", None),
        ("12345678.", None),
        ("У звіті вказано число 12345678.", None),
        ("№1024", None),
        ("", None),
    ],
)
def test_a_bare_identifier_is_read_digit_by_digit(text, spelled):
    assert spell_bare_number(text) == spelled


@pytest.mark.parametrize(
    ("text", "grouped"),
    [
        ("Збитки оцінили в 7000000000 доларів.", "Збитки оцінили в 7 000 000 000 доларів."),
        ("Борг сягнув 2625414042726 гривень.", "Борг сягнув 2 625 414 042 726 гривень."),
        ("Рейс о 12:30 коштує 1234567890 гривень.", "Рейс о 12:30 коштує 1 234 567 890 гривень."),
        ("Рахунок на 1111 386,40 грн до 25.07.2026.", "Рахунок на 1 111 386,40 грн до 25.07.2026."),
        ("Борг 12 3456 789 гривень.", "Борг 123 456 789 гривень."),
        ("Сума 1234 5 гривень.", "Сума 12 345 гривень."),
        ("Сума 123 4567 8901 2345 гривень.", "Сума 123 456 789 012 345 гривень."),
    ],
)
def test_an_amount_gets_spaces_between_its_thousands(text, grouped):
    assert group_big_numbers(text) == grouped


@pytest.mark.parametrize(
    "text",
    [
        "У нас 123456789 позицій.",
        "Сума 12345678901234 гривень.",
        "Наберіть 380671234567 звідусіль.",
        "Номер 0671234567 активний.",
        "Артикул AB1234567890 на складі.",
        "Версія 1.2345678901 не існує.",
        "Квитанція №1234567890 сплачена.",
        "Шлях 1234567890/12 відкрито.",
        "Інтервал 1234567890-1234567891 зайнятий.",
        "Номер 067 123 45 67.",
        "Номер +380 44 123 45 67.",
        "Оборот 1 111 386 гривень.",
        "Оплата 4149 6293 1234 5678 пройшла.",
        "Номер 1234 5678 9012 активний.",
        "Сума 12 34 гривень.",
        "Сума 1 2345 6789 0123 456 гривень.",
        "Рахунок 25.07.2026 і 12:30.",
        "",
    ],
)
def test_a_code_a_phone_a_card_and_a_grouped_number_keep_their_digits(text):
    assert group_big_numbers(text) == text


@pytest.mark.parametrize(
    "marker",
    [
        "Картка",
        "карта",
        "CVV",
        "IBAN",
        "айбан",
        "на рахунок",
        "Телефон",
        "подзвоніть",
        "код",
        "паспорт",
        "ідентифікатор",
        "імей",
        "IMEI",
    ],
)
def test_a_word_of_a_card_an_account_a_phone_or_a_document_keeps_each_number(marker):
    text = f"{marker} 1234567890 і 12 3456 789."
    assert group_big_numbers(text) == text


class Node:
    def __init__(self, name, shape=None):
        self.name = name
        self.shape = shape


class FakeSession:
    """The inputs of the real graph with one layer: each step returns the next token of ``script``."""

    def __init__(self, script):
        self._script = list(script)
        self._inputs = [Node("input_ids"), Node("attention_mask")]
        self._inputs += [
            Node(f"past_key_values.0.{kind}", ["batch_size", 1, "past_sequence_length", 4]) for kind in ("key", "value")
        ]
        self.feeds = []

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return [Node("logits"), Node("present.0.key"), Node("present.0.value")]

    def run(self, _names, feeds):
        self.feeds.append(feeds)
        step = len(self.feeds)
        scores = self._script[min(step, len(self._script)) - 1]
        logits = np.zeros((1, feeds["input_ids"].shape[1], VOCAB), dtype=np.float32)
        for token, score in scores.items():
            logits[0, -1, token] = score
        present = np.full((1, 1, step, 4), step, dtype=np.float32)
        return [logits, present, present + 100]


def test_decoding_stops_at_an_end_token_and_feeds_the_cache_back():
    session = FakeSession([{3: 1.0}, {4: 1.0}, {END_OF_TURN: 1.0}])

    tokens, complete = _Decoder(session, np.array([], dtype=np.int64))([2, 6, 9])

    assert (tokens, complete) == ([3, 4], True)
    first, second, _third = session.feeds
    assert first["input_ids"].tolist() == [[2, 6, 9]]
    assert first["past_key_values.0.key"].shape == (1, 1, 0, 4)
    assert first["attention_mask"].shape == (1, 3)
    assert second["input_ids"].tolist() == [[3]]
    assert second["attention_mask"].shape == (1, 4)
    assert second["past_key_values.0.key"].tolist() == np.full((1, 1, 1, 4), 1).tolist()
    assert second["past_key_values.0.value"].tolist() == np.full((1, 1, 1, 4), 101).tolist()


def test_token_one_also_ends_the_output():
    session = FakeSession([{1: 1.0}])
    assert _Decoder(session, np.array([], dtype=np.int64))([2]) == ([], True)


def test_a_banned_token_never_wins():
    session = FakeSession([{5: 9.0, 3: 1.0}, {END_OF_TURN: 1.0}])
    assert _Decoder(session, np.array([5], dtype=np.int64))([2]) == ([3], True)


def test_decoding_stops_at_the_token_limit():
    session = FakeSession([{3: 1.0}])

    tokens, complete = _Decoder(session, np.array([], dtype=np.int64))([2])

    assert tokens == [3] * MAX_NEW_TOKENS
    assert complete is False
    assert len(session.feeds) == MAX_NEW_TOKENS


PIECES = [
    "<pad>",
    "<eos>",
    "<bos>",
    "<unk>",
    "<0x35>",
    "12",
    "<start_of_turn>",
    "<end_of_turn>",
    "▁два",
    "▁п'ять",
    "▁১৯",
    "▁\n",
]


class FakeProcessor:
    """Stands for ``sentencepiece.SentencePieceProcessor``: each text is one id from 100 up, in the order of encode."""

    def __init__(self, model_file):
        self.model_file = model_file
        self.texts = []

    def get_piece_size(self):
        return len(PIECES)

    def id_to_piece(self, piece_id):
        return PIECES[piece_id]

    def encode(self, text):
        self.texts.append(text)
        return [100 + len(self.texts) - 1]

    def decode(self, ids):
        # sentencepiece writes a special piece as text, as the real decode does for <start_of_turn> and <unk>
        return " " + " ".join(PIECES[i].lstrip("▁") for i in ids) + " "


class FakeOrtSession:
    def __init__(self, path, options, providers):
        self.path = path
        self.options = options
        self.providers = providers

    def get_providers(self):
        return self.providers

    def get_inputs(self):
        return [Node("input_ids")]

    def get_outputs(self):
        return [Node("logits")]


@pytest.fixture
def env(monkeypatch):
    downloads = []
    sessions = []
    preloads = []

    def download(repo, filename, *, revision) -> str:
        assert repo == gemma_verbalizer.MODEL_REPO
        downloads.append((filename, revision))
        return f"/hub/{filename}"

    def session(path, options, providers) -> FakeOrtSession:
        sessions.append(FakeOrtSession(path, options, providers))
        return sessions[-1]

    monkeypatch.setattr(gemma_verbalizer, "hf_hub_download", download)
    monkeypatch.setattr(ort, "InferenceSession", session)
    monkeypatch.setattr(ort, "preload_dlls", lambda: preloads.append(1))
    monkeypatch.setattr(sentencepiece, "SentencePieceProcessor", FakeProcessor)
    return downloads, sessions, preloads


def test_the_model_and_the_tokenizer_come_from_the_pinned_commit(env):
    downloads, sessions, preloads = env

    GemmaVerbalizer(threads=3)

    assert downloads == [
        ("tokenizer.model", "6771e190c394f4d83080650a1c4497be53264b97"),
        ("onnx/model.onnx", "6771e190c394f4d83080650a1c4497be53264b97"),
    ]
    assert sessions[0].path == "/hub/onnx/model.onnx"
    assert sessions[0].providers == ["CPUExecutionProvider"]
    assert sessions[0].options.intra_op_num_threads == 3
    assert sessions[0].options.enable_cpu_mem_arena is False
    assert preloads == []


def test_each_piece_with_a_digit_is_banned(env):
    verbalizer = GemmaVerbalizer()
    assert verbalizer._decode._banned.tolist() == [4, 5, 10]


def test_the_prompt_is_the_chat_turn_of_the_model_card(env, monkeypatch):
    verbalizer = GemmaVerbalizer()
    prompts = []
    monkeypatch.setattr(verbalizer, "_decode", lambda prompt: prompts.append(prompt) or ([8, 9], True))

    assert verbalizer(" Збитки 7000000000 гривень. ") == "два п'ять"

    # encode ids: 100 "\n", 101 "model\n", 102 the user text; 2 <bos>, 6 <start_of_turn>, 7 <end_of_turn>
    assert verbalizer._sp.texts == ["\n", "model\n", "user\nЗбитки 7 000 000 000 гривень."]
    assert prompts == [[2, 6, 102, 7, 100, 6, 101]]


def test_special_pieces_do_not_reach_the_text(env, monkeypatch):
    verbalizer = GemmaVerbalizer()
    monkeypatch.setattr(verbalizer, "_decode", lambda _prompt: ([8, 6, 3, 0, 2, 9], True))
    assert verbalizer("Дві групи.") == "два п'ять"


@pytest.mark.parametrize(
    ("text", "result"), [("0671234567", "нуль шість сім один два три чотири п'ять шість сім"), (" ", "")]
)
def test_a_bare_identifier_and_an_empty_text_do_not_reach_the_model(env, monkeypatch, text, result):
    verbalizer = GemmaVerbalizer()
    monkeypatch.setattr(verbalizer, "_decode", lambda _prompt: pytest.fail("the model must not run"))
    assert verbalizer(text) == result


def test_an_output_at_the_token_limit_is_logged(env, monkeypatch, caplog):
    verbalizer = GemmaVerbalizer()
    monkeypatch.setattr(verbalizer, "_decode", lambda _prompt: ([8], False))

    with caplog.at_level(logging.WARNING, logger=gemma_verbalizer.LOG.name):
        assert verbalizer("Рахуй до 30.") == "два"

    assert "limit of 192 tokens" in caplog.text


def test_cuda_puts_the_cuda_provider_first(env):
    _downloads, sessions, preloads = env

    GemmaVerbalizer("cuda")

    assert sessions[0].providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert sessions[0].options.enable_cpu_mem_arena is True
    assert preloads == [1]


def test_cuda_without_the_cuda_provider_is_an_error(env, monkeypatch):
    monkeypatch.setattr(
        ort,
        "InferenceSession",
        lambda path, options, providers: FakeOrtSession(path, options, providers[-1:]),
    )

    with pytest.raises(RuntimeError, match=r"VERBALIZER_DEVICE=cuda.*CPUExecutionProvider.*verbalizer"):
        GemmaVerbalizer("cuda")
