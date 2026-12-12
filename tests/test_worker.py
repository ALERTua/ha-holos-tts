from pathlib import Path
from typing import Never

import numpy as np
import pytest

from holos_tts import memory, worker
from holos_tts.config import VERBALIZER_MODELS
from tests.conftest import make_settings


class FakeVerbalizer:
    calls: list[str] = []

    def __init__(self, *_):
        pass

    def __call__(self, text):
        FakeVerbalizer.calls.append(text)
        return text.replace("7", "сьомій")


class FakeEngine:
    def synthesize(self, phonemes, voice, speed):
        return np.full(len(phonemes), speed, dtype=np.float32)


@pytest.fixture
def fake_worker(monkeypatch):
    FakeVerbalizer.calls = []
    monkeypatch.setattr(worker, "Verbalizer", FakeVerbalizer)
    monkeypatch.setattr(worker, "GemmaVerbalizer", FakeVerbalizer)
    monkeypatch.setattr(worker, "LilVerbalizer", FakeVerbalizer)
    w = worker.Worker(make_settings())
    w._voices = {"Гаська Шиян": np.zeros(256, dtype=np.float32)}
    w._phonemizer = lambda text: text
    w._engine = FakeEngine()
    return w


def test_verbalizer_loads_only_for_text_with_numbers(fake_worker):
    fake_worker.synthesize(["Двері відчинені."], "Гаська Шиян", 1.0)
    assert fake_worker.status()["verbalizer"] is False
    fake_worker.synthesize(["Зустріч о 7.", "Без цифр."], "Гаська Шиян", 1.0)
    assert FakeVerbalizer.calls == ["Зустріч о 7."]


def test_voices_follow_the_source_switches(monkeypatch):
    calls = []
    monkeypatch.setattr(worker, "load_voices", lambda folder, **switches: calls.append((folder, switches)) or {})
    settings = make_settings(voices_patriotyk=False, voices_morkon=True)

    _ = worker.Worker(settings).voices

    assert calls == [(settings.voices_dir, {"model_voices": False, "cc0_voices": True})]


def test_unknown_voice_is_an_error(fake_worker):
    with pytest.raises(KeyError, match="alloy"):
        fake_worker.synthesize(["Так."], "alloy", 1.0)


def test_idle_verbalizer_is_unloaded(fake_worker):
    fake_worker.settings = make_settings(verbalizer_unload_after_seconds=1)
    fake_worker.synthesize(["О 7."], "Гаська Шиян", 1.0)
    fake_worker._verbalizer_used -= 5
    fake_worker.unload_idle_verbalizer()
    assert fake_worker.status()["verbalizer"] is False


def test_verbalizer_that_was_used_within_the_timeout_stays_loaded(fake_worker, monkeypatch):
    freed = []
    monkeypatch.setattr(worker, "release_free_memory", lambda: freed.append(1))
    fake_worker.settings = make_settings(verbalizer_unload_after_seconds=60)
    fake_worker.synthesize(["О 7."], "Гаська Шиян", 1.0)
    fake_worker._verbalizer_used -= 30
    fake_worker.unload_idle_verbalizer()
    assert fake_worker.status()["verbalizer"] is True
    assert freed == []


def test_timeout_zero_never_unloads_the_verbalizer(fake_worker, monkeypatch):
    freed = []
    monkeypatch.setattr(worker, "release_free_memory", lambda: freed.append(1))
    fake_worker.settings = make_settings(verbalizer_unload_after_seconds=0)
    fake_worker.synthesize(["О 7."], "Гаська Шиян", 1.0)
    fake_worker._verbalizer_used -= 10_000
    fake_worker.unload_idle_verbalizer()
    assert fake_worker.status()["verbalizer"] is True
    assert freed == []


def test_unload_of_an_idle_verbalizer_releases_the_free_memory_only_when_it_unloads(fake_worker, monkeypatch):
    freed = []
    monkeypatch.setattr(worker, "release_free_memory", lambda: freed.append(1))
    fake_worker.settings = make_settings(verbalizer_unload_after_seconds=1)
    # no verbalizer is loaded, so nothing happens
    fake_worker.unload_idle_verbalizer()
    assert freed == []
    fake_worker.synthesize(["О 7."], "Гаська Шиян", 1.0)
    fake_worker._verbalizer_used -= 5
    fake_worker.unload_idle_verbalizer()
    assert freed == [1]


def test_synth_command_releases_the_free_memory_after_the_audio(fake_worker, monkeypatch):
    calls = []
    monkeypatch.setattr(worker, "release_free_memory", lambda: calls.append(1))
    audio = fake_worker.handle(("synth", ["Так."], "Гаська Шиян", 1.0))
    assert len(audio) == len("Так.")
    assert calls == [1]


def test_empty_phonemes_give_empty_audio_without_the_engine(fake_worker):
    class RefusingEngine:
        def synthesize(self, *_) -> Never:
            msg = "the engine must not run for empty phonemes"
            raise AssertionError(msg)

    fake_worker._phonemizer = lambda _text: ""
    fake_worker._engine = RefusingEngine()
    audio = fake_worker.synthesize(["..."], "Гаська Шиян", 1.0)
    assert audio.dtype == np.float32
    assert audio.shape == (0,)


def test_model_loading_restores_the_run_threshold_after_an_error(monkeypatch):
    seen = []
    monkeypatch.setattr(memory, "set_mmap_threshold", seen.append)
    with pytest.raises(RuntimeError), memory.model_loading():
        raise RuntimeError

    assert seen == [memory.LOAD_MMAP_THRESHOLD, memory.RUN_MMAP_THRESHOLD]


class Recorder:
    """Stand-in for a model class that records which models the worker built."""

    built: list[str] = []
    cache_dirs: dict[str, Path | None] = {}

    def __init__(self, *args, **kwargs):
        Recorder.built.append(type(self).__name__)


class FakePhonemizer(Recorder):
    pass


class FakeHolosEngine(Recorder):
    def __init__(self, voices, device="cpu", *, threads=0, cache_dir=None):
        super().__init__()
        Recorder.cache_dirs["engine"] = cache_dir


class FakeRecordedVerbalizer(Recorder):
    def __init__(self, device="cpu", threads=0, cache_dir=None):
        super().__init__()
        Recorder.cache_dirs["verbalizer"] = cache_dir


class FakeRecordedGemma(Recorder):
    arguments: tuple[str, int, Path | None] | None = None

    def __init__(self, device="cpu", threads=0, cache_dir=None):
        super().__init__()
        Recorder.cache_dirs["verbalizer"] = cache_dir
        FakeRecordedGemma.arguments = (device, threads, cache_dir)


class FakeRecordedLil(FakeRecordedGemma):
    pass


@pytest.fixture
def empty_worker(monkeypatch):
    Recorder.built = []
    Recorder.cache_dirs = {}
    FakeRecordedGemma.arguments = None
    monkeypatch.setattr(worker, "Phonemizer", FakePhonemizer)
    monkeypatch.setattr(worker, "HolosEngine", FakeHolosEngine)
    monkeypatch.setattr(worker, "Verbalizer", FakeRecordedVerbalizer)
    monkeypatch.setattr(worker, "GemmaVerbalizer", FakeRecordedGemma)
    monkeypatch.setattr(worker, "LilVerbalizer", FakeRecordedLil)

    def make(**overrides) -> worker.Worker:
        w = worker.Worker(make_settings(**overrides))
        w._voices = {"Гаська Шиян": np.zeros(256, dtype=np.float32)}
        return w

    return make


@pytest.mark.parametrize(
    ("name", "built"),
    [("stress", "FakePhonemizer"), ("engine", "FakeHolosEngine"), ("verbalizer", "FakeRecordedLil")],
)
def test_load_part_loads_only_the_named_model(empty_worker, name, built):
    status = empty_worker().handle(("load_part", name))
    assert Recorder.built == [built]
    assert {part: status[part] for part in ("stress", "engine", "verbalizer")} == {
        part: part == name for part in ("stress", "engine", "verbalizer")
    }


def test_engine_and_verbalizer_get_the_cache_dir_of_the_settings(empty_worker, tmp_path):
    w = empty_worker(data_dir=tmp_path / "test-data")

    w.handle(("load",))

    expected = tmp_path / "test-data" / "cache"
    assert w.settings.cache_dir == expected
    assert Recorder.cache_dirs == {"engine": expected, "verbalizer": expected}


def test_unload_drops_the_three_models_and_the_next_load_builds_them_again(empty_worker, monkeypatch):
    freed = []
    monkeypatch.setattr(worker, "release_free_memory", lambda: freed.append("freed"))
    w = empty_worker()
    voices = w._voices
    models = ("stress", "engine", "verbalizer")
    assert all(w.handle(("load",))[part] for part in models)
    assert freed == []

    status = w.handle(("unload",))
    assert [status[part] for part in models] == [False, False, False]
    assert freed == ["freed"]
    # the voice vectors are small, so they stay
    assert w._voices is voices

    assert all(w.handle(("load",))[part] for part in models)
    assert Recorder.built == ["FakePhonemizer", "FakeHolosEngine", "FakeRecordedLil"] * 2


@pytest.mark.parametrize(
    ("model", "built"),
    [
        ("m2m100", "FakeRecordedVerbalizer"),
        ("gemma", "FakeRecordedGemma"),
        ("lilnormalizer", "FakeRecordedLil"),
    ],
)
def test_verbalizer_model_chooses_the_verbalizer(empty_worker, model, built):
    status = empty_worker(verbalizer_model=model).handle(("load_part", "verbalizer"))
    assert Recorder.built == [built]
    assert status["verbalizer"] is True


def test_each_value_of_verbalizer_model_has_a_verbalizer_class():
    assert [worker.verbalizer_class(model).__name__ for model in VERBALIZER_MODELS] == [
        "Verbalizer",
        "GemmaVerbalizer",
        "LilVerbalizer",
    ]


def test_gemma_gets_the_device_the_threads_and_the_cache_dir_of_the_settings(empty_worker, tmp_path):
    w = empty_worker(verbalizer_model="gemma", verbalizer_device="cuda", threads=3, data_dir=tmp_path)
    w.handle(("load_part", "verbalizer"))
    assert FakeRecordedGemma.arguments == ("cuda", 3, tmp_path / "cache")


def test_load_part_skips_a_verbalizer_that_the_settings_turn_off(empty_worker):
    status = empty_worker(verbalize=False).handle(("load_part", "verbalizer"))
    assert Recorder.built == []
    assert status["verbalizer"] is False


def test_load_part_refuses_an_unknown_model(empty_worker):
    with pytest.raises(ValueError, match="voices"):
        empty_worker().handle(("load_part", "voices"))


def test_verbalize_sends_only_a_text_with_numbers_to_the_verbalizer(fake_worker):
    assert fake_worker.verbalize(["Зустріч о 7.", "Без цифр."]) == "Зустріч о сьомій. Без цифр."
    assert FakeVerbalizer.calls == ["Зустріч о 7."]


def test_verbalize_command_does_not_load_the_verbalizer_for_a_text_without_numbers(fake_worker):
    assert fake_worker.handle(("verbalize", ["Двері відчинені.", "Так."])) == "Двері відчинені. Так."
    assert fake_worker.status()["verbalizer"] is False
    assert FakeVerbalizer.calls == []


def test_verbalize_command_returns_the_text_as_it_is_when_the_settings_turn_the_verbalizer_off(empty_worker):
    w = empty_worker(verbalize=False)
    assert w.handle(("verbalize", ["Зустріч о 7."])) == "Зустріч о 7."
    assert Recorder.built == []


def test_verbalize_command_releases_the_free_memory(fake_worker, monkeypatch):
    calls = []
    monkeypatch.setattr(worker, "release_free_memory", lambda: calls.append(1))
    fake_worker.handle(("verbalize", ["О 7."]))
    assert calls == [1]
