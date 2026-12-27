import asyncio
import socket
import tomllib
from collections.abc import Coroutine
from importlib.metadata import version
from pathlib import Path

import pytest

from holos_tts import __main__ as entry
from holos_tts.config import Settings
from holos_tts.constants import DISTRIBUTION_NAME, PROGRAM_NAME


def test_distribution_name_is_the_name_in_pyproject():
    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    assert tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["name"] == DISTRIBUTION_NAME
    assert DISTRIBUTION_NAME != PROGRAM_NAME


def test_version_is_the_version_of_the_installed_package():
    assert entry._version() == version(DISTRIBUTION_NAME)
    assert entry._version() != "0"


class _IdleSynthesizer:
    def __init__(self, settings, chunk_chars):
        pass

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.parametrize("wyoming_on", [True, False])
async def test_announces_only_a_listening_wyoming_server_in_the_background(wyoming_on, monkeypatch):
    port = _free_port() if wyoming_on else 0
    announced = []
    http_served = []

    def announce(announced_port) -> Coroutine:
        # a connection succeeds only when the server already listens
        socket.create_connection(("127.0.0.1", announced_port), timeout=5).close()
        announced.append(announced_port)
        # an announcement that never ends must not hold the start or the stop
        return asyncio.Event().wait()

    class ShortHttpServer:
        def __init__(self, config):
            self.should_exit = False

        async def serve(self) -> None:
            http_served.append(True)

    monkeypatch.setattr(entry, "Synthesizer", _IdleSynthesizer)
    monkeypatch.setattr(entry, "announce_wyoming", announce)
    monkeypatch.setattr(entry, "create_app", lambda _: None)
    monkeypatch.setattr(entry, "_HttpServer", ShortHttpServer)
    settings = Settings(wyoming_host="127.0.0.1", wyoming_port=port)

    await asyncio.wait_for(entry.main(settings), 10)

    assert announced == ([port] if wyoming_on else [])
    assert http_served == [True]
