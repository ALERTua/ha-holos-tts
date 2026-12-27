import json
import logging
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from holos_tts import discovery

TOKEN = "secret-supervisor-token"  # noqa: S105 - a fake value


class _FakeSupervisor(HTTPServer):
    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.requests = []
        self.status = 200
        # a test clears it to hold the answer back
        self.answer = threading.Event()
        self.answer.set()


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append((self.path, self.headers, body))
        self.server.answer.wait(5)
        self.send_response(self.server.status)
        self.end_headers()

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def supervisor(monkeypatch):
    server = _FakeSupervisor()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    monkeypatch.setattr(discovery, "SUPERVISOR_URL", f"http://127.0.0.1:{server.server_port}")
    yield server
    server.answer.set()
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.fixture
def log(caplog, monkeypatch):
    monkeypatch.setenv("SUPERVISOR_TOKEN", TOKEN)
    caplog.set_level(logging.DEBUG)
    yield caplog
    formatter = logging.Formatter()
    assert not [record for record in caplog.get_records("call") if TOKEN in formatter.format(record)]


def warnings(log):
    return [record.getMessage() for record in log.records if record.levelno >= logging.WARNING]


async def test_announces_the_wyoming_port(supervisor, log):
    await discovery.announce_wyoming(10200)

    [(path, headers, body)] = supervisor.requests
    assert path == "/discovery"
    assert headers["Authorization"] == f"Bearer {TOKEN}"
    assert headers["Content-Type"] == "application/json"
    assert json.loads(body) == {"service": "wyoming", "config": {"uri": f"tcp://{socket.gethostname()}:10200"}}
    assert [record.levelno for record in log.records] == [logging.INFO]


async def test_refusal_of_the_supervisor_is_one_warning(supervisor, log):
    supervisor.status = 403

    await discovery.announce_wyoming(10200)

    [warning] = warnings(log)
    assert "403" in warning


async def test_refused_connection_is_one_warning(monkeypatch, log):
    # a bound socket that does not listen refuses connections, and no other program can take its port
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        monkeypatch.setattr(discovery, "SUPERVISOR_URL", f"http://127.0.0.1:{closed.getsockname()[1]}")

        await discovery.announce_wyoming(10200)

    assert len(warnings(log)) == 1


async def test_silent_supervisor_is_one_warning(supervisor, monkeypatch, log):
    monkeypatch.setattr(discovery, "TIMEOUT_SECONDS", 0.2)
    supervisor.answer.clear()

    await discovery.announce_wyoming(10200)

    [warning] = warnings(log)
    assert "timed out" in warning


async def test_token_that_is_no_header_value_stays_out_of_the_log(supervisor, monkeypatch, log):
    # the error text of the HTTP client quotes such a header whole
    monkeypatch.setenv("SUPERVISOR_TOKEN", f"{TOKEN}\nx")

    await discovery.announce_wyoming(10200)

    assert len(warnings(log)) == 1
    assert supervisor.requests == []


@pytest.mark.parametrize("token", [None, ""])
async def test_sends_nothing_without_a_token(token, supervisor, monkeypatch, log):
    if token is None:
        monkeypatch.delenv("SUPERVISOR_TOKEN")
    else:
        monkeypatch.setenv("SUPERVISOR_TOKEN", token)

    await discovery.announce_wyoming(10200)

    assert supervisor.requests == []
    assert [record for record in log.records if record.levelno > logging.DEBUG] == []
