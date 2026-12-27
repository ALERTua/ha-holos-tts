import json
import os
import shlex
import subprocess
import sys

import pytest

from holos_tts import app_options

HIDDEN = "hf_value_of_an_option"


@pytest.fixture
def options_file(tmp_path):
    return tmp_path / "options.json"


@pytest.fixture
def run(options_file, capsys):
    def write_and_run(options) -> tuple[str, str]:
        options_file.write_text(json.dumps(options), encoding="utf-8")
        app_options.main(options_file)
        return capsys.readouterr()

    return write_and_run


def run_python(*args):
    # a pipe on Windows is not UTF-8 by default, unlike the output of the image
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(
        [sys.executable, *args], capture_output=True, encoding="utf-8", env=env, timeout=60, check=False
    )


@pytest.mark.parametrize(
    ("value", "text"),
    [("Speaker_67", "Speaker_67"), (3, "3"), (0, "0"), (1.2, "1.2"), (True, "1"), (False, "0")],
)
def test_value_becomes_an_export_line(run, value, text):
    output = run({"default_voice": value})
    assert output.out == f"export DEFAULT_VOICE={text}\n"
    assert not output.err


@pytest.mark.parametrize("value", [None, ""])
def test_missing_value_gives_no_line(run, value):
    output = run({"default_voice": value})
    assert not output.out
    assert not output.err


def test_string_with_shell_characters_comes_back_unchanged(run):
    value = "it's \"Гаська\" $HOME `id` $(id); a\\b\nsecond line\n"
    output = run({"default_voice": value})
    assert shlex.split(output.out) == ["export", f"DEFAULT_VOICE={value}"]
    # shlex.split does not expand "$", so only the exact quoting shows that a shell cannot expand it
    assert output.out == f"export DEFAULT_VOICE={shlex.quote(value)}\n"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("voices", [HIDDEN]),
        ("voices", {"key": HIDDEN}),
        ("Bad-Name", HIDDEN),
        ("1abc", HIDDEN),
        ("x;id", HIDDEN),
    ],
)
def test_unusable_option_gives_one_warning_without_its_value(run, name, value):
    output = run({name: value, "web_ui": True})
    assert output.out == "export WEB_UI=1\n"
    assert len(output.err.splitlines()) == 1
    assert name in output.err
    assert HIDDEN not in output.err


@pytest.mark.parametrize(
    "content",
    [
        f'{{"hf_token": "{HIDDEN}"'.encode(),
        f'["{HIDDEN}"]'.encode(),
        f'"{HIDDEN}"'.encode(),
        b'{"hf_token": "\xff"}',
    ],
    ids=["broken", "list", "string", "not-utf-8"],
)
def test_file_without_a_json_object_gives_one_warning(options_file, content):
    options_file.write_bytes(content)
    result = run_python("-m", "holos_tts.app_options", str(options_file))
    assert result.returncode == 0
    assert not result.stdout
    assert len(result.stderr.splitlines()) == 1
    assert result.stderr.startswith("WARNING: ")
    assert HIDDEN not in result.stderr


def test_file_that_cannot_be_read_gives_one_warning(options_file, capsys):
    app_options.main(options_file)
    output = capsys.readouterr()
    assert not output.out
    assert (
        output.err == f"WARNING: cannot read the options file {options_file} (FileNotFoundError). No option applies.\n"
    )


def test_module_runs_as_a_process(options_file):
    options = {
        "default_voice": "Гаська Шиян",
        "default_speed": 1.2,
        "voices": [],
        "web_ui": False,
        "hf_token": "hf_abc",
    }
    options_file.write_text(json.dumps(options, ensure_ascii=False), encoding="utf-8")
    result = run_python("-m", "holos_tts.app_options", str(options_file))
    assert result.returncode == 0
    assert result.stdout == (
        "export DEFAULT_VOICE='Гаська Шиян'\nexport DEFAULT_SPEED=1.2\nexport WEB_UI=0\nexport HF_TOKEN=hf_abc\n"
    )
    assert result.stderr == (
        "WARNING: option 'voices' is ignored, because a list or an object cannot be an environment variable.\n"
    )


def test_module_imports_only_the_standard_library(options_file):
    options_file.write_text('{"web_ui": true}', encoding="utf-8")
    code = (
        "import runpy, sys\n"
        "before = set(sys.modules)\n"
        "runpy.run_module('holos_tts.app_options', run_name='__main__')\n"
        "new = set(sys.modules) - before\n"
        "print(sorted(name for name in new if name.split('.')[0] not in sys.stdlib_module_names))\n"
    )
    result = run_python("-c", code, str(options_file))
    assert result.stdout == "export WEB_UI=1\n['holos_tts']\n", result.stderr
