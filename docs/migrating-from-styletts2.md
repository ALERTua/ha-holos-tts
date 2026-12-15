# Migrating from the StyleTTS2 servers

This guide is for users of the two older projects:

- [styletts2-ukrainian-openai-tts-api](https://github.com/ALERTua/styletts2-ukrainian-openai-tts-api), the OpenAI-compatible API container.
- [patriotyk_styletts2_ukrainian_docker](https://github.com/ALERTua/patriotyk_styletts2_ukrainian_docker), the Gradio container behind it.

Both projects are archived and get no more updates. Their images stay on ghcr.io, so a running setup keeps working. ha-holos-tts replaces both containers with one container. It runs the newer [HolosTTS](https://huggingface.co/patriotyk/HolosTTS) model of the same author, Serhiy Stetskovych ([patriotyk](https://github.com/patriotyk)).

## What stays the same

- The API listens on port 8000 and has the same paths: `POST /v1/audio/speech` and `GET /v1/audio/voices`. The URL in the [openai_tts](https://github.com/sfortis/openai_tts) integration and in Music Assistant stays the same when the new container uses the same host and port.
- The `model` field takes any value, so `multi` and `single` still work.
- The `` ` `` stress mark before a vowel still works, for example ``Зустр`іч``. The server also accepts `+` after the vowel, for example `Зустрі+ч`.
- These settings keep their names: `HF_TOKEN`, `PUID`, `PGID`, `UV_OVERRIDE` and `UV_EXTRA_INDEX_URL`. The server still reads `AUTO_USE_VERBALIZER` as the old name of `VERBALIZE`.
- The loudness is about the same. The server brings the speech to −16 LUFS, which is about the level of the old server. `TARGET_LOUDNESS` changes it.

## What changes

- One container instead of two. The Gradio web page is gone. Set `WEB_UI=1` to get a web page at `http://<host>:8000/web/`, where you type a text, choose a voice and listen.
- The voices are new. The old names, for example "Марина Панас", do not exist. The server answers a request with an unknown voice in the voice of `DEFAULT_VOICE`, and it writes a warning with the list of known voices to its log. Choose a new voice from `GET /v1/audio/voices`, and put its name everywhere you used an old name. See "Voices" in the [README](../README.md#voices).
- The `verbalize` field of a request has no effect. The setting `VERBALIZE` of the server decides for each request.
- The speed range is 0.7 to 1.3. The server changes a request speed below 0.7 to 0.7, and above 1.3 to 1.3.
- A request without `response_format` gets MP3. The old server gave WAV. The server also gives `wav`, `flac`, `opus` and `pcm` when the request asks for them.
- The server needs much less memory: about 1.5 GB of RAM with all models loaded, instead of about 6 GiB for the Gradio container. The data folder holds about 1 GB with the default settings, instead of about 20 GB.
- Home Assistant can also use the Wyoming integration on port 10200. Then you need no custom integration. See "Home Assistant" in the [README](../README.md#home-assistant).

## Steps

1. Stop the old containers. In the folder of the old `docker-compose.yml`, run `docker compose down`.
2. In a new folder, copy [docker-compose.yml](../docker-compose.yml) and [.env.example](../.env.example) of this repository. Rename `.env.example` to `.env`.
3. Move your settings from the old `.env` into the new `.env`. The table below gives each old setting.
4. Create the data folder: `mkdir data`. Do not reuse the old data folder, because the new server keeps other files.
5. Run `docker compose up -d`. The first start downloads the models. The log shows "Models are loaded in advance" when the models are in memory.
6. Make sure that the server speaks: `curl http://127.0.0.1:8000/v1/audio/speech -H "Content-Type: application/json" -d '{"input": "Привіт! Зараз 7 година ранку."}' -o speech.mp3`.
7. In Home Assistant and in Music Assistant, change the voice to a name from `http://<host>:8000/v1/audio/voices`. Also change each automation and script that names an old voice.
8. When the new server works, delete the old data folder (`tts_ukrainian_data` in the old example), the old folder and the old images: `docker image rm ghcr.io/alertua/styletts2-ukrainian-openai-tts-api ghcr.io/alertua/patriotyk_styletts2_ukrainian_docker`.

For an NVIDIA GPU, use the image tag `latest-cuda` and uncomment the `deploy` block of `docker-compose.yml`.

## Settings

| Old setting | New setting |
|---|---|
| `CONTAINER_PREFIX` | none. The container name is `ha-holos-tts` in `docker-compose.yml`. |
| `PUID`, `PGID` | the same. The user must be able to write into `./data`. |
| `HF_TOKEN` | the same. A Docker secret also works, see "Hugging Face token" in the README. |
| `UVICORN_PORT` | `HTTP_PORT`, the port on the host. |
| `UVICORN_HOST` | `HTTP_HOST`. Keep the default `0.0.0.0` in Docker. |
| `AUTO_USE_VERBALIZER` | `VERBALIZE`. The old name still works. |
| `GRADIO_URL`, `GRADIO_SERVER_NAME`, `GRADIO_SERVER_PORT`, `GRADIO_ANALYTICS_ENABLED` | none. Remove them. |
| `UV_OVERRIDE`, `UV_EXTRA_INDEX_URL` | the same names. Do not reuse the old override file: it pins PyTorch, and the new server has no PyTorch. Start from [user_requirements.txt.example](../user_requirements.txt.example) of this repository. |
| `UV_CACHE_DIR` | none. The image sets it to `/data/uv_cache`. |
| `EXTRA_PACKAGES` | none. Use `UV_OVERRIDE`. |

The new server has more settings, for example `DEFAULT_VOICE`, `DEFAULT_SPEED` and `UNLOAD_AFTER_SECONDS`. See "Configuration" in the [README](../README.md#configuration).

## Questions

Open an issue or a discussion in [ha-holos-tts](https://github.com/ALERTua/ha-holos-tts). The old repositories are read-only.
