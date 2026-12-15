# Moving from StyleTTS2 to ha-holos-tts

## From what to what

| You run now | You move to |
|---|---|
| [styletts2-ukrainian-openai-tts-api](https://github.com/ALERTua/styletts2-ukrainian-openai-tts-api): the API container that Home Assistant and Music Assistant talk to. | [ha-holos-tts](https://github.com/ALERTua/ha-holos-tts): one container that does the work of both. |
| [patriotyk_styletts2_ukrainian_docker](https://github.com/ALERTua/patriotyk_styletts2_ukrainian_docker): the Gradio container that makes the speech for the API container. | |

The two old projects are archived. They get no fixes and no updates. Their images stay available, so your current setup keeps working until you move.

ha-holos-tts uses HolosTTS, the newer Ukrainian speech model of the same author, Serhiy Stetskovych ([patriotyk](https://github.com/patriotyk)). It needs about 1.5 GB of RAM instead of about 6 GB, and about 1 GB of disk instead of about 20 GB.

## What you do not need to change

- The address. The new server answers on the same port 8000 and at the same paths. If you start it on the same host and port, Home Assistant and Music Assistant find it at the old address.
- The model name in Home Assistant and Music Assistant. The new server accepts any name, also `multi` and `single`.
- The stress marks in your texts. `` ` `` before a vowel still works, for example ``Зустр`іч``.
- The loudness. The new server speaks at about the same level as the old one.

## What you must change

- The voice. The old voices, for example "Марина Панас", are not in the new server. If a request asks for an old voice, the new server speaks with its default voice. Open `http://<host>:8000/v1/audio/voices` to see the new voices. Then put a new voice name in Home Assistant, in Music Assistant, and in each automation or script that names a voice.
- The speed, if you use a speed below 0.7 or above 1.3. The new server speaks at 0.7 to 1.3 only. It changes a lower or a higher speed to the nearest of these two values.

## What is new

- The Gradio web page is gone. To get a web page where you type a text and listen to it, set `WEB_UI=1`, and open `http://<host>:8000/web/`.
- Home Assistant can also use the built-in Wyoming integration, on port 10200. Then you do not need the openai_tts custom integration. See "Home Assistant" in the [README](../README.md#home-assistant).
- When a request does not ask for an audio format, the new server sends MP3. The old server sent WAV.

## Steps

1. Stop the old containers. In the folder of the old `docker-compose.yml`, run `docker compose down`.
2. Make a new folder. Copy [docker-compose.yml](../docker-compose.yml) and [.env.example](../.env.example) of ha-holos-tts into it. Rename `.env.example` to `.env`.
3. Copy your settings from the old `.env` into the new `.env`. The table below tells what to do with each old setting.
4. In the new folder, create an empty data folder: `mkdir data`. Do not use the old data folder. The new server keeps other files.
5. Run `docker compose up -d`. The first start downloads the models, about 1 GB. When the models are ready, the log shows "Models are loaded in advance".
6. Make sure that the server speaks: `curl http://127.0.0.1:8000/v1/audio/speech -H "Content-Type: application/json" -d '{"input": "Привіт! Зараз 7 година ранку."}' -o speech.mp3`. Then play `speech.mp3`.
7. Choose a new voice, and put its name in Home Assistant, in Music Assistant, and in your automations.
8. When all works, delete the old folder with its data folder (`tts_ukrainian_data` in the old example, about 20 GB). Then delete the old images: `docker image rm ghcr.io/alertua/styletts2-ukrainian-openai-tts-api ghcr.io/alertua/patriotyk_styletts2_ukrainian_docker`.

If you have an NVIDIA GPU, use the image tag `latest-cuda`, and remove the `#` signs of the `deploy` block in `docker-compose.yml`.

## Old settings

| Old setting | What to do |
|---|---|
| `PUID`, `PGID` | Keep them. The user must be able to write into the `data` folder. |
| `HF_TOKEN` | Keep it. |
| `UVICORN_PORT` | Rename it to `HTTP_PORT`. |
| `UVICORN_HOST` | Rename it to `HTTP_HOST`, or remove it. The default is right for Docker. |
| `AUTO_USE_VERBALIZER` | Keep it, or rename it to `VERBALIZE`. Both names work. |
| `UV_OVERRIDE`, `UV_EXTRA_INDEX_URL` | Keep the names, but write a new override file. The old file sets PyTorch versions, and the new server does not use PyTorch. Start from [user_requirements.txt.example](../user_requirements.txt.example) of ha-holos-tts. |
| `CONTAINER_PREFIX`, `GRADIO_URL`, `GRADIO_SERVER_NAME`, `GRADIO_SERVER_PORT`, `GRADIO_ANALYTICS_ENABLED`, `UV_CACHE_DIR`, `EXTRA_PACKAGES` | Remove them. The new server does not use them. |

The new server has more settings, for example the default voice (`DEFAULT_VOICE`) and the default speed (`DEFAULT_SPEED`). The [README](../README.md#configuration) lists them all.

## Questions

Ask in [ha-holos-tts](https://github.com/ALERTua/ha-holos-tts/issues). The old projects are read-only and do not accept issues.
