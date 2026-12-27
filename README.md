[![Stand With Ukraine](https://raw.githubusercontent.com/vshymanskyy/StandWithUkraine/main/banner-direct-single.svg)](https://stand-with-ukraine.pp.ua)
[![Made in Ukraine](https://img.shields.io/badge/made_in-Ukraine-ffd700.svg?labelColor=0057b7)](https://stand-with-ukraine.pp.ua)
[![Stand With Ukraine](https://raw.githubusercontent.com/vshymanskyy/StandWithUkraine/main/badges/StandWithUkraine.svg)](https://stand-with-ukraine.pp.ua)
[![Russian Warship Go Fuck Yourself](https://raw.githubusercontent.com/vshymanskyy/StandWithUkraine/main/badges/RussianWarship.svg)](https://stand-with-ukraine.pp.ua)

# ha-holos-tts

A Ukrainian text-to-speech server for Home Assistant. It runs the [HolosTTS](https://huggingface.co/patriotyk/HolosTTS) model of Serhiy Stetskovych ([patriotyk](https://github.com/patriotyk)) in one container. See "Credits" for all the work that this server uses.

The server gives two interfaces:

- The Wyoming protocol. The Wyoming integration of Home Assistant uses it, so no custom integration is necessary.
- An OpenAI-compatible speech API. The [openai_tts](https://github.com/sfortis/openai_tts) custom integration of Home Assistant and Music Assistant use it.

Before speech, the server prepares the text in three steps:

1. A verbalizer model writes numbers, dates, units and acronyms as words. For example, "о 15:30, -3°C" becomes "о пʼятнадцятій тридцять, мінус три градуси Цельсія". Only the sentences with digits, symbols, Latin letters or acronyms go to the verbalizer. `VERBALIZER_MODEL` chooses one of three verbalizer models. See "Verbalizer models".
2. A stress model puts the stress marks.
3. A phonemizer converts the text to the phonemes of the model.

The model runs in ONNX Runtime: an int8 model on the CPU, or a float32 model on an NVIDIA GPU.

If you run the older StyleTTS2 containers (styletts2-ukrainian-openai-tts-api and patriotyk_styletts2_ukrainian_docker), read [Moving from StyleTTS2 to ha-holos-tts](docs/migrating-from-styletts2.md).

###### [Цей документ українською](https://github-com.translate.goog/ALERTua/ha-holos-tts/blob/main/README.md?_x_tr_sl=en&_x_tr_tl=uk&_x_tr_hl=en&_x_tr_pto=wapp)

## Home Assistant app

On Home Assistant OS, the store [ALERTua/ha-apps](https://github.com/ALERTua/ha-apps) gives the server as the app "Holos TTS". An app is the new name of an add-on.

[![Add the store to your Home Assistant.](https://my.home-assistant.io/badges/supervisor_add_addon_repository.svg)](https://my.home-assistant.io/redirect/supervisor_add_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2FALERTua%2Fha-apps)

1. Press the button above. To add the store by hand, give the app store of Home Assistant the URL `https://github.com/ALERTua/ha-apps`.
2. Install the app "Holos TTS", and start it. The first start downloads the models.
3. Home Assistant shows "Holos TTS" as a discovered service of the Wyoming Protocol integration. Add it.

The app runs the same image as the Docker Compose setup below. It supports only amd64, and it uses the processor only. The [page of the app](https://github.com/ALERTua/ha-apps/tree/main/holos_tts) gives the requirements: read it before the install. The [documentation](https://github.com/ALERTua/ha-apps/blob/main/holos_tts/DOCS.md) of the app explains the options, your own voices and the backups.

## Quick start

1. Copy [docker-compose.yml](docker-compose.yml) and [.env.example](.env.example) to a folder.
2. Rename `.env.example` to `.env` and change the values that you need.
3. Create the data folder: `mkdir data`. If Docker creates it, the folder belongs to root, and the container user cannot write the models into it.
4. Run `docker compose up -d`.

The first start downloads the models into `./data` and builds a cache from them. See "Data folder" for the sizes. The log shows "Models are loaded in advance" when the models are in memory. The server accepts requests before that line. Such a request waits for the model that loads at that moment, and then it loads the other models that its text needs.

For an NVIDIA GPU, use the image tag `latest-cuda` and uncomment the `deploy` block in `docker-compose.yml`.

Image tags on `ghcr.io/alertua/ha-holos-tts`:

| Tag | What it is |
|---|---|
| `latest`, `latest-cuda` | The newest release. |
| `1`, `1.2`, `1.2.3`, and the same with `-cuda` | A release line or one exact release. `1` gets each new `1.x.y` release. |
| `edge`, `edge-cuda` | The newest commit of `main`. It can break at any time. |

## Data folder

The container keeps all its files in `/data`. The file docker-compose.yml mounts `./data` there.

| Folder | What it holds |
|---|---|
| `/data/huggingface` | The models that the server downloads from Hugging Face. The verbalizer is 50 MB of them, 0.4 GB with `VERBALIZER_MODEL=gemma`, or 1.9 GB with `VERBALIZER_MODEL=m2m100`. |
| `/data/stanza` | The stress model that the server downloads. |
| `/data/cache` | Fast copies that the server makes from the downloaded models on the first start. |
| `/data/voices` | Your extra voices. `VOICES_DIR` can name another folder. See "Your own voices". |

The downloaded models take about 0.85 GB in `huggingface` and `stanza` together. The cache takes about 100 MB. The total is about 0.95 GB. With `VERBALIZER_MODEL=gemma`, the models take about 1.2 GB, and the total is about 1.3 GB. With `VERBALIZER_MODEL=m2m100`, the models take about 2.5 GB, the cache about 570 MB, and the total is about 3.1 GB.

<details>
<summary>What the cache holds</summary>

The cache holds two parts:

- A fast copy of the vectors of the stress model, about 100 MB.
- With `VERBALIZER_MODEL=m2m100`, an int8 copy of the verbalizer, about 470 MB. The `lilnormalizer` and `gemma` verbalizers need no copy.

You can delete the folder `/data/cache`. The server makes the copies again when it loads the models. Version 1 also kept an optimized graph of the speech model in `/data/cache/onnx`. Version 2 removes that folder at the first start.

On the first start, the first request after the download takes 10 to 12 s, because the server builds the cache. These numbers come from a 32-core CPU. Later starts read the cache.

</details>

## Home Assistant

### Wyoming integration

1. In Home Assistant, go to Settings > Devices & services > Add integration > Wyoming Protocol.
2. Enter the host of the server and the port `10200`.
3. Home Assistant adds the entity `tts.holos_tts`.

```yaml
action: tts.speak
target:
  entity_id: tts.holos_tts
data:
  media_player_entity_id: media_player.kitchen
  message: Пральна машина закінчила роботу о 15:30.
  options:
    voice: Гаська Шиян
```

The Wyoming protocol has no speed field. Set the speed with `DEFAULT_SPEED`.

If the server runs as a Home Assistant app under the Supervisor, it announces its Wyoming port to the Supervisor. For this, the app description must list the discovery service `wyoming`. Home Assistant then shows the server as discovered, and you can add it without the host and the port. In plain Docker, the server announces nothing, so add the integration with the steps above.

### OpenAI TTS integration

The [openai_tts](https://github.com/sfortis/openai_tts) custom integration is an alternative to the Wyoming integration. It can set the speed for each request. Its versions from 3.10 need Home Assistant 2026.9.1 or later.

1. Install openai_tts, for example through HACS.
2. In Home Assistant, go to Settings > Devices & services > Add integration > OpenAI TTS.
3. For "Provider", choose "Custom / Self-hosted (any OpenAI-compatible endpoint)".
4. For "API Endpoint", enter `http://<host>:8000/v1/audio/speech`. Leave "API Key" empty.
5. Add a TTS agent to the new entry. Give it a "Profile name", for example `Holos`. "Model" can stay `tts-1`, because the server accepts any model name.
6. Choose a "Voice". The list comes from `GET /v1/audio/voices` of the server.
7. Keep "Audio format" at `mp3`. The server does not support `aac`, and it answers a request for `aac` with an error.

Home Assistant adds the entity `tts.openai_tts_<profile name>`, for example `tts.openai_tts_holos`. A message can choose its own voice and speed:

```yaml
action: tts.speak
target:
  entity_id: tts.openai_tts_holos
data:
  media_player_entity_id: media_player.kitchen
  message: Пральна машина закінчила роботу о 15:30.
  options:
    voice: Гаська Шиян
    speed: 1.1
```

- The "Speed" field of the integration takes 0.25 to 4.0. The server speaks at 0.7 to 1.3 only, and it changes a lower or a higher value to the nearest limit.
- "Normalize audio volume" is on by default. The server already brings each piece of speech to `TARGET_LOUDNESS` (see "Loudness"), so you can turn this option off.
- If the server does not answer when you add the TTS agent, the "Voice" field becomes a text field with the OpenAI voice `shimmer`. The server does not know such a name and speaks with `DEFAULT_VOICE`. Type a name from `GET /v1/audio/voices` instead.

### Music Assistant

Music Assistant has the provider "OpenAI Text-to-speech". It is in the alpha stage, and Music Assistant does not load it by default.

1. In Music Assistant, add the provider "OpenAI Text-to-speech".
2. For "API endpoint", enter `http://<host>:8000/v1`. The provider adds `/audio/speech` and `/audio/voices` to it.
3. Leave "API key" empty. "Model" can stay `tts-1`. Keep "Audio format" at `mp3`, because the server does not support `aac`.
4. Leave "Voices" empty. The provider reads the voices from `GET /v1/audio/voices` when it loads, and it shows each voice as a separate text-to-speech engine. After you add a voice to `./data/voices` (or to your `VOICES_DIR` folder), reload the provider.

The provider sends no speed, so Music Assistant speaks at `DEFAULT_SPEED`.

To load the models before a voice command, see `POST /v1/warmup` in the API section.

## Voices

The server takes its voices from three sources. `GET /v1/audio/voices` gives the list: the default voice first, then the named voices, then the numbered voices.

| Source | Voices | Where they come from | Switch |
|---|---|---|---|
| Voices of the model | 27: "Гаська Шиян" and "Speaker_0" to "Speaker_84" | `onnx-int8/voices.npz` of [HolosTTS](https://huggingface.co/patriotyk/HolosTTS) by patriotyk, commit [`fdd917a`](https://huggingface.co/patriotyk/HolosTTS/tree/fdd917a47933f8b2b79b50ee1c25a239b3f9e549/onnx-int8) | `VOICES_PATRIOTYK` |
| CC0 voices | 29: 9 male, 14 female and 6 youth voices, for example "Чоловічий баритон · зрілий · теплий" | `voices.npz` of the dataset [holos-voices-uk-cc0](https://huggingface.co/datasets/Morkon/holos-voices-uk-cc0) by [Morkon](https://huggingface.co/Morkon), commit [`53a73a5`](https://huggingface.co/datasets/Morkon/holos-voices-uk-cc0/tree/53a73a51597c71d9f6cfa8dbda078632ced770d6) | `VOICES_MORKON` |
| Your voices | each `.pt` or `.npy` file in `/data/voices`, or in `VOICES_DIR` when you set it | you (see "Your own voices") | none |

The sources have different licenses. Before you use a voice in public content, read "Voice licenses".

Both switches are `1` by default. Set a switch to `0`, and the server does not download that source and does not show its voices. A voice from a later row of the table replaces a voice with the same name from an earlier row.

If the server cannot download the CC0 voices, it writes the error to the log and works with the other voices. If no voice is left, each request fails with an error that names both switches. An example is both switches at `0` and an empty `/data/voices` (or `VOICES_DIR`).

With `VOICES_PATRIOTYK=0`, the default voice `Speaker_67` is not in the list. Then set `DEFAULT_VOICE` to a voice from the list. Otherwise the server takes the first voice of the list and writes a warning to the log.

### Your own voices

You can add your own voices:

1. Open the [HolosTTS demo](https://huggingface.co/spaces/patriotyk/HolosTTS).
2. Upload a recording of the voice into "Аудіо промт (клонування голосу)".
3. Download the `.pt` file of the style.
4. Put the file into `./data/voices`. The file name is the voice name, for example `./data/voices/Мій голос.pt`. If you set `VOICES_DIR`, put the file into the folder that you mount there instead.
5. Restart the container.

A `.npy` file with 256 numbers also works.

Version 2 of the server runs HolosTTS updated from upstream, commit [`fdd917a`](https://huggingface.co/patriotyk/HolosTTS/commit/fdd917a47933f8b2b79b50ee1c25a239b3f9e549) of the author. The voice vectors of this model differ from the vectors of version 1, and the names stay the same. A voice file that you made for version 1 gives almost silence in version 2. Clone the voice again in the demo, which uses the same model.

## Stress marks

The stress model can choose a wrong stress. To set a stress, put `+` after the stressed vowel, for example `Му+дрого`. The server also accepts `` ` `` before the vowel, for example ``Зустр`іч``, as the older styletts2 API did.

## Long sentences

The server splits a sentence longer than 150 characters at commas, then at spaces. One pass of the model speaks at most 25 seconds, and a text can become much longer when the numbers become words. For this reason, the model first predicts the length of each piece, and the server speaks a longer piece in several passes. It cuts after a sentence end first, then after a comma, and only then between two words. At a slow speed, a pass takes fewer phonemes.

## Verbalizer models

`VERBALIZER_MODEL` chooses the model that writes numbers, dates, units and Latin words as Ukrainian words:

- `lilnormalizer` (default): [lilnormalizer-uk](https://huggingface.co/skypro1111/lilnormalizer-uk), its float32 ONNX models in ONNX Runtime, Apache-2.0 license. A small model of 12.7 million parameters finds each part of the sentence that needs words, for example a number or a unit, and writes words only for these parts. The rest of the sentence stays as it is.
- `gemma`: [gemma-3-270m-uk-verbalizer](https://huggingface.co/skypro1111/gemma-3-270m-uk-verbalizer), its original float32 ONNX model in ONNX Runtime. Its license is the [Gemma Terms of Use](https://ai.google.dev/gemma/terms), not an open-source license. When the server downloads this model, you accept these terms and the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy).
- `m2m100`: [m2m100-ukr-verbalization](https://huggingface.co/skypro1111/m2m100-ukr-verbalization) in CTranslate2, MIT license. It was the only verbalizer of the versions before 2.3.

The same author made the three models, and he recommends `lilnormalizer` in a [discussion](https://huggingface.co/skypro1111/gemma-3-270m-uk-verbalizer/discussions/2) on Hugging Face. `gemma` and `m2m100` stay as choices until a later version deprecates them.

The three models got the same 102 test sentences in 15 classes, for example times, dates, money, units, phone numbers, acronyms, Latin words, Roman numerals and messages of Home Assistant. An error is a change that a listener hears: a wrong case, a wrong number, a lost or added word, a cut end of the text, or an invented word.

| | `m2m100` | `gemma` | `lilnormalizer` |
|---|---|---|---|
| Errors in 96 sentences without long number lists | 13 | 4 | 1 |
| Errors in 6 long number lists, for example "1, 2, …, 30" or a schedule | 3 | 6 | 0 |
| Latin words and e-mail addresses | stay as they are | read as words | read as words |
| Units such as dB and kPa | sometimes a wrong or an invented word | read correctly | read correctly |
| Download | 1.9 GB | 0.4 GB | 50 MB |
| RAM of the model | about 0.5 GB | about 0.6 GB | about 0.1 GB |
| Load time, Intel N100 with 3 threads | 1.8 s | 3.2 s | 0.5 s |
| Median time of one sentence on the same N100 | 0.74 s | 0.91 s | 0.10 s |

The `gemma` model can invent numbers in a long list of numbers, for example "один, два, один, чотири" for "1, 2, 3, 4". The speech then sounds plausible but is wrong. `lilnormalizer` read all 6 long lists of the test correctly.

The three models also got 100 real announcements of a Home Assistant installation. These are the 100 most frequent message templates of 2569 announcements over 19 months. They hold times and durations, dates, sensor values such as temperature, humidity, CO2 and power, and short English text. 22 of them hold an ordinal number in digits without its ending, for example "3 день" for "третій день".

| | `m2m100` | `gemma` | `lilnormalizer` |
|---|---|---|---|
| Errors in 78 announcements without such ordinal numbers | 11 | 7 | 0 |
| Ordinal numbers without an ending, read correctly, of 22 | 18 | 9 | 22 |
| Lost or invented numbers | 0 | 2 | 0 |
| English text | translated into Ukrainian | read as English, sometimes garbled | read as English |

The `lilnormalizer` column shows the model version v10. The version v9 of release 2.4.3 made 2 errors, both a mix of cases after "сягнув" in a CO2 value, for example "сягнув 1284" as "сягнув тисячі двісті вісімдесят чотири". v10 reads both in the genitive: "сягнув тисячі двохсот вісімдесяти чотирьох". The version v8 of release 2.4.2 made 3 errors: "до 18:30" as "до вісімнадцятої тридцяти", a mix of cases in "1436 %", and "11.0" as "одинадцять крапка нуль" in a long sentence. The version v7 of release 2.4.1 made 2 errors and read 21 of the 22 ordinal numbers correctly. The version v6 of release 2.4.0 made 3 errors and read none of the 22 ordinal numbers correctly.

Over all 949 different announcements of the same installation, v10, v9 and v8 read all 342 days of the war as ordinal numbers, v7 read 320, and v6 read none. `lilnormalizer` reads a number without an ending before a singular noun as an ordinal number: "Сьогодні 3 день" becomes "Сьогодні третій день", and "1531 день війни" becomes "тисяча п'ятсот тридцять перший день війни".

v10 reads a bare hour after "до" as an hour: "на 3 години до 20." becomes "до двадцятої". It reads 23 of the 24 hours so, and only "до 0." becomes "до нуля". v9 also read "до 6." as "до шести", and v8 read 14 such announcements as a count, for example "до двадцяти". With the minutes, v10 reads each hour of the day correctly: "до 20:00" becomes "до двадцятої". v10 reads a 4-digit number after "сягнув" in the genitive in all 23 such announcements. v9 did so in 5 and v8 in 17. Write a time with its minutes, and write the ending of an ordinal number in the text to be sure, for example "1531-й день".

## Loudness

The HolosTTS model speaks at about −25 LUFS, which is about 9 LU quieter than the old StyleTTS2 server. The server therefore brings each piece of speech to the loudness of `TARGET_LOUDNESS`, −16 LUFS by default, with the meter of ITU-R BS.1770-4. A peak limiter keeps each sample at or below −2 dBFS. On the measured voices, the true peak stayed at or below −1.3 dBFS, also after an MP3 encode, and the voices came out within 0.3 LU of −16 LUFS.

The highest target is −14 LUFS. The peaks of the model are about 19 dB above its loudness, so a louder target makes the limiter take off so much that the target is not reached and the true peak gets near 0 dBFS. At −14 LUFS, some voices come out up to about 1 LU quieter than the target.

Set `TARGET_LOUDNESS=0` to get the level of the model, as in the versions before this setting.

## Web UI

Set `WEB_UI=1` to add a web page to the server. Open `http://<host>:8000/web/` in a browser, type a text, choose a voice and the speed, and press "Speak". The page uses the same speech pipeline as the API, so the verbalizer and the stress marks work the same way. Press "Verbalize" to replace the text with its verbalized form (numbers, dates, units and acronyms written as words), so you can check and edit it before "Speak".

The page has no password and uses the port of the API. Turn it on only in a network that you trust. The page adds about 80 MB to the RAM of the main process. When `WEB_UI` is off, the server does not load the web page library at all.

## Configuration

Set a variable in the file `.env`. If you run the image without Docker Compose, use `-e NAME=value` instead. When the server cannot use a value, it stops at start, and the log names the variable.

A switch takes `1` or `0`. It also takes `true` or `false`, `yes` or `no`, and `on` or `off`. An empty value of a switch means `0`.

The file [.env.example](.env.example) explains each setting in plain words.

<details>
<summary>All settings in one table</summary>

| Variable | Default | What it does | When to change it |
|---|---|---|---|
| *Ports* | | | |
| `HTTP_PORT` | `8000` | Port of the OpenAI-compatible API. `0` turns the API off when you run the image without docker-compose.yml. | Change it when another program uses port 8000 on the host. |
| `WYOMING_PORT` | `10200` | Port of the Wyoming server for Home Assistant. `0` turns the server off when you run the image without docker-compose.yml. | Change it when another program uses port 10200 on the host. |
| `HTTP_HOST` | `0.0.0.0` | Network address that the API listens on. `0.0.0.0` means all addresses. | In a container, keep it. Without Docker, set `127.0.0.1` to accept only requests from the same computer. |
| `WYOMING_HOST` | `0.0.0.0` | Network address that the Wyoming server listens on. | Same as `HTTP_HOST`. |
| `WEB_UI` | `0` | `1` adds a web page at `/web/` on the port of the API. See "Web UI". | Set `1` to try the voices and the speed in a browser. The page has no password. |
| *Voice and speed* | | | |
| `DEFAULT_VOICE` | `Speaker_67` | Voice for requests without a voice, and for unknown voice names. It must be a name from `GET /v1/audio/voices`. | Change it to use another voice in the Wyoming integration, or with clients that send a name such as "alloy". |
| `VOICES_PATRIOTYK` | `1` | `1` adds the 27 voices of the model. `0` removes them, and the server does not download their file. See "Voices". | Set `0` for public content. See "Voice licenses". Then also set `DEFAULT_VOICE`. |
| `VOICES_MORKON` | `1` | `1` adds the 29 CC0 voices of Morkon. `0` removes them, and the server does not download their file. See "Voices". | Set `0` when you do not want these voices in the voice list of Home Assistant. |
| `DEFAULT_SPEED` | `1.0` | Speed of the Wyoming speech, and of OpenAI requests without a speed. The range is `0.7` to `1.3`, the same as in the HolosTTS demo. A value outside the range stops the server. | Change it when the speech is too fast or too slow. The Wyoming protocol has no speed field. |
| `TARGET_LOUDNESS` | `-16` | Loudness of the speech in LUFS, from `-30` to `-14`. `0` keeps the level of the model, about −25 LUFS. A value outside the range stops the server. See "Loudness". | Raise it, at most to `-14`, when the speech is quieter than other sounds of your speakers. Lower it when it is louder. |
| `VERBALIZE` | `1` | `1` writes numbers, dates, units and acronyms as words before the speech. `0` turns the verbalizer off. `AUTO_USE_VERBALIZER` is the old name. The server reads it when `VERBALIZE` is not set. | Set `0` only when your texts have no digits or symbols. Then the server does not download the verbalizer (50 MB, 0.4 GB with `VERBALIZER_MODEL=gemma`, or 1.9 GB with `VERBALIZER_MODEL=m2m100`) and saves about 0.1 GB of memory, 0.6 GB with `gemma`, or 0.5 GB with `m2m100`. |
| `VERBALIZER_MODEL` | `lilnormalizer` | The verbalizer model: `lilnormalizer`, `gemma` or `m2m100`. Another value stops the server. See "Verbalizer models". | Keep the default. Set `gemma` or `m2m100` only to compare the readings of the older models. |
| *Models and memory* | | | |
| `DEVICE` | `cpu` | Where the speech model runs: `cpu` or `cuda`. The CPU image sets `cpu`. The CUDA image sets `cuda`. | Leave it. Choose the image tag that fits your hardware. The CPU image cannot use `cuda`. |
| `VERBALIZER_DEVICE` | the value of `DEVICE` | Where the verbalizer runs: `cpu` or `cuda`. | In the CUDA image, set `cpu` to keep the verbalizer off the GPU, for example when the GPU has little free memory. |
| `PRELOAD` | `1` | `1`: at start, the server loads the models one at a time in the background. A request during this load does not wait for the end of the load. It loads the models that its text needs. `0`: the models load at the first request. The model process and the voice list still start with the server. | Keep `1`, so the first request is fast and the downloads of the first start finish early. Set `0` to keep the models out of memory until the first request. |
| `UNLOAD_AFTER_SECONDS` | `0` | Seconds without requests, after which the server unloads the models. `0` never unloads. The model process stays with its libraries. In the CPU image it keeps about 0.44 GB, and the next request takes about 3.5 s instead of about 1.3 s. In the CUDA image it keeps about 1.8 GB, and the next request takes about 7.4 s instead of about 0.5 s. | Set it, for example to `600`, when the host needs the memory for other work. See "Memory and speed". |
| `VERBALIZER_UNLOAD_AFTER_SECONDS` | `0` | Seconds without use, after which the server unloads only the verbalizer. `0` keeps it loaded once it is loaded. When the value is above 0, `PRELOAD` and the warm-up skip the verbalizer. | Set it to give back about 0.1 GB (0.6 GB with `VERBALIZER_MODEL=gemma`, 0.5 GB with `VERBALIZER_MODEL=m2m100`) when most of your texts have no digits or symbols. Use a value below `UNLOAD_AFTER_SECONDS`. |
| *CPU* | | | |
| `THREADS` | `0` | CPU threads for each model. `0` uses the CPU limit of the container, rounded up, or the number of pinned cores, whichever is smaller. For example, `--cpus 4` gives 4 threads, and `--cpuset-cpus=1-3` (CPU pinning in Unraid) gives 3 threads. Without a limit and without pinning, it uses all cores. The server reads the limit on hosts with cgroup v2. | Set it when the host runs other heavy work, or when you want the server to use fewer cores. |
| *Paths* | | | |
| `DATA_DIR` | `/data` | Folder in the container for your voices (`voices`) and the cache (`cache`). The Dockerfile sets it. | Do not change it. Mount your host folder to `/data`. |
| `VOICES_DIR` | `voices` in `DATA_DIR` | Folder in the container with your voice files (`.pt`, `.npy`). An empty value means the default. A missing folder is not an error. | Set it when your voice files are in another folder, for example a read-only mount. |
| `HF_HOME` | `/data/huggingface` | Folder for the models that the server downloads. The download library reads it. The Dockerfile sets it. | Do not change it. |
| `STANZA_RESOURCES_DIR` | `/data/stanza` | Folder for the stress model. The stress library reads it. The Dockerfile sets it. | Do not change it. |
| `HF_TOKEN` | empty | Hugging Face access token. The download library reads it. | Set it when Hugging Face limits the downloads of the first start. See "Hugging Face token". |
| `HF_TOKEN_PATH` | empty | Path in the container to a file with the Hugging Face token, for example a Docker secret. | Use it instead of `HF_TOKEN` to keep the token out of the variables. See "Hugging Face token". |
| `PUID`, `PGID` | `1000` | User and group of the server. With the `user:` line of docker-compose.yml or with `--user`, the container runs as that user and never has root. Without them, the container starts as root, and the start script runs the server as `PUID:PGID`. As root, when `PUID:PGID` cannot write the data folder and root can, the server keeps root and prints a warning. With `PUID=0`, the server runs as root. | Change them when the folder `./data` belongs to another user. Make sure that this user can write into it. |
| *Packages* | | | |
| `UV_OVERRIDE` | empty | Path in the container to a file with package versions that replace the versions of the image. See "Overriding packages". | Set it when your GPU needs another build of a package, for example `/data/user_requirements.txt`. |
| `UV_EXTRA_INDEX_URL` | empty | An extra package index for the versions in the `UV_OVERRIDE` file. The installer uv reads it. | Set it when a section of the override file names an index. |
| `UV_CACHE_DIR` | `/data/uv_cache` | Folder for the downloads of uv. The Dockerfile sets it. | Do not change it. You can delete the folder when the container does not run. |
| *Logs* | | | |
| `LOG_LEVEL` | `INFO` | Amount of log text: `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`, in any case. `WARN` and `FATAL` also work. Another value stops the start with an error. `INFO` logs the text of each request. `DEBUG` also logs the verbalized text and the phonemes. | Set `DEBUG` to find out why a word sounds wrong. Set `WARNING` to keep the request texts out of the log. |

</details>

With docker-compose.yml, `HTTP_PORT` and `WYOMING_PORT` in `.env` choose the ports on the host. Inside the container, the servers keep the ports 8000 and 10200. To turn a server off, remove its line from `ports` in docker-compose.yml.

## Hugging Face token

The server downloads public models, so it needs no token. Set a token only when Hugging Face limits the downloads of the first start. A token with the "Read" role is enough. Create it at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

The simple way is `HF_TOKEN=<token>` in `.env`. But Docker shows the value of each variable to anyone who can run `docker inspect`. To keep the token out of the variables, give it as a Docker secret.

<details>
<summary>Give the token as a Docker secret</summary>

1. Put only the token into a file next to docker-compose.yml, for example `hf_token.txt`. The container user (`PUID`) must be able to read it.
2. In docker-compose.yml, uncomment the two `secrets` blocks and the line `HF_TOKEN_PATH: /run/secrets/hf_token`.
3. Remove `HF_TOKEN` from `.env`, and run `docker compose up -d`.

The download library reads the token from the file that `HF_TOKEN_PATH` names.

</details>

## Overriding packages

The image has fixed versions of its Python packages. Some GPUs need other builds. For example, a GTX 10xx card needs the CUDA 12 build of ONNX Runtime. You can replace the versions without a new image.

<details>
<summary>How to override packages</summary>

1. Copy [user_requirements.txt.example](user_requirements.txt.example) to the data folder as `user_requirements.txt`.
2. Uncomment the section for your GPU in that file, or write your own versions.
3. Set `UV_OVERRIDE=/data/user_requirements.txt` in `.env`. The path is the path inside the container.
4. If the section names an index, set `UV_EXTRA_INDEX_URL` to that index.
5. Restart the container: `docker compose up -d`.

Without `UV_OVERRIDE`, the container starts the server at once with the packages of the image.

With `UV_OVERRIDE`, the container installs all packages of the image into `/data/venv` before the server starts. Each version in your file replaces the version of the image. The installer [uv](https://docs.astral.sh/uv/pip/compatibility/) does this work. It also reads `UV_EXTRA_INDEX_URL`.

- The first start installs about 4.3 GB for the CUDA image. It takes several minutes, and the health check can show "unhealthy" until the server starts. Measured: 7.5 minutes.
- A later start finds the packages installed and installs nothing. Measured: the check takes 1 s.
- After you change the file or update the image, the next start installs only the changed packages.
- If the file does not exist, the log shows a warning, and the server starts with the packages of the image.
- To remove a package of the image, write it with a condition that is never true, for example `nvidia-cudnn-cu13 ; sys_platform == "never"`.

To go back to the packages of the image, remove `UV_OVERRIDE` and restart the container. Then delete the folders `/data/venv` and `/data/uv_cache` to free the disk.

</details>

## Memory and speed

The models run in a separate process. After `UNLOAD_AFTER_SECONDS` without requests, the process unloads the models and gives their memory back to the system. The process stays alive and keeps its libraries: about 0.44 GB in the CPU image and about 1.8 GB in the CUDA image. The next request loads the models again.

Some x86 CPUs have no VNNI instructions, for example the Intel Core i5-10400. On such a CPU, the fast int8 matrix multiplication of ONNX Runtime overflows. With the model of version 1 the speech became unintelligible, and with the model of version 2 the speech changes a little. The server reads the CPU flags and turns on the exact int8 multiplication (`session.x64quantprecision`) on such a CPU. On the i5-10400, a phrase takes about 8 % more time with it. At the model load, the log tells when the server uses it.

<details>
<summary>Measured memory and speed</summary>

Measured in containers on an Intel Core i9-13900HX and an RTX 4090 Laptop GPU, with `VERBALIZER_MODEL=m2m100`. The `gemma` verbalizer needs about 0.1 GB more RAM, and the `lilnormalizer` verbalizer about 0.4 GB less. The text is "Пральна машина закінчила роботу о 15:30. Температура на вулиці -3°C, вологість 87%.", about 9 seconds of speech with the voice `Speaker_67`.

| | CPU image | CUDA image |
|---|---|---|
| Image size | about 1.6 GB | about 5.1 GB |
| RAM of the model process with all models loaded | about 1.5 GB | about 2.1 GB |
| GPU memory | | about 1.9 GB |
| Time to make the speech with all models loaded | 1.3 s | 0.5 s |
| RAM after `UNLOAD_AFTER_SECONDS` | 0.44 GB | about 1.8 GB |
| First request after the unload | 3.5 s | 7.4 s |
| First request after the start of the container, with no warm-up | 5.7 s | 10.5 s |
| Request 6 s after the start of a warm-up | 1.4 s | 3.9 s |

In the CUDA image, the model process uses about 1.1 GB right after the load. It grows to about 2.1 GB with the first request. The GPU memory stays the same, and the verbalizer runs on the GPU. After an unload, about 0.3 GB of GPU memory stays in use.

RAM of each part in the CPU image, from separate measurements:

| Part | RAM |
|---|---|
| Libraries, voices and the model process, always loaded | 0.44 GB |
| Verbalizer | about 0.1 GB (`lilnormalizer`), about 0.6 GB (`gemma`), about 0.5 GB (`m2m100`) |
| HolosTTS int8 model | about 0.3 GB |
| Stress model (stanza) | about 0.2 GB |

`docker stats` of a new CPU container with all models loaded and no requests. The Intel Core i9-13900HX (`wslc stats`) and the Intel Core i5-10400 (`docker stats`) gave the same values within 1 %:

| `VERBALIZE` | `WEB_UI` | MEM USAGE | CPU % without requests |
|---|---|---|---|
| `1` | `0` | 1.38 GiB | below 1.5 % |
| `0` | `0` | 0.87 GiB | below 1.5 % |
| `1` | `1` | 1.45 GiB | 5 to 8 % |
| `0` | `1` | 0.93 GiB | about 5 % |

The model process grows while the server works. On the i5-10400, after two hours of work with Home Assistant, the model process used 2.08 GB instead of 1.52 GB, and `docker stats` showed 2.01 GiB.

</details>

### Warm-up

A warm-up loads the models in the background, one at a time. A request during a warm-up does not wait for the end of the warm-up. It waits for the model that loads at that moment, and then it loads the other models that its text needs. A text with digits needs all three models, so such a request right after the start of the container takes 6 to 7 s. Three things start a warm-up:

- The start of the server, when `PRELOAD=1`.
- The Wyoming event `synthesize-start`, which Home Assistant sends at the start of a streamed text.
- A call of `POST /v1/warmup`.

After an unload, a warm-up loads the models again before the next request. A call of `POST /v1/warmup` while a warm-up runs does nothing new.

<details>
<summary>The warm-up and the verbalizer</summary>

When `VERBALIZER_UNLOAD_AFTER_SECONDS` is above 0, the warm-up and `PRELOAD` skip the verbalizer. The verbalizer then loads only for a text with digits, symbols, Latin letters or acronyms. This request takes about 0.5 s more on an Intel N100, and the verbalizer frees about 0.1 GB again after its time. With `VERBALIZER_MODEL=gemma`, the request takes about 3 s more, and the verbalizer frees about 0.6 GB. With `VERBALIZER_MODEL=m2m100`, the request takes about 1 s more, and the verbalizer frees about 0.5 GB.

With the default `0`, the verbalizer stays loaded once it is loaded. With `PRELOAD=1`, it is loaded at start. With `PRELOAD=0`, it loads at the first text that needs it.

</details>

## API

### `POST /v1/audio/speech`

| Field | Description |
|---|---|
| `input` | The text. |
| `voice` | A name from `GET /v1/audio/voices`. An unknown name uses the default voice. |
| `speed` | `1.0` is the normal speed. The server accepts `0.25` to `4.0`. It raises a value below `0.7` to `0.7`, and it lowers a value above `1.3` to `1.3`. |
| `response_format` | `mp3` (default), `wav`, `flac`, `opus` or `pcm`. `pcm` is raw 16-bit mono audio at 24 kHz. |
| `model` | The server accepts any name. |

```bash
curl http://127.0.0.1:8000/v1/audio/speech -H "Content-Type: application/json" -d '{"input": "Привіт! Зараз 7 година ранку.", "voice": "Гаська Шиян"}' -o speech.mp3
```

### `GET /v1/audio/voices`

Returns `{"voices": ["Speaker_67", "Гаська Шиян", "Speaker_0", ...]}`. The default voice is first.

### `POST /v1/warmup`

Starts a warm-up in the background and returns the status 202 at once. The body is `{"status": "started"}`. When a warm-up already runs, the body is `{"status": "running"}`.

Call it shortly before the first request, so the models are in memory. This matters most when `UNLOAD_AFTER_SECONDS` is above 0. Measured: a request 6 s after the start of a warm-up takes 1.4 s. A request without a warm-up takes 3.4 to 5.7 s.

<details>
<summary>An example for Home Assistant</summary>

First, add a REST command to `configuration.yaml`:

```yaml
rest_command:
  holos_tts_warmup:
    url: "http://<host>:8000/v1/warmup"
    method: post
```

Then call it when a voice satellite starts to listen. Replace the entity with your satellite:

```yaml
automation:
  - alias: Warm up holos-tts
    triggers:
      - trigger: state
        entity_id: assist_satellite.kitchen
        to: listening
    actions:
      - action: rest_command.holos_tts_warmup
```

</details>

### `GET /health`

Returns `{"status": "ok", ...}` and the state of the model process under the key `worker`:

- `running`: the other keys tell which models are in memory (`stress`, `engine`, `verbalizer`) and how much RAM the process uses (`rss_mb`).
- `busy`: the process makes speech or loads a model now.
- `stopped`: no model process runs.

## Limits

- The verbalizer is a neural model. It can choose a wrong grammatical case for a number. The `lilnormalizer` verbalizer can read a bare hour as a count, for example "до 0." as "до нуля". Write "до 00:00". It can also read a count as an ordinal number, or the other way. Write "1531-й день" for an ordinal number. The `gemma` verbalizer can also invent numbers in a long list of numbers. See "Verbalizer models".
- The models of patriotyk use the Ukrainian language only.

## Development

```bash
uv sync --extra cpu
uv run pytest
uv run ruff check .
```

The [justfile](justfile) has recipes for these commands and for a local container in [wslc](https://github.com/MicrosoftDocs/WSL/blob/main/WSL/wsl-container.md). Run `just help` to see them. For example, `just build` builds the CPU image, and `just run` starts it with the file `.env`. The container keeps the models and the cache in the folder `data` next to the justfile. `just say "Привіт"` writes the speech into `data/speech.mp3` with the voice of `DEFAULT_VOICE`.

## Credits

This server only connects the work of other people to Home Assistant. Many thanks to all of them.

Most of all, thank you to **Serhiy Stetskovych** ([patriotyk](https://github.com/patriotyk), [Hugging Face](https://huggingface.co/patriotyk)). He trained and published HolosTTS, the voices and the demo, and the earlier [StyleTTS2 Ukrainian](https://huggingface.co/spaces/patriotyk/styletts2-ukrainian) models. He also keeps the forks of the stress and IPA tools that the models need.

| Part | Project | Authors | License |
|---|---|---|---|
| Speech model | [HolosTTS](https://huggingface.co/patriotyk/HolosTTS), [demo](https://huggingface.co/spaces/patriotyk/HolosTTS), [code](https://github.com/patriotyk/HolosTTS) | Serhiy Stetskovych | MIT (model) |
| CC0 voices | [holos-voices-uk-cc0](https://huggingface.co/datasets/Morkon/holos-voices-uk-cc0), from [Common Voice](https://commonvoice.mozilla.org/uk) recordings | Morkon; Common Voice contributors | CC0-1.0 |
| Numbers as words, `VERBALIZER_MODEL=m2m100` | [m2m100-ukr-verbalization](https://huggingface.co/skypro1111/m2m100-ukr-verbalization) and its [CTranslate2 build](https://huggingface.co/skypro1111/m2m100-ukr-verbalization-ct2) | Serhii Kravchenko ([skypro1111](https://huggingface.co/skypro1111)) | MIT |
| Base of the verbalizer | [M2M100 418M](https://huggingface.co/facebook/m2m100_418M) | Meta AI | MIT |
| Training text of the verbalizer | [UberText 2.0](https://aclanthology.org/2023.unlp-1.1/) news, [verbalized](https://huggingface.co/datasets/skypro1111/ubertext-2-news-verbalized) | Dmytro Chaplynskyi; Serhii Kravchenko | CC BY 4.0 (dataset) |
| Numbers as words, `VERBALIZER_MODEL=lilnormalizer` (default) | [lilnormalizer-uk](https://huggingface.co/skypro1111/lilnormalizer-uk) and its [ONNX runner](https://github.com/skypro1111/lilnormalizer-uk), trained on [lilnormalizer-uk-dataset](https://huggingface.co/datasets/skypro1111/lilnormalizer-uk-dataset) | Serhii Kravchenko ([skypro1111](https://huggingface.co/skypro1111)) | Apache-2.0 (model), MIT (runner code), CC BY 4.0 (dataset) |
| Numbers as words, `VERBALIZER_MODEL=gemma` | [gemma-3-270m-uk-verbalizer](https://huggingface.co/skypro1111/gemma-3-270m-uk-verbalizer), trained on [uk-text-normalization](https://huggingface.co/datasets/skypro1111/uk-text-normalization) | Serhii Kravchenko ([skypro1111](https://huggingface.co/skypro1111)) | [Gemma Terms of Use](https://ai.google.dev/gemma/terms), and CC BY 4.0 for the dataset |
| Base of the gemma verbalizer | [gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it) | Google | [Gemma Terms of Use](https://ai.google.dev/gemma/terms) |
| Stress marks | [ukrainian-word-stress](https://github.com/lang-uk/ukrainian-word-stress) ([fork](https://github.com/patriotyk/ukrainian-word-stress)) | Oleksiy Syvokon, lang-uk; Serhiy Stetskovych | MIT |
| Stress dictionary | [ukrainian-word-stress-dictionary](https://github.com/lang-uk/ukrainian-word-stress-dictionary), from [«Словники України»](https://lcorp.ulif.org.ua/dictua/) | lang-uk; ULIF of the NAS of Ukraine | not given |
| Stress of unknown words | [ukrainian-accentor](https://github.com/egorsmkv/ukrainian-accentor) | Yehor Smoliakov, Bohdan Mykhailenko | MIT |
| Phonemes | [ipa-uk](https://github.com/lang-uk/ipa-uk) ([fork](https://github.com/patriotyk/ipa-uk)), after the Wiktionary module [uk-pronunciation](https://en.wiktionary.org/wiki/Module:uk-pronunciation) | Dmitry Chaplinsky, lang-uk; Serhiy Stetskovych | MIT |
| Parts of speech for the stress | [stanza](https://github.com/stanfordnlp/stanza) and its [Ukrainian models](https://huggingface.co/stanfordnlp/stanza-uk), trained on [UD Ukrainian-IU](https://github.com/UniversalDependencies/UD_Ukrainian-IU) | Stanford NLP Group; Institute for Ukrainian | Apache-2.0; treebank CC BY-NC-SA 4.0 |
| Runtimes | [ONNX Runtime](https://github.com/microsoft/onnxruntime), [CTranslate2](https://github.com/OpenNMT/CTranslate2) | Microsoft; OpenNMT | MIT |
| Home Assistant protocol | [Wyoming](https://github.com/OHF-Voice/wyoming) | Michael Hansen, Open Home Foundation | MIT |

## Licenses

This project uses the GPL-3.0 license. The table in "Credits" gives the license of each part that the server downloads or installs. Three parts need care: the voices, the stress model and the verbalizer `gemma`, which has the Gemma Terms of Use. See "Verbalizer models".

### Voice licenses

| Source | License | Public content |
|---|---|---|
| Voices of the model (`VOICES_PATRIOTYK`) | not stated, and the speakers did not agree to the synthesis | do not use |
| CC0 voices (`VOICES_MORKON`) | CC0-1.0 (public domain) | you can use them |
| Your voices (`/data/voices`) | the rights to the recording that you cloned | you decide |

The 27 voices of the model are recordings of real people, and these people did not agree to the synthesis of their voices. The [model card](https://huggingface.co/patriotyk/HolosTTS) says that the author took the preset voices without the consent of their owners. The author confirmed this in the discussion [«Запит: джерело голосів і згода дикторів»](https://huggingface.co/patriotyk/HolosTTS/discussions/5) on Hugging Face. He also wrote that he did not keep a record of whose voices are in HolosTTS. The MIT license of the model does not state that it covers the voices. For the voices of his older model, [styletts2-ukrainian](https://huggingface.co/spaces/patriotyk/styletts2-ukrainian/discussions/11), the author wrote that they are the voices of well-known voice actors and that they should not be used.

Morkon made the 29 CC0 voices with HolosTTS from recordings of [Mozilla Common Voice](https://commonvoice.mozilla.org/uk) 27.0, which has the CC0-1.0 license. The dataset gives the source recording of each voice in `SOURCES.md`, and its page has a sample of each voice.

For public content, such as a video or a podcast, use a CC0 voice or your own voice, and set `VOICES_PATRIOTYK=0`.

### Stress model

The Ukrainian stanza models learned from the UD Ukrainian-IU treebank, which allows only non-commercial use (CC BY-NC-SA 4.0). Ask its authors before you use the server for a commercial product.
