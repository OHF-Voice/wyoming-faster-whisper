# Changelog

## 3.13.0

- With `--sherpa-streaming`, languages that have no streaming Kroko model keep
  Fluid Speech Pro (offline) instead of dropping to Whisper `tiny-int8`/
  `base-int8` under `--stt-library auto`, or getting the English streaming model
  under `--stt-library sherpa`. That is Polish, Dutch, Italian, Portuguese,
  Hungarian, and Romanian, and Bulgarian and Slovak when Canary doesn't fit in
  memory: Polish was 2.4-3.1% WER on short commands with Parakeet v3 against
  22.7-25.3% with `tiny-int8`. German, English, Spanish, and French still stream.
  Without `--model`, `--stt-library sherpa --sherpa-streaming` now advertises
  all 25 Fluid Speech Pro languages instead of 4 (#177).

- `sherpa` can load a Hugging Face repository that has no int8 graphs, such as
  an fp32 export (#182 by @tannisroot). It downloads the int8 graphs when the
  repository has them, and every graph only when it doesn't, so a repository
  with both still downloads only int8.

- With `--device mps` on Apple Silicon, the `transformers` backend loads the
  model in float16, as on CUDA, instead of float32: half the memory. The README
  has a new "Apple Silicon (MPS)" section on running on a Mac's GPU (#176 by
  @spiritcoder666, #136).

- onnx-asr 0.13.0 (#179 by @Morvex885), which adds GigaAM v4, GigaAM
  Multilingual v2, Wav2Vec2/XLS-R CTC, and NeMo QuartzNet/Jasper models to
  `--stt-library onnx-asr`.

- The default `--cpu-threads` now respects a container's CPU limit
  (`docker run --cpus`) on cgroup v1 hosts too, not only cgroup v2 (#178 by
  @Chorispora). On such a host a container limited to 2 CPUs used every
  physical core.

- `WYO_WHISPER_DATA_DIR` made only of path separators now counts as unset
  instead of starting with no data directory and failing (#180 by
  @Chorispora).

- The health check's `--uri` accepts the server's listen URI, rewriting a
  listen-everywhere host (`0.0.0.0`, `::`, or none) to loopback, as it already
  did for `WYO_WHISPER_URI` (#181 by @Chorispora).

## 3.12.0

- `qwen3-asr` is faster and uses less memory on the CPU (#156 by @candrews,
  #155). Its default model, `rhasspy/qwen3-asr-0.6b-onnx-int4-merged`, has two
  new decoder graphs; the weights are unchanged, so an existing download fetches
  only about 1.5 MB:
  - the decoder computes logits only for the positions that are read, instead of
    running the 151936-wide `lm_head` over the whole prompt and audio and
    discarding all but a row or two
  - on the CPU, `decoder_gqa.int4.onnx` (onnxruntime's fused
    `GroupQueryAttention` over the same weights) updates the KV cache in place
    instead of copying all of it on every decoder step. CUDA still uses
    `decoder_merged`
  - On 4 cores of a Ryzen 9 5950X with onnxruntime 1.32, measured in pairs on a
    busy machine: 38 short commands with and without a prompt took 15% less
    time, a 3.1 s command just after switching to a 50-name prompt 11% less
    (26% less CPU time), 19.5 s of audio 18% less, and the end of a streamed
    19.5 s clip 28% less. Peak memory went from 2.29 to 1.82 GB. All 41
    transcripts were identical. On an idle Ryzen 7 5700X, #156 measured
    0.75 → 0.47 s for the 50-name command and 2.85 → 1.76 s for the 19.5 s of
    audio
  - On a Raspberry Pi 5 (4 threads), measured the same way, the gain is larger.
    The 3.1 s command with a 50-name prompt took 1.82 → 1.10 s once the prompt
    was cached (40% less, now the same as with no prompt) and 3.05 → 2.05 s
    just after switching to it. The 38 short commands took 17% less time,
    19.5 s of audio 6.34 → 4.14 s, and the end of the streamed clip
    6.52 → 4.33 s. Peak memory went from 1.90 to 1.58 GB. All transcripts were
    identical, including 3.11.1's with the new graphs
  - Models without the new graphs, including the split
    `rhasspy/qwen3-asr-0.6b-onnx-int4`, work as before.
    `craigandrews/qwen3-asr-1.7b-onnx-int4-merged` has both since revision
    `53a0e32`
  - The default model is now pinned to a revision, like Fluid Speech Pro. With
    `--local-files-only`, start once without it first so that revision is
    downloaded

- Python 3.11 or later is now required (was 3.8; 3.8 to 3.10 are past their end
  of life). The `qwen3-asr` extra requires onnxruntime 1.32, and
  `qwen3-asr-gpu` onnxruntime-gpu 1.26: `GroupQueryAttention` gives wrong
  results on onnxruntime 1.18 and 1.19

- The Docker image is now based on Debian trixie instead of bookworm, like the
  Home Assistant app's image, so it runs Python 3.13 instead of 3.11 (#144)

- If the `sherpa` provider config file (`sherpa_session.cfg`) is missing,
  `sherpa` now logs a warning and runs without it, instead of sherpa-onnx
  exiting the whole server as in the 3.10.0 Docker image (#174 by @hannan72,
  #163). Without the file, onnxruntime threads keep spinning for a moment after
  each transcript

## 3.11.1

3.11.0 was tagged but not published: with huggingface_hub 2.x, as in the Docker
image, its new default model failed to load. 3.11.1 has the fix and the
changes planned for 3.11.0.

- Fix Fluid Speech Pro failing to load with huggingface_hub 2.x: "External data
  path escapes model directory". huggingface_hub 2.x stores the downloaded files
  in separate directories, and onnxruntime only loads a model whose external
  data (`*.onnx.data`) sits next to it. `sherpa` now hardlinks a Hugging Face
  model's files into `sherpa-onnx-hf/` in the download directory (or copies them
  if hardlinks cannot be made), which takes no extra space

- `--stt-library auto` now uses [Fluid Speech Pro](https://huggingface.co/rhasspy/fluid-speech-pro-onnx-int8)
  (`sherpa`) instead of Parakeet TDT v2 for English and Parakeet TDT v3 for
  German, Spanish, French, Hungarian, Italian, Dutch, Polish, Portuguese, and
  Romanian, and for Bulgarian and Slovak where Canary does not fit in memory
  (#166). It is FluidVoice's fine-tune of Parakeet TDT v3; the copy downloaded is
  their int8 build with `accuracy_level=4` set on its quantized layers, without
  which it was 4-5x slower on a CPU
  - On short commands from the OHF voice-datasets, mixed with kitchen, café,
    living-room, and laundry noise: English WER 2.0% against 2.0% for Parakeet
    v2 clean, 3.8% against 5.0% at 0 dB SNR; in 13 languages 4.7% against 9.4%
    for Parakeet v3 clean, 12.2% against 27.0% at 0 dB
  - On a Raspberry Pi 5 a 3 s command takes 0.33 s instead of 0.30 s (English)
    or 0.35 s instead of 0.34 s, with about the same memory. One model now covers
    all of these languages, so a server with pipelines in several of them loads
    it once
  - The first start after upgrading downloads it (~800 MB) from Hugging Face.
    With `--local-files-only`, start once without it first, or keep the old
    model with `--stt-library sherpa --model
    sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8` (or `-v3-int8`)
  - `sherpa` can now load models from Hugging Face repositories (`--model
    org/name`), as well as the sherpa-onnx release archives

- `--stt-library auto` now sends French to Parakeet TDT v3 (`sherpa`) instead of
  Whisper `tiny-int8`/`base-int8`, and with `--sherpa-streaming` to its Kroko
  streaming model. French had stayed with Whisper because the recordings used
  for 3.10.0 have no French speaker
  - On 217 spoken voice-assistant commands from 55 speakers
    ([Speech-MASSIVE](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE)
    fr-FR validation), WER was 8.1% for Parakeet v3 against 46.5% for
    `tiny-int8`, 26.4% for `base-int8`, and 13.6% for `small-int8`; Kroko
    (greedy) was 9.4%
  - Parakeet answered in English for 2 of the 217 commands, in line with the
    2 in 541 measured for the other languages routed to it

- Add `--whisper-avg-logprob-cutoff` and `--whisper-min-words` (faster-whisper
  only) to drop segments Whisper is unsure of. On noise, Whisper can return
  fluent text unrelated to the speech with `no_speech_prob` at 0, so the
  existing check never drops it; its `avg_logprob` is low, though. Segments with
  fewer than `--whisper-min-words` words are kept regardless (default 1, so none
  are; 2 keeps a correct "OK.", which also scores low). Off by default

## 3.10.1

- Fix the Docker image failing to start with `--stt-library sherpa`
  ("Failed to open provider config file: .../sherpa_session.cfg"): the provider
  config file added in 3.10.0 was left out of the image. The Python package and
  the Home Assistant app were not affected

## 3.10.0

- `--stt-library auto` now sends German, Spanish, Hungarian, Italian, Dutch,
  Polish, Portuguese, and Romanian to Parakeet TDT v3 (`sherpa`) instead of
  Whisper, and Bulgarian and Slovak to Canary-1b-v2 (`onnx-asr`, int8) on
  machines with at least 5 GiB of memory, or Parakeet TDT v3 otherwise. Parakeet
  was limited to English because it picks the language from the audio itself;
  on short commands that was measured reliable for these eight languages, while
  for Bulgarian and Slovak it often answered in Polish or Russian, which Canary
  avoids by taking the language as part of its prompt. See "Which Backend
  `auto` Picks" in the README for the numbers
  - On 721 recordings of 0.6-3.5 s (13 speakers, 10 languages), mean WER was
    6.5% as routed (11.3% where Bulgarian and Slovak fall back to Parakeet),
    against 40.9% for the `tiny-int8` and 27.9% for the `base-int8` they
    replace. On a Raspberry Pi 5 a command took 0.4-0.7 s instead of 3.5 s
  - Name biasing (`--hass-token`, `--initial-prompt`) only applies to
    `faster-whisper` and `qwen3-asr`, so pass `--stt-library faster-whisper` to
    keep it for these languages
  - With `--sherpa-streaming`, only languages with a streaming Kroko model
    (`de`, `es`) move to `sherpa`
  - `--stt-library onnx-asr` defaults to Canary-1b-v2 for every language it
    covers other than Russian (GigaAM) and Lithuanian (LT_ausys), and loads its
    int8 files on a CPU unless `--onnx-quantization` says otherwise

- The `sherpa` backend no longer keeps CPU cores busy after a transcript either,
  which 3.9.1 fixed only for `onnx-asr` and `qwen3-asr`. sherpa-onnx creates its
  onnxruntime sessions itself, but since 1.13.5 it reads their settings from a
  provider config file, so spinning is now turned off there too, and the
  `sherpa` extra requires sherpa-onnx 1.13.5 or newer. With Parakeet TDT v3 on a
  desktop CPU, each transcript had left about 0.2 core-seconds of spinning in
  the second after it; now there is none, for about 15 ms more per command

- `--debug` no longer writes the Home Assistant token into the log; the
  startup line shows `hass_token='<redacted>'` instead

- `--cpu-threads` now defaults to `0`, meaning one thread per physical CPU core
  this process may use, instead of a fixed 4. Hyperthreads are not counted, as a
  second thread on the same core slows inference down, and CPU affinity
  (`taskset`, `docker --cpuset-cpus`) and a cgroup CPU quota (`docker --cpus`)
  both narrow the count. On an 8-core/16-thread Ryzen 7 5700X, the new default
  of 8 took 9-20% less time per command than 4 for qwen3-asr, sherpa, and
  faster-whisper, while 16 would have taken 8% and 60% more than 4 for qwen3-asr
  and sherpa. A Raspberry Pi 5 (four cores, no SMT) still gets 4

- Add `--onnx-quantization` to select quantized onnx-asr model artifacts, such
  as `int8`, reducing memory use on constrained hosts (#102)

- Lithuanian is routed to the `onnx-asr` backend when it is installed, the way
  Russian is routed to GigaAM. The default model for `lt` there is
  [`RobertasTa/lt-ausys`](https://huggingface.co/RobertasTa/lt-ausys): Datolabs'
  Upelis (`datolabs/upelis-0.6b-lt-v1`, a Nemotron 0.6B RNN-T fine-tuned on
  LIEPA-3 and Common Voice, OpenMDW-1.1) exported to ONNX with the Lithuanian
  language prompt built in
  - Measured on one Ryzen 7 8845HS (4 threads, greedy, no VAD) against the
    Lithuanian Whisper fine-tune Paprika (CTranslate2 int8, the files this
    server runs): FLEURS lt WER **8.32 %** vs 11.97 %, **0.18 s** vs 3.55 s
    per 2–6 s voice command. Whisper pays a fixed 30-second window per
    utterance; a transducer processes only the audio it is given
  - On a CPU the int8 files are loaded (MatMul-only quantization: the same
    accuracy as fp32 on a 119-command intent exam, 0.7 GB instead of 2.5 GB);
    a GPU keeps fp32, as the sherpa backend does. `--onnx-quantization`
    overrides this
  - The model is pinned to revision `caad00f`, so a later change to that
    repository reaches users only through a release of this server
  - Without the `onnx-asr` extra nothing changes: `lt` keeps falling back to
    faster-whisper. `--stt-library onnx-asr` now reports `lt` as well as `ru`

- Dependency updates: `transformers` 4.52.4 → 5.23.0, `onnx-asr` 0.11.0 →
  0.12.0, `sherpa-onnx` may now be 2.x, and the Docker images' `torch` 2.6.0 →
  2.15.0 (CPU) and 2.14.1 (GPU, the last CUDA 12 build). Through
  `huggingface-hub` 2.x, which `transformers` 5 allows, startup with a cached
  Hugging Face model is faster: about 0.7 s for faster-whisper. The
  `transformers` backend also loads about 0.6 s faster and uses about 130 MB
  less memory, but transcribes short commands about 2% slower. Other backends
  are unchanged in speed

- The Docker image now includes the `funasr` backend, as the Home Assistant app
  already does, so under `--stt-library auto` Chinese, Cantonese, Japanese and
  Korean use SenseVoice there too instead of Whisper. The image is about 570 MB
  larger, and SenseVoice downloads about 900 MB the first time it is used

- Add `--qwen3-asr-streaming`, which transcribes `qwen3-asr` while the audio is
  still arriving: all audio so far is decoded again every 2 seconds, each pass
  checking the previous pass's transcript as a draft. Draft tokens that match
  what the model would generate are kept from a single pass instead of being
  generated one by one, and after a differing word decoding finds the draft
  again, so after audio-stop the final pass mostly checks. A draft only changes
  how fast the transcript arrives, not what it says (barring floating-point
  near-ties). Intermediate passes run in the background and are aborted rather
  than waited for when the audio stops. Post-stop latency is ~17% lower for
  short commands and ~30% lower from ~7 seconds of audio up
  - Drafts are used with the merged decoder layout, which the default model
    has; steps after a mismatch also check where the draft resumes. The split
    layout decodes every pass without one: its prefill and step graphs round
    differently, so a draft tipped near-ties there
  - `--vad-clip` applies to it as well: the final pass skips the silence around
    the speech, which on short commands cuts the time after audio-stop by
    10-17%. The VAD runs as the audio arrives, so clipping costs nothing after
    audio-stop
  - With `--vad-clip`, the final pass starts when the speaker stops rather than
    when the audio does: once the silence covers the clip's trailing pad, the
    clipped audio cannot change unless they speak again, so it is decoded then
    and audio-stop returns that result. Home Assistant waits for silence of its
    own before stopping the audio, so short commands usually have their
    transcript ready by then (0.31 s → 0 s after audio-stop with 0.8 s of
    trailing silence). If the speaker carries on, the result becomes the next
    pass's draft

- `qwen3-asr` without a language no longer risks a nonsense transcript. The
  answer always opens with the detected language ("language English"), and the
  model had to pick that first token itself; on a near-tie it could tip into
  something else, skip the preamble and derail the rest. "Start a timer for 25
  minutes" came out as "ology" on onnxruntime 1.22 on a CPU. The prompt now
  starts the answer with "language", leaving only the name to choose. With a
  language set, as Home Assistant always sends one, nothing changes, and across
  25 clips on onnxruntime 1.22 and 1.32 (CPU) and CUDA, the only other
  difference was one spelling of a name the model does not know

- The README documents the 1.7B `qwen3-asr` model, a community int4 export
  with the same layout as the default 0.6B, as an option for a desktop CPU or a
  GPU: about twice the time on a CPU and 1.3 times on a GPU, for transcripts
  that stay the same across onnxruntime versions and devices

## 3.9.1

- A custom `--model` advertises all of Whisper's languages again, as it did in
  3.5.0. Since 3.9.0 it was given the language list of its backend's *default*
  model, which says nothing about a model the server cannot inspect without
  downloading it: a custom `onnx-asr` model was advertised as Russian only
  (GigaAM's list), and custom `sherpa` and `funasr` models were narrowed the
  same way. Home Assistant then would not offer the model to a pipeline in its
  own language, for example a Korean onnx-asr model to a Korean pipeline
  (#148). Default models and `.en` checkpoints still advertise exactly what they
  support

- The `onnx-asr` and `qwen3-asr` backends no longer keep CPU cores busy after a
  transcript is sent. onnxruntime's thread pools spin while waiting for more
  work by default, which slows down whatever starts on the same cores next,
  such as an LLM answering the command (#135). With onnx-asr's Parakeet on a
  desktop CPU, each transcript left about half a core-second of spinning in the
  second after it; that is now zero. onnx-asr transcribes no slower, and
  qwen3-asr, which runs its decoder once per token, about 2% slower
  - The `sherpa` backend still spins: sherpa-onnx creates its onnxruntime
    sessions itself and does not expose the setting

- The `funasr` extra now installs kaldi-native-fbank. FunASR computes
  SenseVoice's features with torchaudio or, in recent releases,
  kaldi-native-fbank, but declares neither, so an install with torch and
  without torchaudio (for example alongside the `transformers` extra) failed
  every SenseVoice transcription with `ImportError`. torch itself still has to
  be installed separately. The Home Assistant app and the Docker image were not
  affected

## 3.9.0

- The languages reported to Home Assistant now follow the backend that will
  actually run, instead of always being Whisper's 100 codes. Backends are
  installed dynamically downstream, so pinning one with `--stt-library` used to
  advertise up to 99 languages it cannot transcribe — `onnx-asr` (GigaAM) is
  Russian-only, `funasr` (SenseVoice) covers five languages, `sherpa` 25, and
  `--sherpa-streaming` only the four published Kroko models. Under the default
  `--stt-library auto` nothing changes: the backend is picked per language with
  faster-whisper as the fallback, so all 100 really are supported
  - Codes Whisper has no token for are now reportable, which is the other half
    of the bug: `qwen3-asr` supports Filipino (`fil`), and both Cantonese-capable
    backends now advertise `zh-HK`
  - A `.en` Whisper checkpoint reports only `en`. It has no language tokens at
    all, so it transcribes English whatever is requested
  - The old `PARAKEET_LANGUAGES` union was a no-op — all 25 codes were already
    among Whisper's 100

- Cantonese is advertised as `zh-HK`, not only `yue`. Home Assistant's language
  matcher treats `yue` and `zh` as unrelated languages, and
  `home-assistant/intents` ships `zh-CN`/`zh-HK`/`zh-TW` with no bare `zh` or
  `yue`, so a backend advertising only `yue` could never be reached by a
  Cantonese pipeline
  - `qwen3-asr` decoded `zh-HK` as Mandarin: the locale fallback stripped `-HK`
    and forced Chinese on a model that supports Cantonese. It now matches
    SenseVoice, which already mapped `zh-HK` to `yue`

- The `transformers` backend had the same crash as faster-whisper on a code
  Whisper has no token for: `set_prefix_tokens` raises `ValueError`, deferred to
  `generate()`, so `pt-BR` or `ga` failed the transcription. Both backends now
  share one normalizer in `languages.py`

- Backend and model selection now compare the *base* language, so `en-US`, `EN`
  and `en_GB` reach Parakeet the way `en` does, and `ru-RU` reaches GigaAM.
  Previously only the SenseVoice languages normalized, and everything else
  silently fell through to faster-whisper — no error, just a slower and less
  accurate default. Home Assistant is unaffected (it echoes back the bare code it
  was given), but `--language en-US` is a reasonable thing to type, and other
  Wyoming clients send what they like
  - Either separator is accepted, matching Home Assistant's own tag parser, so
    `zh_HK` stays Cantonese instead of falling back to Mandarin

- `--language` is now checked at startup against what the configured backend
  reports, and warns instead of silently auto-detecting every utterance

- A client asking for `auto` by name in its `transcribe` event is now treated as
  "no language", the way `--language auto` already was, instead of being passed
  to the backend as a language code

- An unusable language code no longer fails the whole transcription on
  faster-whisper, which raises `ValueError` for anything outside its code list.
  Home Assistant falls back to the raw pipeline language when its matcher finds
  nothing (Irish and Cornish are Home Assistant languages Whisper has no token
  for) or when a pipeline has no `stt_language` stored, in which case a locale
  tag like `pt-BR` arrives verbatim. The region is stripped when that helps,
  otherwise the language is left to auto-detection

- A sherpa model download that is interrupted (a timeout, Ctrl-C, a container
  stop) no longer leaves a truncated model behind that every later start then
  fails to load ("Protobuf parsing failed"). Models are extracted into a
  temporary directory and moved into place only once complete

- `--language` is now used when a client sends no `transcribe` event, which the
  Wyoming protocol makes optional. It already chose the backend and model, but
  the transcriber was then called with no language and auto-detected, so a short
  command could come back in the wrong language. Home Assistant always sends the
  event and is unaffected; a language it sends still wins

- PyAV is constrained below 19. PyAV 19 removed the `metadata_errors` argument
  that faster-whisper 1.2.1 still passes to `av.open()`, so fresh installs failed
  every faster-whisper transcription with `TypeError`

- The Docker image's run script now `exec`s the server, so it receives `SIGTERM`
  from `docker stop` / `docker compose down` and shuts down cleanly instead of
  being killed after the stop timeout

- Home Assistant name biasing now says why when the token is refused: reading
  which entities are exposed (`homeassistant/expose_entity/list`) is
  admin-only in Home Assistant, so a token from a non-admin user authenticates
  but every refresh failed with a bare `unauthorized`. The README now says the
  token must belong to an administrator

## 3.8.1

- Streaming sherpa-onnx models no longer cut off the last word or two of an
  utterance. The trailing silence fed before `input_finished()` is now measured
  from the model rather than fixed at the 0.66s in sherpa-onnx's own examples:
  the encoder only runs on whole chunks, and a chunk is 1.41s for the Kroko
  streaming zipformers that `--sherpa-streaming` defaults to, so the tail of
  every utterance went undecoded. 0.66s stays the minimum for models whose
  chunk is shorter
  - Priming those models at startup was a no-op for the same reason — it fed
    128 samples, far less than one chunk — so the first transcription paid for
    the warm-up

## 3.8.0

- Add optional `--vad-endpointing SECONDS` server-side command endpointing, based
  on speech-to-phrase's Silero VAD segmenter. It sends the transcript after the
  configured post-speech silence instead of waiting for `audio-stop`, advertises
  that external VAD is not required while enabled, and remains independent of
  the transcription-time `--vad-filter` and `--vad-clip` options

- Models that are already downloaded now load without contacting Hugging Face, so a server with no route to the internet starts instead of boot-looping (#93 by @schuylermartin45, #92)
  - Loading is cache-first by default: each backend is built with `local_files_only` and only retried as a download when a file is genuinely missing. The hub check is what fails without internet, not the model load, and on a network that drops outbound traffic rather than refusing it — a Docker bridge marked `internal` — it stalled for the full TCP timeout on every start
  - `--local-files-only` still means what it says: no fallback, so a model that isn't cached is an error rather than a surprise download. It had no effect at all on faster-whisper, the default backend, which never received the flag
  - FunASR ignored `--download-dir` entirely, putting its ~900 MB of models in `~/.cache/huggingface` instead, and reported a failed download as `model ... is not registered` several steps later. Its model directory is now resolved before FunASR is handed the model
  - Sherpa models, which come from GitHub releases rather than the hub, are covered too
- Both Docker images set `HF_HOME`, `XDG_CACHE_HOME`, and `MODELSCOPE_CACHE` to `/data` so the caches that no command-line option reaches also land on the volume
  - The Xet chunk cache used during hub downloads (`$HF_HOME/xet`) is the big one: several GB, previously written to the container's filesystem
  - It also fixes the unwritable `/.cache` that a container running as a uid with no passwd entry would hit, since `$HOME` is unset there

- Add a Docker health check to both images, matching the one in wyoming-piper 2.4.3 (#119 by @netsho)
  - It sends the server a `Describe` and requires an `Info` with an ASR program back, rather than only opening a socket: the port is bound by the OS, so a connect-only check stays green even when the event loop is wedged, while a round trip proves the accept loop and the event handler are both still running
  - `--start-period` is 5 minutes, since the server only starts listening once the model is loaded — which means downloading it on first run — and it takes 3 consecutive failures to turn the container unhealthy, because transcription runs on the event loop and a check can time out behind a long request
  - The URI to check follows `WYO_WHISPER_URI` (or its `_FILE` form) when the container sets it, with a listen-everywhere host like `0.0.0.0` rewritten to loopback. A `--uri` passed to `docker run` instead is invisible to it, so pass the same one to `python3 -m wyoming_faster_whisper.health_check --uri ...`

- Warn at startup when `--initial-prompt` or `--hass-token` is used with a Distil-Whisper model, and document that these models are not compatible with prompting (#118 by @jfoxwoosh)
  - Distil-Whisper was distilled without previous-text conditioning, so a prompt never helps it. `distil-small.en` is actively damaged: from about 52 prompt tokens on, `avg_logprob` drops below faster-whisper's -1.0 threshold, every temperature fails, and output that was correct unprompted comes back truncated (`Start a timer for 25 minutes` → `Start a timer.`) or looping (`Add Hot Dog, Hot Dog, Hot Dog, …`). Whether the transcript ends up wrong or empty then depends on `no_speech_prob` for that utterance
  - `distil-large-v3` is inert rather than broken — stable at every prompt size, but with no biasing effect either, still returning `EcoBe` with `Ecobee` in the prompt
  - The prompt is still sent, since the damage is size-dependent and a short `--initial-prompt` may be harmless. Standard Whisper models are unaffected: `small.en` is steady through a 97-token prompt and biasing works as intended there

## 3.7.0

- Every command-line option can now also be set from the environment: `--some-option` reads `WYO_WHISPER_SOME_OPTION`, so a Compose stack can configure the container without rewriting its `command:` (#64 by @ffeliziani-tpmc, #112 by @DennisGaida)
  - Values can also come from a file named by `WYO_WHISPER_SOME_OPTION_FILE`, the Docker Compose/Swarm secrets convention, which keeps a long-lived Home Assistant token out of both the command line and the environment
  - Precedence is command line, then `_FILE`, then the plain variable: an explicit argument is never silently overridden by a stale variable in a container
  - Flags take `true`/`false` rather than being on whenever the variable exists, `--data-dir` splits on `:`, `--vad-clip` splits on commas or spaces, and values are checked against the option's type and choices with the variable named in the error
  - A `WYO_WHISPER_` variable matching no option is warned about at startup instead of being ignored, and one left empty means the same as not setting it — except for the three that give empty a meaning of their own (a flag is off, `--vad-clip` is every library, `--zeroconf` is the default name)
  - The Docker entrypoint drops its baked-in `--uri`, `--data-dir`, and `--device` defaults when the matching variable is set, since a command-line argument would otherwise always win over it

- Home Assistant names now fill the prompt budget in four priority tiers: areas/floors that hold an exposed entity, then entity names in the domains people say out loud (`PRIORITY_DOMAINS`: light, switch, fan, media_player, climate, scene, todo), then the remaining areas/floors, then the remaining entity names
  - Aliases are no longer ranked below every name. An alias is what the speaker says *instead of* the entity's name, so each one now sits directly behind the name it belongs to and shares its tier — previously a home with enough areas and entities to fill the budget lost every alias
  - An entity's area is resolved through its device when it has no area of its own, so the device registry is read too — only when an exposed entity actually needs it
  - In a home that overruns the budget, this stops exposed-by-the-hundred sensors and empty areas from crowding out the lights, scenes and media players a command names
- Add `Dockerfile.gpu`, a CUDA variant of the image that runs faster-whisper, transformers, onnx-asr, and qwen3-asr on an NVIDIA GPU: CUDA torch plus `onnxruntime-gpu` on a CUDA 12.8 / cuDNN 9 base. `--device cuda` is the default there; `docker run --gpus all` and the NVIDIA Container Toolkit are required (it carries the same extras as the CPU image, so FunASR is still not included in either) (#76 by @lmoe)
  - **Build it yourself** — this one is not published to Docker Hub. It comes out around 10.7 GB, mostly the CUDA torch wheel, against ~1.6 GB for the CPU image, and Home Assistant OS offers no GPU passthrough, so everyone who can use it is already running Docker directly. `docker build -f Dockerfile.gpu -t wyoming-whisper:gpu .` — see the README
  - NVIDIA and amd64 only. CTranslate2 (faster-whisper) has no ROCm or XPU backend and no arm64 CUDA wheel, which is what bounds the image; the torch-based backends alone would work elsewhere
  - `--stt-library sherpa` stays on the CPU there. sherpa-onnx bundles its own onnxruntime, and two CUDA-enabled onnxruntime builds in one process segfault — reachable via `--stt-library auto`, which routes English to sherpa and Russian to onnx-asr. sherpa's default models are int8, which the CUDA provider gains little on, so the CPU wheel is the better half of the trade
- `--device` now reaches every backend, not just faster-whisper and FunASR. `transformers` moves the model to the device and runs float16 there, `sherpa` selects the CUDA provider, and `onnx-asr`/`qwen3-asr` select the CUDA execution provider with a CPU fallback. `cuda:N` selects a specific GPU (#87 by @zackify)
  - Previously `--device cuda` was silently ignored by four of the six backends
- On CUDA, `--compute-type` defaults to `float16` rather than the model's own type, and the auto-selected faster-whisper model is `Systran/faster-whisper-small` (float16) rather than an int8 conversion
- `sherpa` now locates its model files by prefix instead of hard-coding `*.int8.onnx`, and prefers an fp32 graph over int8 when running on the GPU with a model that ships both
- The server now warns instead of staying silent when `--device cuda` cannot actually be used — a CPU-only onnxruntime or sherpa-onnx build, or a CUDA provider that fails to load — since every backend still loads and transcribes on the CPU, and the only other symptom is the absence of a speedup

## 3.6.0

- Add `--hass-token` (extra: `hass`) to bias transcription toward the names in Home Assistant: conversation-exposed entity names and aliases, plus area and floor names, read over the websocket API and passed to the model as a prompt (fixes e.g. "What's the temperature of the incubi?" → "What's the temperature of the Ecobee?")
  - Names are refreshed in the background starting at `AudioStart`, so the fetch finishes while the speaker is still talking and adds no latency; a slow or unreachable Home Assistant falls back to the previous names and never fails a transcript
  - Names are added to the prompt in priority order (areas, floors, entity names, aliases) up to `--hass-prompt-max-tokens` (default 200, Whisper's hard cap is 223); `--initial-prompt` is kept at the front
  - Add `--hass-api`, `--hass-refresh-seconds`, `--hass-prompt-max-tokens`, and `--hass-prompt-timeout`

- Add support for [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) via `--stt-library qwen3-asr` (extra: `qwen3_asr`), defaulting to [`rhasspy/qwen3-asr-0.6b-onnx-int4-merged`](https://huggingface.co/rhasspy/qwen3-asr-0.6b-onnx-int4-merged)
  - `--initial-prompt` now also biases the Qwen3-ASR backend: it is passed as the model's context prompt, which corrects entity names (e.g. `Vocabulary: Ecobee.` turns "incubator" into "Ecobee")
  - Qwen3-ASR is opt-in only (`auto` never selects it): the model is 785 MB and needs ~1.6 GB of RAM, and it is slower than the per-language defaults

- Qwen3-ASR: support a merged decoder export (`decoder_merged.int4.onnx`) that takes a KV cache and a dynamic sequence length, so the biasing prompt's KV is computed once and reused instead of being re-prefilled every utterance. On a Pi 5 with a 50-name prompt, a 3.2s command goes from 3.42s to 2.20s (1.56x), peak RSS from 2.25 GB to 1.55 GB, and the package from 1407 MB to 785 MB
  - The merged layout is selected automatically when `decoder_merged.int4.onnx` is present; model directories with `decoder_init`/`decoder_step` keep working unchanged
  - The speedup applies to short commands. Long-form audio sees ~1.04x, since the cached prompt is a small share of the work — but the memory saving grows with length (4.16 GB → 2.87 GB on a 30s clip)
  - The default Qwen3-ASR model is now the merged export. On LibriSpeech test-other (n=200) it transcribes byte-identically to the split export with no prompt (5.35% WER for both), and scores 5.33% vs 5.43% with a 50-name prompt — a difference well inside sampling noise. Pass `--model rhasspy/qwen3-asr-0.6b-onnx-int4` for the split export, which stays published

- `--vad-clip` now takes optional speech-to-text libraries, so clipping can be enabled only where it pays off: `--vad-clip qwen3-asr` clips for that backend alone, while a bare `--vad-clip` still applies to every library. Qwen3-ASR costs ~235 ms per second of audio on a Pi 5 (encoder, prefill, *and* per-token decode all scale with input length), so trimming silence off a typical command saves ~20%; faster-whisper pads to 30s internally and gains nothing

- The Docker image now includes the `qwen3-asr` and `hass` extras

## 3.5.0

- Bump torch to avoid regression: https://github.com/pytorch/pytorch/issues/146792
- Use `find_spec` to avoid importing modules for backend check

## 3.4.1

- Use `pysilero-vad>=3.4.0`

## 3.4.0

- Disable VAD by default (use `--vad-clip` to enable)
- Apply `--vad-clip` to all batch backends (not just faster-whisper); clipping happens on the WAV before dispatch. Mainly a latency win for length-proportional backends like sherpa/FunASR on silence-heavy audio; streaming backends are unaffected
- Bump `pysilero-vad` to use GGML version

## 3.3.1

- Ensure zh/yue/ja/ko default to FunASR

## 3.3.0

- Add FunASR speech-to-text backend (`--stt-library funasr`) defaulting to `FunAudioLLM/SenseVoiceSmall` (`@LauraGPT`)
  - Non-autoregressive and notably faster than Whisper; supports English, Chinese, Cantonese, Japanese, and Korean well
  - Install with the `funasr` extra (`pip install '.[funasr]'`)

## 3.2.1

- Fix streaming sherpa cutting off the end of utterances (add tail padding before flushing)
- Default streaming sherpa to the Kroko 2025 zipformer models (mixed-case, punctuated, much better accuracy than the old LibriSpeech model); adds `de`/`es`/`fr` defaults
- Use `--beam-size` for streaming sherpa decoding (beam search when > 1, greedy otherwise)

## 3.2.0

- Fix transformers language
- Add initial prompt to transformers
- Add `--whisper-task` which can be set to "translate" instead of "transcribe" (`@M4TH1EU`)
- Add `--sherpa-streaming` to prefer streaming models (`@pkrahmer`)
- Bump `onnx-asr` to 0.11.0 (supports `istupakov/canary-1b-v2-onnx`)

## 3.1.0

- Refactor to dynamically load models
- Only prefer Parakeet for English (other languages don't detect reliably)
- Add `--vad-filter`, `--vad-threshold`, `--vad-min-speech-ms`, `--vad-min-silence-ms` (thanks @lmoe)
- Add `zeroconf` to Docker image

## 3.0.2

- Set `--data-dir /data` in Docker run script

## 3.0.1

- Fix model auto selection logic

## 3.0.0

- Add support for `sherpa-onnx` and Nvidia's parakeet model
- Add support for [GigaAM](https://github.com/salute-developers/GigaAM) for Russian via [`onnx-asr`](https://github.com/istupakov/onnx-asr)
- Add `--stt-library` to select speech-to-text library (deprecate `--use-transformers`)
- Default `--model` to "auto" (prefer parakeet)
- Add Docker build here
- Default `--language` to "auto"
- Add `--cpu-threads` for faster-whisper (@Zerwin)

## 2.5.0

- Add support for HuggingFace transformers Whisper models (--use-transformers)

## 2.4.0

- Add "auto" for model and beam size (0) to select values based on CPU

## 2.3.0

- Bump faster-whisper package to 1.1.0
- Supports model `turbo` for faster processing

## 2.2.0

- Bump faster-whisper package to 1.0.3

## 2.1.0

- Added `--initial-prompt` (see https://github.com/openai/whisper/discussions/963)

## 2.0.0

- Use faster-whisper PyPI package
- `--model` can now be a HuggingFace model like `Systran/faster-distil-whisper-small.en`

## 1.1.0

- Fix enum use for Python 3.11+
- Add tests and Github actions
- Bump tokenizers to 0.15
- Bump wyoming to 1.5.2

## 1.0.0

- Initial release
