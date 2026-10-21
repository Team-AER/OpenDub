# OpenDub local model benchmarking runbook

Use this document as the task instructions for an OpenCode agent. Implemented commands are in
`server/bench/suite/`; the editable model and dataset manifest is
`data/benchmarks/suite.yaml`. Work from `~/projects/OpenDub` unless the checkout is elsewhere.

Your objective is to produce reproducible category results for every eligible local candidate,
plus a coverage ledger for candidates that cannot run. Your own OpenCode reasoning model may be
hosted. **Models under evaluation and model-based evaluators must run locally or on an explicitly
identified self-hosted machine. Never substitute a hosted inference API.**

## What is implemented

- Dataset imports, validation, deterministic sampling, input/media hashes, and immutable run plans.
- An explicit shortlist catalog covering the pipeline and research categories, plus discovery of
  registered providers when generating a new catalog. Hosted providers are recorded as excluded.
- Built-in execution for existing providers, cached Faster-Whisper, Transformers ASR, WhisperX,
  Qwen3-ASR, Qwen3 forced alignment, Qwen3-TTS, and full-turn pyannote diarization.
- A declarative local SDK recipe adapter and a subprocess JSONL protocol for independent model
  environments. ECAPA speaker verification and ffmpeg timing-fit recipes are included.
- Sequential isolated model processes, process-group timeouts, memory monitoring, a host-memory
  reserve, artifact validation, and resume/retry controls.
- Independent rescoring, local ASR/ECAPA/COMET evaluators, external evaluator integration, category
  reports, paired bootstrap comparisons, and blinded human-review exports/imports.

The catalog is **a coverage inventory, not a claim that every research model is integrated or
installed**. Entries with `adapter: command` and an empty `command` are explicitly `unconfigured`.
Before executing those entries, configure an installed upstream SDK through `recipe`, or supply a
local command implementing the documented protocol. Missing checkpoints, packages, ground truth,
and evaluators must remain visible in the final report. Never turn those cases into zero scores,
successful benchmarks, or results from a different model.

## 1. Preserve the workspace and check the machine

Read `CLAUDE.md`, this document, the model shortlist, and any applicable `AGENTS.md`. Preserve all
existing changes. Do not reset files, commit unrelated work, or edit application settings to run
benchmarks. The suite workers use private application configuration and project directories.

```bash
cd ~/projects/OpenDub
git status --short
make lint
make test
cd server
.venv/bin/python -m bench suite --help
.venv/bin/python -c 'from pathlib import Path; print(Path("/proc/meminfo").read_text()); print(Path("/proc/pressure/memory").read_text())'
nvidia-smi
```

This machine is described in the shortlist as a GB10 APU with unified CPU/GPU memory. Treat
`MemAvailable` as the main capacity signal; `nvidia-smi` may report unsupported memory values.
Use `--min-available-gib 25` for real runs. The runner monitors the worker process group and
available host memory; it terminates only its own worker group on low memory or timeout. The
sampling guard reduces risk but cannot guarantee protection against an instantaneous allocation.
Do not kill unrelated processes or run simultaneous GPU benchmark jobs. Unload models owned by
this benchmark before starting another large model, including models served by Ollama.

If dependencies are missing, install the benchmark extras using the repository lock:

```bash
uv sync --locked --inexact --python 3.12 --extra dev --extra bench --extra bench-data
```

Avoid an indiscriminate GPU reinstall. On this aarch64 host, a locked sync can replace a custom
CUDA-enabled CTranslate2 wheel with a CPU build. Record the current build and available devices
before changing ASR dependencies; preserve a working custom wheel. Use isolated environments for
upstream packages that conflict with the application. Never install every research model into
`server/.venv`.

## 2. Create the working manifest and inventory

Run the following from `server/`. Reuse an existing working manifest rather than overwriting it.

```bash
test -e ../data/benchmarks/suite.local.yaml || cp ../data/benchmarks/suite.yaml ../data/benchmarks/suite.local.yaml
mkdir -p ../data/benchmark-runs
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml inventory --json > ../data/benchmark-runs/inventory.json
```

To regenerate a catalog after providers or the research shortlist change, use a **new** filename:

```bash
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.next.yaml init
```

Merge any newly discovered entries into the working manifest without losing pinned configurations.
The shortlist is `data/benchmarks/model-shortlist.md`. Expand checkpoint and quantization variants
into separate IDs. Keep hosted entries excluded; do not change their runtime to make them runnable.
Do not remove failed or unconfigured candidates merely to improve coverage statistics.

For each local model, resolve these fields before the full run:

| Field | Required action |
|---|---|
| `id`, `category` | Keep a stable unique ID and the correct category. |
| `adapter` | Choose a built-in adapter, `recipe`, or `command`. |
| `revision` | Record the actual immutable checkpoint revision, local weight SHA-256, or server model digest. `main`, `latest`, and `unresolved` fail strict readiness. |
| `options` | Pin model path/name, precision, device, prompts, decoding settings, and any auxiliary models. |
| `python` | For built-in/recipe adapters, optionally set the absolute Python path of an isolated environment. |
| `command`, `cwd` | For command workers, specify argv and an absolute working directory. |
| `languages`, `language_role` | Verify coverage from the pinned model card. Empty means unknown, not verified multilingual support. |
| `notes` | Record license/access requirements, model-card URL, repository commit, precision, and deviations. |

Prefer absolute local snapshot/checkpoint paths after downloading weights. Merely declaring a
revision does not cause every upstream SDK to load that revision: provider, Faster-Whisper,
pyannote, recipe, and external command entries must explicitly point to the pinned files or
installed server model. HF/Qwen loaders can also receive revision-aware loading parameters.

Tokens belong in environment variables. Use complete-value placeholders such as
`hf_token: '${HF_TOKEN}'`; do not put literal secrets in manifests, commands, notes, or logs.
Benchmarks do not inherit provider choices or options from `configs/settings.yaml`.

Local HTTP endpoints default to loopback. For a separate machine you own, add its exact hostname
to `self_hosted_hosts`. This is an explicit declaration of self-hosting, not an invitation to add
commercial inference hosts. Native URL checks do not sandbox arbitrary upstream Python code.
Inspect external commands/recipes and prefetch assets; use an offline environment where possible.

## 3. Verify the harness without loading a model

```bash
.venv/bin/python -m pytest tests/test_bench_suite.py -q
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml prepare demo \
  --id plumbing-asr --category asr --revision fixture-v1 --license CC0 \
  --source synthetic-plumbing-only --out ../data/benchmark-datasets/plumbing-asr
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml register \
  ../data/benchmark-datasets/plumbing-asr/dataset.json
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml run \
  --models baseline-empty-transcript --tier smoke --out ../data/benchmark-runs/plumbing \
  --min-available-gib 25
.venv/bin/python -m bench suite score ../data/benchmark-runs/plumbing
.venv/bin/python -m bench suite report ../data/benchmark-runs/plumbing
```

The silent fixture is for plumbing only. WER/CER are undefined on its empty reference, so the
report correctly returns exit code 2 for missing headline metrics. Inspect `silence_insertions`.
Remove this synthetic dataset entry from the working manifest before scientific runs. Prepared
datasets are immutable: reuse the registered directory or choose a new version rather than
rerunning preparation into the same destination.

Exit codes throughout the suite: `0` = requested operation completed, `1` = invalid configuration
or operational error, `2` = incomplete coverage/scoring. A `run` exit code of 0 only establishes
inference success; the `report` command checks headline metric completeness separately. Read the
JSON artifacts after code 2 and continue independent runnable categories.

## 4. Prepare category datasets

Use official held-out partitions and immutable dataset revisions. Keep development/tuning data
separate from test data. Separate source recordings and speakers across partitions, deduplicate
content, and record known model training overlap. Download only the subsets required by the
registered language pairs. Record licenses and access status; do not silently replace unavailable
datasets with easier ones.

Current project priorities are Japanese source dialogue and English/Hindi targets; include
English/Japanese target cases where the local benchmark registry requests them. Evaluate each
model on its verified supported languages. Add language-specific datasets for candidates that
cannot handle Japanese. Do not rank unsupported-language failures as quality scores.

### Import commands

All importers write `examples.jsonl` and `dataset.json`; register each `dataset.json` afterward.
Paths supplied below under `/datasets` are examples: replace them with the actual downloaded
locations. Supply the real release/revision/checksum and license rather than copying placeholders.

LibriSpeech, after extracting the official `test-clean` or `test-other` archive:

```bash
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml prepare librispeech \
  --input /datasets/LibriSpeech/test-clean --source-lang en \
  --id librispeech-test-clean --category asr --split test-clean \
  --revision OFFICIAL_ARCHIVE_SHA256 --license CC-BY-4.0 --source https://www.openslr.org/12/ \
  --out ../data/benchmark-datasets/librispeech-test-clean
```

FLEURS exports use the pinned Hub revision and do not execute remote dataset scripts:

```bash
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml prepare hf-asr \
  --repo google/fleurs --config ja_jp --split test --source-lang ja \
  --id fleurs-ja-test --category asr --revision HF_COMMIT_SHA --license CC-BY-4.0 \
  --source https://huggingface.co/datasets/google/fleurs \
  --out ../data/benchmark-datasets/fleurs-ja-test
```

Use `en_us` and `hi_in` for English and Hindi exports. Verify the current dataset card's columns;
the default text field is `transcription`, configurable with `--text-column`. When an official
speaker ID column exists, pass `--speaker-column COLUMN` so confidence intervals cluster by
speaker. Do not invent speaker IDs. Omit `--limit` for final evaluation; it limits the export to
the first N rows, whereas run tiers select a stable stratified subset of the prepared dataset.

FLORES+ translation: obtain aligned `devtest` language files from the same pinned release:

```bash
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml prepare parallel \
  --input /datasets/flores/devtest/jpn_Jpan.devtest \
  --target /datasets/flores/devtest/eng_Latn.devtest --source-lang ja --target-lang en \
  --id flores-ja-en --category translation --revision HF_COMMIT_SHA --split devtest \
  --license CC-BY-SA-4.0 --source https://huggingface.co/datasets/openlanguagedata/flores_plus \
  --out ../data/benchmark-datasets/flores-ja-en
```

Validate sentence alignment before import. For additional pairs, use the matching target file and
a separate dataset ID. FLORES+ access may require accepting its conditions; use already authorized
access and record a blocker if it is unavailable. Do not treat FLEURS audio and FLORES text as
independent evidence when they share source sentences.

Separation and diarization:

```bash
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml prepare musdb \
  --input /datasets/musdb18hq/test --id musdb18hq-test --category separation \
  --revision ARCHIVE_SHA256 --license LICENSE_FROM_RELEASE --source https://sigsep.github.io/datasets/musdb.html \
  --out ../data/benchmark-datasets/musdb18hq-test
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml prepare rttm \
  --input /datasets/ami/test/audio --target /datasets/ami/test/reference.rttm --source-lang en \
  --id ami-test --category diarization --revision ANNOTATION_REVISION --license CC-BY-4.0 \
  --source https://groups.inf.ed.ac.uk/ami/corpus/ --out ../data/benchmark-datasets/ami-test
```

The MUSDB importer expects uncompressed `track/mixture.wav` and `track/vocals.wav`. The RTTM
importer expects `<recording-id>.wav`. Use official AMI test recordings, the same microphone
condition for every model, and a pinned conversion of the manual annotations to RTTM. For scored
regions narrower than an entire recording, add `references.uem` intervals in the JSONL.

Controlled speech separation mixtures:

```bash
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml prepare mixtures \
  --input /datasets/heldout-speech --target /datasets/heldout-backgrounds --snr -5 0 5 10 20 \
  --id speech-mixtures-v1 --category separation --revision SOURCE_POOL_MANIFEST_SHA256 \
  --license LICENSES_FROM_SOURCE_POOLS --source local-heldout-pools \
  --out ../data/benchmark-datasets/speech-mixtures-v1
```

Source pools must share a sample rate. The mixer controls SNR, preserves clean references, avoids
clipping, and records source grouping. Keep these results separate from music-vocal separation.
SI-SDR scoring requires equal sample rate and sample count. Standardize generated outputs
explicitly in the adapter, preserving alignment; never crop away failed output during scoring.

### Portable JSONL for all other tasks

Every line is one independent example. Media paths are relative to the JSONL file or absolute.
Unknown top-level fields, duplicate IDs, missing required reference keys, invalid intervals, and
missing media files are rejected. The inference request contains `inputs` and language metadata;
it does not contain `references`.

```json
{"id":"line-001","source_lang":"ja","target_lang":"en","group":"speaker-12","tags":["dialogue","music_bed"],"inputs":{"text":"A held-out target sentence.","speaker_reference":"audio/speaker-12.wav","reference_text":"Transcript of the separate reference clip.","target_duration":2.4},"references":{}}
```

For TTS, `inputs.text` is the target script. Use a separate reference utterance from the same
speaker; do not copy the target utterance as the cloning prompt. Keep fixed prompt lengths and
transcripts across models. Seed-TTS provides an English/Mandarin starting point; other languages
need held-out recordings and transcripts. Stock voices and cloning voices require separate
comparison groups. ASR-derived intelligibility and embedding similarity are proxies, not MOS.

Import a JSONL prepared with the appropriate schema:

```bash
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml prepare jsonl \
  --input /datasets/opendub/tts-en.jsonl --id opendub-tts-en --category tts \
  --revision ANNOTATION_COMMIT --license DATASET_LICENSE --source DATASET_SOURCE \
  --out ../data/benchmark-datasets/opendub-tts-en
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml register \
  ../data/benchmark-datasets/opendub-tts-en/dataset.json
```

The following contracts cover every catalog category through its `task`:

| Task | Inputs | References | Worker prediction | Main metrics |
|---|---|---|---|---|
| `asr` | `audio`, optional `duration` | `text` | `text`, optional `words` | corpus WER/CER; silence insertions |
| `translation` | `text`, optional `duration`, context | `text` | `text` | corpus chrF++, BLEU; optional COMET |
| `text` | `text` | `text` in the same alphabet | `text` | WER/CER, usable for G2P |
| `tts` | `text`, references/prompts, optional `target_duration` | optional clean `audio` | `audio` | degeneracy, clipping, timing; local ASR/ECAPA |
| `separation`, `enhancement` | `audio` | clean `audio`, optional `background` | `audio`, optional `background` | SI-SDR, SI-SDR improvement |
| `diarization` | `audio`, `duration` | `segments`, optional `uem` | `segments` | DER/JER with overlap and zero collar |
| `detection` | `audio`, `duration`; provider songs also needs `background` and optional `segments` | `spans` | `spans` | duration precision/recall/F1, IoU, event F1 |
| `alignment` | `audio`, `text` | `words` | `words` | boundary error, word coverage, boundary recall |
| `classification` | task-specific audio/video/image/text | `label` | `label` | accuracy, macro F1 |
| `regression` | task-specific content | numeric `score` | numeric `score` | MAE, Pearson, Spearman |
| `verification` | `audio`, `reference_audio` | boolean `same_speaker` | numeric `similarity` | corpus EER; higher similarity means same speaker |
| `ocr` | `image` | `text` | `text` | CER/WER |
| `boundary` | audio/video/text | numeric `boundaries` list | numeric `boundaries` list | one-to-one F1 at 0.1 tolerance |
| `watermark` | `audio`, intended payload if needed | binary list `bits` | recovered binary list `bits` | bit error rate |
| `lipsync`, `video` | `video`; lip sync also `audio` | task-specific annotations | `video` | independently configured local evaluator |
| `pipeline` | `video` | task-specific annotations | produced internally by pipeline adapter | existing pipeline proxies plus independent evaluation |

Intervals use seconds: `{"start":0.2,"end":1.4}`. Speaker segments add `speaker`; words add `text`.
For text segmentation, boundary positions may be integer token offsets; 0.1 tolerance then means
exact token-boundary agreement. If the scientific benchmark requires another protocol, add a
separate metric/evaluator and record it, rather than relabeling the built-in score.

Song/music detection needs manual sung/spoken intervals: MUSAN's broad speech/music/noise labels
alone are insufficient. Naturalness, emotion, active-speaker, content-type, translation-QE, and
multimodal-review models need their corresponding human labels. Evaluators themselves are
benchmarked against held-out human labels, not against scores produced by another unvalidated model.

Some research categories deliberately require additional evaluator scores (`suber`,
`event_preservation`, `visual_quality`, `viseme_accuracy`, `text_accuracy`). These are not fabricated
from generic audio or video proxies. Configure independent local evaluators using section 6;
otherwise the report marks the category incomplete.

## 5. Configure local execution

### Built-in adapters

Example Faster-Whisper entry using a pinned local CTranslate2 snapshot:

```yaml
- id: whisper-large-v3-fp16
  name: Faster-Whisper large-v3 float16
  category: asr
  adapter: faster_whisper
  revision: ACTUAL_CHECKPOINT_REVISION_OR_SHA256
  options:
    model: /datasets/models/faster-whisper-large-v3/SNAPSHOT
    device: cuda
    compute_type: float16
    vad: true
    beam_size: 5
```

Existing pipeline providers use `adapter: provider` and `provider: KIND.SLUG` with explicit options.
F5 custom checkpoints can use `ckpt_file`, `vocab_file`, and the matching architecture's `model`.
Verify the exact IndicF5 implementation/checkpoint requirements before treating it as compatible
with the existing F5 provider. A model name is not proof of interchangeable architectures.

Translation uses `translation.openai_compatible`, with an installed local model name and loopback
URL. Blank model names are rejected to prevent accidentally benchmarking the provider's default
under another candidate's label. Record the server model digest, template, quantization, and
generation settings. If comparing translation-specific upstream prompts with OpenDub dubbing
prompts, make those separate configurations.

The `pyannote` adapter scores complete speaker-turn output. The generic diarization provider
adapter instead assigns labels to supplied input segments; its scores must not be presented as
unconstrained full diarization. Never supply reference speaker turns as those input segments.

### Isolated environments

Use one environment per incompatible upstream stack. Pin the upstream repo commit and generate
a lock for that environment. Do not pass shell command strings as an adapter.

```bash
uv venv --python 3.12 ../data/benchmark-envs/qwen-asr
```

Create `../data/benchmark-envs/qwen-asr/requirements.in` containing pinned versions of the upstream
package and its requirements, plus `pydantic`, `pyyaml`, and any OpenDub provider dependencies
actually used. Resolve and install **that environment's** lock:

```bash
uv pip compile ../data/benchmark-envs/qwen-asr/requirements.in \
  --output-file ../data/benchmark-envs/qwen-asr/requirements.lock
uv pip sync --python ../data/benchmark-envs/qwen-asr/bin/python \
  ../data/benchmark-envs/qwen-asr/requirements.lock
```

This is for independent upstream environments, not a replacement for the application's `uv.lock`.
Set the model's `python` to the environment's absolute interpreter path. Built-in workers receive
the repository `server/` on `PYTHONPATH`. Record architecture/CUDA compatibility failures instead
of silently benchmarking a CPU fallback under a GPU label.

### SDK recipes

Recipes avoid writing a custom wrapper when an upstream model has a callable local Python API.
`setup` runs once; `predict` runs for every example. Each step calls `module:callable` or a method
on a saved object. `$inputs`, `$example`, `$directory`, and `$state` references resolve without
`eval`. Numeric path components index tuples/lists. Recipes are trusted executable configuration.

The catalog includes a complete ECAPA recipe. An upstream TTS recipe has this form; replace the
upstream names and argument names with the exact pinned SDK API:

```yaml
adapter: recipe
python: /absolute/path/to/upstream-venv/bin/python
options:
  setup:
    - call: upstream_module:Model.from_pretrained
      args: [/absolute/path/to/pinned/checkpoint]
      save: model
  predict:
    - call: $state.model.generate
      kwargs:
        text: $inputs.text
        reference_audio: $inputs.speaker_reference
      save: generated
    - call: bench.suite.recipe:write_audio
      args: [$directory, $state.generated.0, $state.generated.1]
      save: audio_path
  output:
    audio: $state.audio_path
```

The above is a schema example, not a claimed API for every TTS model. Read the pinned upstream
implementation before configuring it. The bridge also provides `project_rows` for converting
upstream word/turn objects and `cosine` for speaker embeddings. Test each recipe on one development
example before a smoke run. Resolve runtime tokens through `${ENV_NAME}` placeholders.

### Command worker protocol

Use this for an upstream executable or repository requiring custom preprocessing:

```yaml
adapter: command
command:
  - /absolute/path/to/upstream-venv/bin/python
  - /absolute/path/to/worker.py
  - "{request}"
  - "{output}"
cwd: /absolute/path/to/upstream-repo
```

Only whole argv tokens `{request}`, `{output}`, and `{workdir}` are substituted; no shell expansion
occurs. The request JSON includes `version`, `model`, `task`, `seed`, `workdir`, and `examples`.
Each example includes ID, languages, group/tags, and inputs. No ground truth is passed.

The worker must load exactly the configured checkpoint, seed the model, and write **one JSONL
record for every requested ID**. Flush after each example so partial progress survives interruption:

```json
{"id":"line-001","status":"ok","prediction":{"text":"Recognized text"},"seconds":0.83,"timing_kind":"first_call"}
{"id":"line-002","status":"failed","reason":"unsupported input encoding","seconds":0.01}
```

Use the task-specific prediction shape from section 4, absolute artifact paths, finite numbers,
and `subsequent_call` for later examples. Never return references as predictions. Exit nonzero on
failures. Duplicate, unexpected, missing IDs, missing output artifacts, and malformed outputs are
failures. Store generated media under `{workdir}`. Keep environment/package locks with the run.

## 6. Configure independent local scoring

Scoring is a separate monitored process, so the candidate model's process has already exited.
Create a YAML scoring configuration using pinned local evaluator artifacts:

```yaml
asr:
  id: fixed-intelligibility-judge
  name: Fixed Whisper judge
  category: G1_intelligibility
  adapter: faster_whisper
  revision: ACTUAL_JUDGE_REVISION
  options:
    model: /datasets/models/faster-whisper-large-v3/SNAPSHOT
    device: cuda
    compute_type: float16
    vad: false
speaker:
  model: /datasets/models/ecapa/SNAPSHOT
  device: cpu
# Optional: install unbabel-comet in the scorer's isolated environment before enabling.
# comet:
#   model: /datasets/models/comet/checkpoint.ckpt
#   languages: [en, ja, hi]  # ONLY languages verified for this checkpoint
#   gpus: 0
```

Use the same evaluator checkpoints for all models in a comparison. TTS output is transcribed in
the target language. CER is the headline for Japanese and other scripts without whitespace word
boundaries; the reported whitespace-tokenized WER is diagnostic only for those languages. The
ASR judge's own mistakes limit interpretation. Human review is needed for naturalness, identity,
and expressive delivery. Naturalness predictor scores are not human MOS.

For lip sync and specialized metrics, configure `external.CATEGORY` with a local command:

```yaml
external:
  lipsync:
    command:
      - /absolute/path/to/syncnet-venv/bin/python
      - /absolute/path/to/run_syncnet.py
      - --videofile
      - "{video}"
    cwd: /absolute/path/to/syncnet
    timeout: 600
    format: syncnet
```

This parser accepts official `Confidence`/`Min dist` or `LSE-C`/`LSE-D` labels, plus optional AV
offset frames. Point the command at a working evaluator including its required face detection
and preprocessing. Confirm it degrades on deliberately shifted audio. Human-face SyncNet scores
are not automatically valid for anime. Treat unsupported/no-face clips as unscored.

For `format: json`, use `{request}` and `{output}`. The request contains the example, references,
and prediction; write a JSON metric map:

```json
{"visual_quality":{"value":3.7,"higher_is_better":true,"unit":"score","note":"Pinned independent evaluator, revision ..."}}
```

An external evaluator also supports whole tokens `{video}`, `{audio}`, `{workdir}`, and `{python}`.
It must compute scores independently, using the required ground truth. Do not accept scores
reported by the generator itself. Add task-specific evaluator implementations/protocols only
where the named scientific metric can actually be computed; otherwise retain an explicit blocker.

## 7. Run smoke, pilot, and full matrices

Do development tuning before freezing the full manifest. `smoke` selects up to 10 examples per
dataset; `pilot` up to 200; `full` uses every prepared example. Selection is deterministic across
languages/tags and independent of the candidate model. Unsupported languages are recorded.

```bash
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml validate \
  --categories asr translation separation tts diarization song_detection lipsync --strict
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml run \
  --tier smoke --out ../data/benchmark-runs/smoke-v1 --min-available-gib 25 --timeout 1800
.venv/bin/python -m bench suite score ../data/benchmark-runs/smoke-v1
.venv/bin/python -m bench suite report ../data/benchmark-runs/smoke-v1
```

Investigate failures on development examples. Verify output media manually for a sample of each
adapter: nonempty speech, correct requested language/text, no prompt leakage, full audio duration,
usable stem semantics, correct speaker-turn timestamps, and lip-sync output with the supplied
audio. Synthetic fixture scores must never enter quality leaderboards.

```bash
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml run \
  --tier pilot --out ../data/benchmark-runs/pilot-v1 --min-available-gib 25 --timeout 3600
.venv/bin/python -m bench suite score ../data/benchmark-runs/pilot-v1 --ml \
  --scoring-config ../data/benchmarks/scoring.local.yaml
.venv/bin/python -m bench suite report ../data/benchmark-runs/pilot-v1 --bootstrap 200
```

Use pilot timings to estimate full runtime. The planned number of jobs is model × applicable
dataset × repeat. Heavy candidates may need a separate manifest/run with a longer timeout and
all benchmark-owned serving models unloaded. Choose fixed quality and reliability criteria before
examining final test scores. Keep language/dataset-specific requirements in the run notes.

```bash
.venv/bin/python -m bench suite --manifest ../data/benchmarks/suite.local.yaml run \
  --tier full --repeats 3 --strict --out ../data/benchmark-runs/full-v1 \
  --min-available-gib 25 --timeout 14400
.venv/bin/python -m bench suite score ../data/benchmark-runs/full-v1 --ml \
  --scoring-config ../data/benchmarks/scoring.local.yaml
.venv/bin/python -m bench suite report ../data/benchmark-runs/full-v1 --bootstrap 1000
```

`--models ID ...` or `--categories NAME ...` restricts a wave. Use a new output directory for a
different selection, configuration, dataset, code revision, or hardware profile. Separate CPU,
GPU, quantization, and prompt variants. All locally eligible entries must eventually appear in a
full coverage ledger, even if some remain blocked.

To resume, repeat the identical `run` command with `--resume`. Add `--retry-failed` to retry failed
or previously blocked jobs after repairing external availability. Successful results are reused
only when the run fingerprint and prediction/media checksums still match. Configuration/code/data
changes require a new run. A killed worker may leave partial predictions; its whole job is rerun,
not selectively cherry-picked successful examples. `score` can be rerun independently after fixing
or changing evaluators; its scoring fingerprint records the new scoring configuration/code.

## 8. Compare models and run complete-pipeline checks

Reports keep categories, datasets, language pairs, and condition slices separate. They include
completion/failure rates and missing headline metrics. WER/CER are corpus error-count ratios;
translation scores are corpus metrics. Confidence intervals cluster by recording/speaker where
group IDs exist, keeping repeated generations inside their cluster. With only one independent
group, no confidence interval is claimed.

Compare two models within a one-language-pair dataset:

```bash
.venv/bin/python -m bench suite compare ../data/benchmark-runs/full-v1 \
  whisper-large-v3-turbo qwen3-asr --dataset fleurs-ja-test --metric cer --bootstrap 1000
```

The result is `B - A`: negative favors B for CER, positive favors B for chrF++. The comparison uses
shared successful IDs/repeats and states the paired count; examine failures and unmatched coverage
before claiming a winner. Do not rank two scores from different datasets or language coverage.

First-call latency includes lazy model loading; subsequent-call latency does not guarantee that
the upstream provider reused weights. Preserve that distinction. Worker timing excludes scoring;
job wall time includes process startup. RTF uses input audio duration for processing tasks and
generated duration for TTS. Whole-device GPU memory and host available memory include other
workloads; null GPU memory is expected on unsupported unified-memory devices.

For pipeline evaluation, register a `pipeline` JSONL dataset with source video, explicit source
and target languages, and condition tags. Add `adapter: pipeline` configurations with
`options.settings.defaults` and `options.settings.providers`, following
`configs/providers.example.yaml`. These settings are written only inside that run's private
worker directory. Set `options.song_mode: keep_original` for song preservation cases. The default
`pipeline-mock` is a plumbing baseline only.

Run a fixed baseline, then substitute one shortlisted category winner at a time, then test the
promising combinations. Use the same held-out videos. Add independent translation, timing, song
preservation, and human-quality evaluation; the legacy pipeline metrics alone do not establish
end-to-end quality. Keep external serving processes within the same memory budget.

## 9. Human review

```bash
.venv/bin/python -m bench suite review ../data/benchmark-runs/full-v1 \
  --out ../data/benchmark-runs/full-v1-review --count 100 --raters 3
```

`count` selects examples and includes all model outputs for those examples. Give raters only the
media, reference media, and `ratings.csv`. Keep `private-key.json` from raters. The CSV rows are
randomized, artifact filenames are blinded, and the source/speaker-reference media are included
when available. Use qualified bilingual listeners for adequacy and suitable listeners for voice
identity and timing. Scores are 1–5; leave inapplicable dimensions blank and document the rubric.

After collecting ratings from at least three distinct people per applicable sample/dimension:

```bash
.venv/bin/python -m bench suite ratings ../data/benchmark-runs/full-v1-review --min-raters 3
```

The hosted OpenCode model must not fill these cells and call them human ratings. Until ratings
exist, report human evaluation as pending while finishing objective benchmarks.

## 10. Deliverables and stopping criteria

Keep the following under the run directory:

- `plan.json`: frozen model/dataset configuration, selected IDs, checksums, code fingerprint.
- `environment.json`: Python/packages, hardware, repository revision and dirty-state record.
- `index.json`: every scheduled job and its outcome, including exclusions and blockers.
- `jobs/*/request.json`, `predictions.jsonl`, `worker.log`, `result.json`, generated artifacts.
- `scores.json`, `summary.json`, `summary.csv`, `report.md`, and paired comparison JSON files.
- Scoring configuration, upstream environment locks, exact downloaded checkpoint identities,
  dataset license/provenance records, human-review forms/results, and representative failures.

Write a final assessment identifying best quality, fastest, and lowest-memory configurations per
category/language. Explain tradeoffs with measured values and completion rates. Separate observed
results from missing data, missing packages, missing adapters/evaluators, unsupported languages,
gated weights, timeouts, memory stops, and inference failures. List model-training overlap and
evaluation limitations that affect the interpretation.

The infrastructure task is complete when commands and checks pass. The scientific benchmarking
task is complete only when every in-scope local candidate has a recorded outcome, category scores
have appropriate references, failures are accounted for, and recommended pipeline combinations
have been evaluated. Do not claim every catalog entry has been benchmarked merely because a
coverage report exists. Never invent scores or silently switch models to clear an error.

## Primary references

- [FLEURS dataset](https://huggingface.co/datasets/google/fleurs)
- [LibriSpeech releases](https://www.openslr.org/12/)
- [FLORES+ dataset](https://huggingface.co/datasets/openlanguagedata/flores_plus)
- [MUSDB18 and MUSDB18-HQ](https://sigsep.github.io/datasets/musdb.html)
- [MUSAN dataset](https://www.openslr.org/17/)
- [AMI corpus and annotations](https://groups.inf.ed.ac.uk/ami/corpus/)
- [Seed-TTS evaluation data](https://github.com/BytedanceSpeech/seed-tts-eval)
- [SacreBLEU metric signatures](https://github.com/mjpost/sacrebleu)
- [COMET local evaluation](https://github.com/Unbabel/COMET)
- [Qwen3-ASR and forced alignment](https://github.com/QwenLM/Qwen3-ASR)
- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)
- [WhisperX](https://github.com/m-bain/whisperX)
- [pyannote community diarization](https://huggingface.co/pyannote/speaker-diarization-community-1)
