# IndexTTS-2.5 versus Chatterbox on the JA→EN voice-comic bench

This report compares two voice-cloning text-to-speech (TTS) providers on one Japanese-to-English
dub. It also summarizes the IndexTTS licence and records how the model was first installed.

> **Update (Nov 2026).** This is a record of the 21 Oct 2026 comparison. Its numbers have not been
> re-measured. What has changed since:
>
> - IndexTTS now runs in Docker. `docker compose up -d --wait` starts its worker as the `indextts`
>   service alongside the server, and the server reaches it through the provider's `endpoint`
>   option (`indextts:7000`, set by `OPENDUB_TTS_INDEXTTS_ENDPOINT` in `docker-compose.yml`). The
>   host install under "Install notes" was removed on 24 Oct 2026.
> - The re-sample rule tested in the follow-up section is part of the shipped provider
>   (`server/app/providers/tts/indextts.py`).
> - The helper scripts named below (`gen_indextts.py`, `eval_takes.py`) and the takes under
>   `out/full_default/` lived in a session scratchpad. They are not in the repository.

Date: 2026-10-21. Project `prj_e5bac7ca` (bench:heroine_tarumono_voice_comic, 866 s, 204 spoken
lines, 6 speakers from `diarization.ecapa_cluster`, dialogue stem from `separation.bandit_v2`,
translations from the glossary-aware Ollama pass of the same day). Both providers ran with their
defaults and 3 candidate takes per line:

- `tts.chatterbox`: English model, cloned from each line's own source audio (`reference: segment`),
  delivery hints on. These are the takes already in the project (synthesized 14:37–14:48 UTC).
- `tts.indextts`: IndexTTS-2.5, bf16, timbre prompt = the speaker's identity reference
  (`reference: speaker`), emotion prompt = the line's own source audio (`emo_alpha: 0.8`),
  `max_stretch: 1.5`. Generated out of band with the real provider and worker
  (scratchpad `gen_indextts.py`), so the project itself was not touched.

Scoring used the same script for both providers (`eval_takes.py`):

- **Speech span**: from the first to the last sample above −45 dBFS. The **slot** is the length of
  the original line, which the dubbed take has to fit.
- **Read-back**: faster-whisper `large-v3` transcribes each take. WER (word error rate, lower is
  better) is measured against `translated_text` after punctuation/case stripping.
- **Identity**: SpeechBrain ECAPA-TDNN cosine (a voice-similarity score, higher is closer) between
  the take and the speaker's `speakers/<id>/reference.wav`, and, separately, the line's own source
  audio.
- **Pitch**: librosa YIN on the take and on the original line from `audio/vocals.wav`; per-line
  correlation of the p90−p10 range and of the median f0 (f0 is the fundamental frequency, the
  pitch of the voice).

## Side by side

| metric | Chatterbox | IndexTTS-2.5 |
|---|---|---|
| lines scored | 204 | 204 |
| speech / slot, median | 0.96 | 1.00 |
| speech / slot, p10–p90 | 0.71–1.19 | 0.89–1.13 |
| lines under 0.8× slot | 15% | 3% |
| lines over 1.25× slot | 8% | 6% |
| lead-in silence, median s | 0.10 | 0.13 |
| chars / s spoken, median | 15.2 | 14.6 |
| Whisper large-v3 read-back WER (mean) | 0.172 | 0.109 |
| lines with WER > 0.5 | 16 | 7 |
| lines read back perfectly (WER 0) | 149 | 138 |
| ECAPA cosine to the speaker reference, mean | 0.349 | 0.410 |
| ECAPA cosine to the speaker reference, median | 0.359 | 0.424 |
| ECAPA cosine to the line's own source audio, mean | 0.483 | 0.392 |
| pitch-range correlation with the original, per line | 0.28 | 0.28 |
| median-f0 correlation with the original | 0.87 | 0.88 |
| f0 offset vs the original, semitones | −1.7 | −0.2 |
| pitch range p90−p10, median semitones (original 10.7) | 10.8 | 10.7 |

Per speaker (ECAPA to reference, WER; Chatterbox → IndexTTS):

| speaker | lines | ECAPA | WER |
|---|---|---|---|
| Speaker 1 | 39 | 0.19 → 0.25 | 0.10 → 0.05 |
| Speaker 2 | 44 | 0.44 → 0.47 | 0.06 → 0.06 |
| Speaker 3 | 54 | 0.29 → 0.43 | 0.32 → 0.28 |
| Speaker 4 | 26 | 0.40 → 0.42 | 0.31 → 0.05 |
| Speaker 5 | 14 | 0.37 → 0.46 | 0.03 → 0.02 |
| Speaker 6 | 27 | 0.48 → 0.47 | 0.11 → 0.03 |

How to read it:

- **Identity.** IndexTTS is closer to every speaker's reference (0.41 vs 0.35 mean cosine) and the
  gain is largest where Chatterbox was weakest (Speaker 3: 0.29 → 0.43). Chatterbox is closer to
  the *line's own* audio (0.48 vs 0.39) because that is what it cloned from; IndexTTS takes its
  timbre from the 15 s identity prompt and only the emotion from the line. The Oct 20 figure of
  0.13 for Chatterbox was measured against the old single-speaker reference and is not
  comparable; the project was re-diarized into six speakers on Oct 21.
- **Intelligibility.** Mean WER drops from 0.17 to 0.11 and the catastrophic lines halve
  (16 → 7 with WER > 0.5). Chatterbox still has more word-perfect lines; IndexTTS's small errors
  are mostly Japanese names ("Uchida-san" → "Yuka Dasan") and dropped punctuation pauses.
- **Pacing.** The duration factor does what it promises: the first take lands within 15% of the
  slot on 41% of lines, the chosen take on 80%, and the p10–p90 band tightens from 0.71–1.19 to
  0.89–1.13. 85 lines needed one take, 94 two, 25 three (348 takes for 204 lines). Lines under
  0.8× the slot drop from 15% to 3%, which is where the mix stage's atempo clamp used to bite.
- **Delivery.** Pitch-range correlation with the original is unchanged (0.28 for both; the
  original's range is 10.7 semitones, both dubs match it in the median), median-f0 tracking is the
  same (0.87/0.88), and IndexTTS sits 1.5 semitones closer to the original pitch. The emotion
  prompt keeps shouted and soft lines distinct but does not make the per-line range track the
  original any better than Chatterbox's hint words did.

### Lines worth listening to

The Chatterbox take is `audio/segments/<seg>/take_1.wav` in the project. The IndexTTS take is the
same line's later take from the server-side IndexTTS dub, or `out/full_default/<seg>.wav` in the
Oct 21 session scratchpad (no longer available; see the update at the top).

| line | speaker, hint, text | why |
|---|---|---|
| `seg_c4f6cba5` @450 s | Speaker 3, slow, "This is where I ran during track team camp." | identity: ECAPA 0.13 → 0.64; Chatterbox filled 29% of a 9.9 s slot, IndexTTS 76% |
| `seg_376fd0e8` @128 s | Speaker 3, slow, "Please let us pass the preliminary rounds of the Interhigh…" | identity 0.28 → 0.75 on a 10 s line; IndexTTS runs 1.4× the slot (stretch limit) |
| `seg_7bb907e5` @297 s | Speaker 2, shouting/animated, "Mmm, delicious!" | shouted delivery through the emotion prompt (ECAPA 0.14 → 0.40) |
| `seg_85a25ebc` @109 s | Speaker 2, soft/slow, "Huh? You don't know what 'love and hate' means?" | soft delivery, WER 0.10 → 0 |
| `seg_61f62768` @649 s | Speaker 1, loud/animated, "What? You think we're weak?" | loud line, both intelligible; compare energy |
| `seg_5f00ea24` @346 s | Speaker 3, animated, "You go, Mayu." | IndexTTS miss: heard as "Hugo! Mayu!" |
| `seg_ab0f8219` @319 s | Speaker 3, whispering, "Guh." | IndexTTS hallucination: 2.8 s "Thanks for watching!" for a 0.42 s interjection |
| `seg_dea95742` @698 s | Speaker 1, animated/slow, "It's so much fun!" | 18.7 s slot for a short line: Chatterbox repeated the line, IndexTTS fills 33% |

### Weak spots seen

- Very short interjections ("Guh.", "Hm.") can hallucinate a long unrelated phrase; the runaway
  guard (3× slot + 3 s) does not catch a 2.8 s take in a 0.4 s slot. With the first-take ratio
  beyond the 1.5× stretch range on 49 lines, stretching alone left 12 of them more than 2× off;
  re-sampling those (a new seed at the stretch limit) is the obvious fix — see the follow-up below.
- Japanese names are pronounced by the English token path; the glossary's pronunciation field
  helps here as it does for Chatterbox.
- Speed. The full run shared the GPU with a second IndexTTS worker (the server-side dub of the
  same project): median 6.6 s per line, mean 8.4 s including re-fits, 1712 s for 204 lines.
  Measured alone on the GB10 (bf16, the 49-line follow-up below): 3.05 s per take, 6.3 s per
  line median for lines that needed two or three takes, 21–33 s to load the model once per
  server process. Chatterbox was about 4 s per line with 3 candidates on Oct 20.

### Follow-up: re-sample when no allowed stretch can land the take

After the full run the provider was changed so that a take whose required duration factor falls
outside the `max_stretch` range draws a new sample (new seed) at the limit instead of stretching
the same one. The 49 lines whose first take was outside the 1.5× range were regenerated alone on
the GPU and scored the same way:

| 49 hard lines | Chatterbox | IndexTTS, stretch only | IndexTTS, re-sample rule |
|---|---|---|---|
| chosen take within 15% of the slot | – | 24 | 31 |
| chosen take more than 2× off the slot | – | 10 | 4 |
| read-back WER (mean) | 0.412 | 0.224 | 0.206 |
| ECAPA cosine to the speaker reference | 0.330 | 0.410 | 0.393 |

Projected over the whole set (the other 155 lines are unchanged by the rule): WER 0.105,
ECAPA 0.406, speech/slot p10–p90 0.90–1.12, 2% of lines under 0.8× and 5% over 1.25× the slot.
What the rule fixes and what it does not: "Huh?" in a 0.18 s slot went from 11.8× to 1.5×, "Yes."
(0.4 s) from 4.4× to 2.6×, "Guh." (0.42 s) from a 2.8 s "Thanks for watching!" to a 1.2 s "Good."
(still 2.9×). Sub-second interjections remain the model's weak spot: it rarely produces less than
about a second of audio. The 18.7 s slot for "It's so much fun!" now gets a 19 s take that
Whisper hears as the line plus babble; that slot is a segmentation problem, not a TTS one.

## The bilibili Model Use License (IndexTTS-2.5 weights and code)

Both the GitHub checkout (`LICENSE`) and the Hugging Face weights carry the same "bilibili Model
Use License Agreement" (tagged `license: other` on the Hub). Summary of what matters for OpenDub;
this is a reading of the text, not legal advice:

- **Grant (§2.1).** Worldwide, non-exclusive, non-transferable, royalty-free licence to download,
  run, modify, fine-tune and distribute the Model and Derivative Works. Commercial use is not
  excluded by the licence itself.
- **Size thresholds (§2.2).** If you or any affiliate had **more than 100 million monthly active
  users in the preceding calendar month**, or **more than RMB 1 billion annual revenue in the
  preceding calendar year**, you must request a separate licence from bilibili, which they may
  grant at their sole discretion, and you have no rights under the agreement until they grant it
  in writing. Below those thresholds the standard grant applies.
- **Outputs are Derivative Works (§1.5).** "Derivative Work" explicitly includes model outputs and
  anything based on them, so a dubbed track is one. Two obligations follow: every copy of a
  Derivative Work you Use must retain the copyright notices and a copy of the agreement (§3.4 b),
  and if you distribute one, its page or documentation must carry bilibili's "modifications are
  not endorsed, warranted or guaranteed by the original right-holder" statement (§4.1 a).
- **No training other models (§3.4 c).** The Model and its outputs may not be used to improve any
  AI model other than IndexTTS itself, its derivatives, or non-commercial models.
- **Use restrictions (§4).** Nothing unlawful in the jurisdiction of use (false information,
  discriminatory content, privacy infringement); third-party data or weights you combine with it
  are your responsibility; no deployment in high-risk settings (medical diagnosis, autonomous
  driving, military, critical infrastructure, large-scale biometric surveillance, automated
  credit or employment decisions) unless you carry all compliance yourself.
- **Liability (§3, §4.3).** AS IS, no warranties, no damages; you indemnify bilibili for claims
  arising from your use or your Derivative Works.
- **Termination (§5).** Revocable on breach (delete all copies); automatic termination if you or
  an affiliate sue bilibili alleging the Model infringes your rights; no trademark rights.
- **Law (§6, §9).** PRC law, Shanghai Arbitration Commission; the Chinese text prevails over the
  English one. New licence versions apply only to later uses (§8).
- **Repository disclaimer.** The checkout's `DISCLAIMER` (Chinese, March 2025, a template with
  unfilled placeholders) additionally says the project is for research, learning and lawful
  creative use, and lists forbidden uses: cloning political or public figures or any person
  without authorisation, fraud, misinformation, content involving minors, and "using synthesized
  voices for commercial purposes without authorisation". Dubbing a licensed show with the cast's
  consent is the authorised case; cloning a voice you do not have rights to is not.

For comparison, Chatterbox is MIT (with a Perth watermark that OpenDub currently disables because
the package's `pkg_resources` import is broken) and F5-TTS weights are CC BY-NC 4.0.

## Install notes (NVIDIA GB10, aarch64, CUDA 13, no sudo)

This section describes the host install used for the evaluation. It was removed on 24 Oct 2026;
the Docker setup that replaced it is described at the end of the section.

Everything lived under `~/.local/share/opendub/models/indextts/`: `repo/` (index-tts at
d9e41aa), `repo/.venv` (uv-managed CPython 3.12.15) and `checkpoints/` (7 GB: IndexTTS-2.5 minus
the optional 1.2 GB Qwen emotion-from-text model, plus `hf_cache/` with w2v-bert-2.0, BigVGAN,
CAMPPlus and the MaskGCT codec). Upstream's `uv sync` does not work here: its lock pins torch
2.8+cu128 and WeTextProcessing, whose `pynini` dependency has no aarch64 wheels. `requirements-gb10.txt`
next to the checkout keeps upstream's pins where they matter (transformers 4.52.1, because the GPT
code vendors transformers internals; tokenizers 0.21; numpy 2.2.6) and swaps in PyPI torch 2.13 /
torchaudio 2.11 (CUDA 13 builds on aarch64) and the pure-python `wetext` normalizer, which the
runner patches in when `tn` is missing. Weights were fetched over IPv4; run with `HF_HUB_OFFLINE=1`.
Settings: `tts.indextts` with `repo_dir` and `model_dir` pointing at those directories;
`python_bin` defaults to the checkout's `.venv`.

**Update (24 Oct 2026).** This setup runs in Docker instead, and the host install above was
removed. The `indextts` image (the `indextts` target in the `Dockerfile`) installs the same pins
(`docker/indextts-requirements.txt`) on the shared torch layer. The checkpoints live in the
`opendub_models` volume at `/models/indextts/checkpoints`, and the server reaches the worker
through the provider's `endpoint` (`indextts:7000`).
