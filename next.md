# Next

## Experiment: overlapping speech

**Status:** Proposed for a future trial.

Handle passages where people speak simultaneously by recovering each voice, transcribing it
separately, and preserving the overlap in the dub. Start with two simultaneous speakers;
the total number of speakers across the video can still be estimated automatically.

### Proposed approach

1. **Detect speakers and overlap before final transcription.** Evaluate Pyannote Community-1
   on the separated dialogue stem. Retain its regular speaker timeline, including overlapping
   turns. Its exclusive output removes overlap. This requires installing pyannote.audio (the
   `diarization` extra, which the Docker image does not include) and obtaining access to the
   gated Hugging Face model. The existing `diarization.pyannote` provider loads
   `pyannote/speaker-diarization-3.1`, not Community-1; today Community-1 is wired only into the
   benchmark suite (`pyannote` adapter in `server/bench/suite/adapters.py`). OpenDub's current
   diarization interface (`DiarizationProvider.diarize` in `server/app/providers/base.py`)
   returns one label per existing ASR segment; extend it to expose turns
   and overlap intervals before assigning transcripts. Two existing pieces do not cover this:
   `diarization/_overlap.py` reduces pyannote's turns to that single label per segment (the turn
   with the largest time overlap wins), and `diarization/ecapa_cluster.py` embeds each transcribed
   line as a whole, so neither can represent two voices inside one line.
2. **Separate overlapping passages.** Trial MossFormer2_SS_16K on those passages with surrounding
   context. Its supplied configuration separates two simultaneous voices. Match the output
   tracks to clean solo speech using ECAPA embeddings; check for speaker swaps between windows,
   leakage of the other voice, and duplicated speech. Verify compatibility with the current
   Docker/CUDA environment before adopting it.
3. **Transcribe and dub each voice independently.** Run ASR on each separated track and map its
   timestamps back to the original timeline. Store separate segments with overlapping timestamps,
   each with one speaker ID, transcript, and TTS take. Keep the isolated source audio for emotion
   prompts and prefer clean solo passages for voice-cloning references.
4. **Mix simultaneous takes additively.** `assemble_track` in
   `server/app/pipeline/audio.py` currently overwrites earlier clips when timestamps overlap.
   Sum the voices with suitable headroom and output level control. Also review the pacing logic
   in the mix stage of `server/app/pipeline/stages.py`, which uses the next line to limit a
   take's extension (a long take may run on only until `_RUN_ON_GAP`, 0.1 s, before the next
   line starts). For projects dubbed from an imported English SRT script, `require_english_text`
   in the same file refuses to synthesize when two dubbed segments overlap in time; that check
   would have to allow intended overlaps.

### Trial and acceptance checks

- Start with artificial mixtures of known clean lines, then evaluate real Japanese dialogue
  with overlap from the bench projects.
- Compare against the current pipeline for recovery of both speakers' words, correct speaker
  assignment, duplicate transcripts, and audible voice leakage.
- Confirm both generated voices remain audible during overlap and that solo passages retain
  their original behavior.
- Flag uncertain passages for review. Similar voices, shouting, and three or more simultaneous
  speakers need separate evaluation; do not assume a successful two-voice trial covers them.

### References

- [Pyannote Community-1 model and setup](https://huggingface.co/pyannote/speaker-diarization-community-1)
- [MossFormer2_SS_16K model](https://huggingface.co/alibabasglab/MossFormer2_SS_16K)
- [Two-speaker separation configuration](https://github.com/modelscope/ClearerVoice-Studio/blob/main/clearvoice/clearvoice/config/inference/MossFormer2_SS_16K.yaml)
- [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio)
