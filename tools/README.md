# Batch and evaluation tools

- [Demo batch](demo/) contains the scripts and source manifests used for the demo run.
- [Bandit evaluation](bandit_eval/) compares Demucs and Bandit-v2. Set
  `OPENDUB_EVAL_PROJECT` to the project directory containing `audio/original.wav`,
  `audio/vocals.wav` and `audio/background.wav`. Run `compare.py` followed by
  `analysis.py`, `ast_speech.py` and `envelope.py`, passing the same output directory
  under `data/` as the first argument to each. These scripts assume local model
  dependencies and cached weights. Listening windows and speaker checks are specific to
  the original experiment.
- [Lip sync validation](lipsync_validation/) contains standalone GPU diagnostics from
  the anime experiments. They expect prepared scenes and model files in the container
  under `/app/data/lipsync-anime-validation` and the corresponding external runtimes.
  Media, weights and third-party runtime checkouts are excluded.
