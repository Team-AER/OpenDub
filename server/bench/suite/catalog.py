"""Explicit coverage of the repository's local shortlist, including research-only categories.

Names here are candidates from model-shortlist.md, not assertions that weights are installed or
that upstream APIs/licenses/language claims have been verified. Unknown configurations stay visible.
"""
from __future__ import annotations

from .schema import Category, ModelSpec, Suite

# category: (task, required headline metrics, suggested evaluation data)
CATEGORIES = {
    "separation": ("separation", ["si_sdr", "si_sdri"], ["MUSDB18-HQ test", "OpenDub speech mixtures"]),
    "asr": ("asr", ["cer", "wer"], ["FLEURS test", "LibriSpeech test-clean/test-other"]),
    "translation": ("translation", ["chrf++", "bleu"], ["FLORES+ devtest", "OpenDub dialogue translations"]),
    "tts": ("tts", ["round_trip_cer", "degenerate"], ["Seed-TTS eval", "OpenDub held-out speakers"]),
    "lipsync": ("lipsync", ["lse_c", "lse_d"], ["OpenDub live-action talking heads"]),
    "diarization": ("diarization", ["der", "jer"], ["AMI official test partition"]),
    "song_detection": ("detection", ["f1", "event_f1"], ["MUSAN with interval annotations", "OpenDub songs"]),
    "G2_speaker_similarity": ("verification", ["eer"], ["Held-out positive/negative speaker pairs"]),
    "G1_intelligibility": ("asr", ["cer", "wer"], ["FLEURS test", "LibriSpeech test-other"]),
    "G3_naturalness": ("regression", ["spearman", "mae"], ["Audio with held-out human MOS ratings"]),
    "G5_lipsync_judge": ("regression", ["spearman"], ["Human-rated AV sync and known-offset negatives"]),
    "G4_emotion_judge": ("classification", ["macro_f1"], ["Human-labeled OpenDub emotion clips"]),
    "G6_multimodal_review": ("regression", ["spearman", "mae"], ["Human-rated OpenDub outputs"]),
    "A2_enhancement": ("enhancement", ["si_sdri"], ["OpenDub clean/noisy paired audio"]),
    "A3_speech_music": ("detection", ["f1", "event_f1"], ["MUSAN plus manual singing intervals"]),
    "A5_alignment": ("alignment", ["boundary_recall_100ms", "word_coverage"], ["Manually timed words"]),
    "A7_embeddings": ("verification", ["eer"], ["Held-out positive/negative speaker pairs"]),
    "A8_delivery": ("classification", ["macro_f1"], ["Human-labeled delivery/emotion clips"]),
    "B1_active_speaker": ("classification", ["macro_f1"], ["Face-track speaking/non-speaking labels"]),
    "B2_shot_boundary": ("boundary", ["boundary_f1"], ["Manually labeled OpenDub shot cuts"]),
    "B3_ocr": ("ocr", ["cer"], ["OpenDub frames with human text transcriptions"]),
    "B4_content_type": ("classification", ["macro_f1"], ["OpenDub anime/live-action/mixed clips"]),
    "C1_segmentation": ("boundary", ["boundary_f1"], ["Human dub-line boundary token offsets"]),
    "C4_translation_qe": ("regression", ["spearman", "mae"], ["Human translation adequacy/MQM ratings"]),
    "C5_g2p": ("text", ["cer"], ["Held-out pronunciation lexicon in a fixed phone alphabet"]),
    "C6_condensation": ("translation", ["suber"], ["Human condensed subtitles with timing"]),
    "D6_voice_conversion": ("tts", ["round_trip_cer", "speaker_similarity"], ["Held-out speaker pairs"]),
    "D7_nonverbals": ("tts", ["event_preservation"], ["Human-labeled laughs/breaths/cries"]),
    "D8_s2st": ("tts", ["round_trip_cer"], ["Parallel speech with target transcripts"]),
    "E1_timing": ("tts", ["duration_error", "degenerate"], ["OpenDub speech with target durations"]),
    "E2_bandwidth": ("enhancement", ["si_sdr"], ["Held-out paired low/full-bandwidth audio"]),
    "E3_scene_matching": ("enhancement", ["si_sdr"], ["Dry/wet paired speech and room responses"]),
    "E5_watermark": ("watermark", ["bit_error_rate"], ["Audio with known bit payloads and codec attacks"]),
    "F2_mouth_restoration": ("video", ["visual_quality"], ["Paired degraded/clean face crops"]),
    "F3_animation": ("video", ["viseme_accuracy"], ["Manually labeled animated mouth timing"]),
    "F4_text_editing": ("video", ["text_accuracy", "visual_quality"], ["Frames with target text and masks"]),
    "E4_loudness": ("regression", ["mae"], ["BS.1770 fixtures with reference LUFS values"]),
    "C3_viseme": ("lipsync", ["lse_c", "lse_d"], ["Live-action utterances with target scripts"]),
    "pipeline": ("pipeline", ["tts.degenerate_take_rate", "mix.integrated_lufs"], ["OpenDub video cases"]),
}

# A stable ID per candidate; grouped names from the research document are expanded explicitly.
EXTERNAL = {
    "separation": "bandit-v2|Bandit v2;bandit-plus|BandIt Plus DnR v2;banquet|Banquet",
    "asr": "calm-whisper|Calm-Whisper;parakeet-tdt-v3|Parakeet TDT 0.6B v3;"
           "crisper-whisper|CrisperWhisper;granite-speech|Granite Speech 4.1 2B;"
           "canary-qwen|Canary-Qwen-2.5B;cohere-transcribe|Cohere Transcribe 2B;ark-asr|ARK-ASR 3B",
    "tts": "voxcpm2|VoxCPM2;indextts-2.5|IndexTTS 2.5;chatterbox-multilingual|Chatterbox Multilingual v3;"
           "cosyvoice3|CosyVoice 3;kokoro|Kokoro-82M;fish-s2|Fish Audio S2;step-audio-editx|Step-Audio-EditX;"
           "moss-tts|MOSS-TTS;dots-tts|dots.tts 2B;confucius4|Confucius4-TTS;"
           "higgs-v3|Higgs Audio v3;orpheus|Orpheus 3B;omnivoice|OmniVoice;indicf5|IndicF5",
    "lipsync": "musetalk|MuseTalk 1.5;infinitetalk|InfiniteTalk;keysync|KeySync;ltx-lipdub|LTX-2.3 IC-LoRA LipDub",
    "diarization": "diarizen|DiariZen;sortformer-v2|NVIDIA Streaming Sortformer v2",
    "G2_speaker_similarity": "redimnet2-b3|ReDimNet2 B3;redimnet2-b4|ReDimNet2 B4;"
                             "redimnet2-b5|ReDimNet2 B5;redimnet2-b6|ReDimNet2 B6;"
                             "wespeaker|WeSpeaker ResNet293-LM;ecapa|SpeechBrain ECAPA;resemblyzer|Resemblyzer",
    "G1_intelligibility": "parakeet|Parakeet 0.6B v3;canary|Canary-1B-v2;voxtral|Voxtral Small 24B",
    "G3_naturalness": "utmosv2|UTMOSv2;distill-mos|Distill-MOS;nisqa|NISQA;dnsmos|DNSMOS;"
                      "ttsds2|TTSDS2;audiobox|Audiobox Aesthetics",
    "G5_lipsync_judge": "synchformer|Synchformer;syncnet|SyncNet;av-hubert|AV-HuBERT",
    "G4_emotion_judge": "odyssey-ser|Odyssey 2024 WavLM SER;emotion2vec|emotion2vec+ large",
    "G6_multimodal_review": "qwen3-omni|Qwen3-Omni-30B-A3B;audio-flamingo|Audio Flamingo 3;"
                            "ollama-review|Text LLM review via Ollama",
    "A2_enhancement": "unipase|UniPASE;clearervoice|ClearerVoice-Studio;resemble|Resemble Enhance;"
                      "deepfilternet3|DeepFilterNet3;anyenhance|AnyEnhance;mel-roformer|Mel-Band RoFormer",
    "A3_speech_music": "ced|CED;ina|inaSpeechSegmenter;whisper-at|Whisper-AT;sr-sad|SR-SAD",
    "A5_alignment": "ctc-aligner|ctc-forced-aligner;mms-fa|MMS_FA;mfa|MFA 3.x;charsiu|Charsiu;bfa|BFA",
    "A7_embeddings": "redimnet2|ReDimNet2;wespeaker|WeSpeaker;ecapa|ECAPA;resemblyzer|Resemblyzer;"
                     "cam-plus|CAM++;eres2net|ERes2NetV2",
    "A8_delivery": "dsp-prosody|Measured prosody DSP;emotion2vec|emotion2vec+ large;"
                   "qwen3-omni|Qwen3-Omni;audeering|audeering wav2vec2 SER",
    "B1_active_speaker": "lr-asd|LR-ASD;light-asd|Light-ASD;talknet|TalkNet;loconet|LoCoNet;"
                         "scrfd-bytetrack|SCRFD plus ByteTrack",
    "B2_shot_boundary": "transnetv2|TransNetV2;pyscenedetect|PySceneDetect;omnishotcut|OmniShotCut",
    "B3_ocr": "qwen3-vl-8b|Qwen3-VL 8B;qwen3-vl-32b|Qwen3-VL 32B;pp-ocrv6|PP-OCRv6;"
              "easyocr|EasyOCR;surya2|Surya 2",
    "B4_content_type": "siglip2|SigLIP 2 plus linear head;deepghs|deepghs anime_classification;"
                       "qwen3-vl|Qwen3-VL 8B",
    "C1_segmentation": "sat|SaT sat-12l-sm;shas|SHAS",
    "C4_translation_qe": "metricx25|MetricX-25-QE;gemba-v2|GEMBA-v2;gemspaneval|GemSpanEval 27B;"
                         "cometkiwi|COMETKiwi;xcomet|XCOMET",
    "C5_g2p": "misaki|misaki;nemo-text|nemo-text-processing;openphonemizer|OpenPhonemizer;"
              "charsiu-g2p|CharsiuG2P;espeak|espeak-ng",
    "C6_condensation": "suber|SubER metric tool",
    "D6_voice_conversion": "vevo2|Vevo2;chatterbox-vc|Chatterbox VC;seed-vc|Seed-VC;knn-vc|kNN-VC;freevc|FreeVC",
    "D7_nonverbals": "passthrough|Pass-through splicing with CED or BEATs;"
                     "step-audio-editx|Step-Audio-EditX;multilinguahah|MultiLinguahah",
    "D8_s2st": "hibiki-zero|Hibiki-Zero 3B;hibiki|Hibiki 1.7B;uniss|UniSS",
    "E1_timing": "signalsmith|Signalsmith Stretch;rubberband|Rubber Band R3;atempo|ffmpeg atempo",
    "E2_bandwidth": "ap-bwe|AP-BWE;hifi-sr|HiFi-SR;audiosr|AudioSR;flashsr|FlashSR;"
                    "voicefixer|VoiceFixer;open-miipher2|Open-Miipher-2",
    "E3_scene_matching": "buddy|BUDDy;rec-rir|Rec-RIR;st-ito|ST-ITO",
    "E5_watermark": "audioseal|AudioSeal;silentcipher|SilentCipher;wavmark|WavMark;c2pa|c2pa-python",
    "F2_mouth_restoration": "annulus|Classical annulus matching;gfpgan|GFPGAN;svfr|SVFR;"
                            "pgtformer|PGTFormer;dvface|DVFace;rgfvr|RGFVR;codeformer|CodeFormer;"
                            "keep|KEEP;dicface|DicFace",
    "F3_animation": "rhubarb|Rhubarb;anisora|AniSora V3.2",
    "F4_text_editing": "overlay|Overlay export;qwen-image-edit|Qwen-Image-Edit 20B;"
                       "propainter|ProPainter;diffueraser|DiffuEraser",
    "E4_loudness": "pyloudnorm|pyloudnorm;libebur128|libebur128",
    "C3_viseme": "reranking|Local LLM N-best reranking plus SyncNet",
}


def default_suite() -> Suite:
    categories = {name: Category(task=task, primary_metrics=metrics, datasets=datasets)
                  for name, (task, metrics, datasets) in CATEGORIES.items()}
    models = []
    def add(uid, name, category, adapter="provider", **kwargs):
        models.append(ModelSpec(id=uid, name=name, category=category, adapter=adapter, **kwargs))
    add("demucs-htdemucs", "Demucs htdemucs", "separation", provider="separation.demucs",
        options={"model": "htdemucs", "device": "auto"})
    for checkpoint in ("large-v3-turbo", "large-v3", "medium", "small", "base"):
        add(f"whisper-{checkpoint}", f"Faster-Whisper {checkpoint}", "asr", "faster_whisper",
            options={"model": checkpoint, "device": "auto", "compute_type": "auto", "vad": True})
    add("qwen3-asr", "Qwen3-ASR-1.7B", "asr", "qwen_asr",
        options={"model": "Qwen/Qwen3-ASR-1.7B"})
    add("whisperx", "WhisperX", "asr", "whisperx", options={"model": "large-v3"})
    for uid, name, model in [("qwen3-30b", "Qwen3 30B instruct", "qwen3:30b-instruct"),
                             ("hunyuan-mt", "Hunyuan-MT-7B", ""), ("hy-mt1.5", "HY-MT1.5-7B", ""),
                             ("hy-mt1.5-1.8b", "HY-MT1.5-1.8B", ""),
                             ("seed-x", "Seed-X-PPO-7B", ""), ("towerplus9b", "TowerPlus-9B", ""),
                             ("towerplus72b", "TowerPlus-72B", "")]:
        add(uid, name, "translation", provider="translation.openai_compatible",
            language_role="both", options={"base_url": "http://127.0.0.1:11434/v1", "model": model,
                                            "temperature": 0.0},
            notes="Set an installed local model name and its immutable digest before running.")
    add("f5tts", "F5-TTS stock", "tts", provider="tts.f5_tts", languages=["en", "zh"],
        language_role="target", options={"model": "F5TTS_v1_Base", "segment_style": False})
    for mode, suffix in [("clone", "Base"), ("custom_voice", "CustomVoice")]:
        add(f"qwen3-tts-{mode}", f"Qwen3-TTS 1.7B {suffix}", "tts", "qwen_tts",
            language_role="target", languages=["en", "zh", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"],
            options={"model": f"Qwen/Qwen3-TTS-12Hz-1.7B-{suffix}", "mode": mode})
    for name in ("wav2lip", "latentsync"):
        add(name, name, "lipsync", provider=f"lipsync.{name}")
    for name in ("speaker-diarization-3.1", "speaker-diarization-community-1"):
        add(f"pyannote-{name}", f"pyannote {name}", "diarization", "pyannote",
            options={"model": f"pyannote/{name}", "hf_token": "${HF_TOKEN}"})
    for name in ("ast", "heuristic"):
        add(f"songs-{name}", f"Song detection {name}", "song_detection",
            provider=f"song_detection.{name}", baseline=name == "heuristic")
    add("qwen3-aligner", "Qwen3 ForcedAligner 0.6B", "A5_alignment", "qwen_aligner",
        options={"model": "Qwen/Qwen3-ForcedAligner-0.6B"},
        languages=["zh", "en", "yue", "fr", "de", "it", "ja", "ko", "pt", "ru", "es"])
    add("judge-whisper-large-v3", "Whisper large-v3 intelligibility judge", "G1_intelligibility",
        "faster_whisper", options={"model": "large-v3", "vad": False})
    for category, entries in EXTERNAL.items():
        for item in entries.split(";"):
            slug, name = item.split("|", 1)
            add(f"{category}.{slug}", name, category, "command",
                language_role="target" if category in ("tts", "D6_voice_conversion", "D8_s2st")
                else "source", notes="Research shortlist candidate. Configure a pinned local "
                "environment and command; verify weights, license, and language coverage.")
    for category, name in [("asr", "empty-transcript"), ("translation", "copy-source"),
                            ("separation", "mixture"), ("diarization", "single-speaker"),
                            ("song_detection", "no-songs")]:
        add(f"baseline-{name}", name, category, "baseline", baseline=True, revision="builtin-v1")
    add("pipeline-mock", "Pipeline plumbing baseline", "pipeline", "pipeline", baseline=True,
        revision="builtin-v1", options={"settings": {}}, notes="Smoke validation only.")
    atempo = next(m for m in models if m.id == "E1_timing.atempo")
    atempo.adapter, atempo.baseline = "recipe", True
    atempo.revision = "builtin-v1"
    atempo.options = {"predict": [{"call": "bench.suite.reference_tools:atempo",
        "args": ["$inputs.audio", "$directory", "$inputs.target_duration"], "save": "audio"}],
        "output": {"audio": "$state.audio"}}
    for category in ("G2_speaker_similarity", "A7_embeddings"):
        ecapa = next(m for m in models if m.id == f"{category}.ecapa")
        ecapa.adapter = "recipe"
        ecapa.options = {"setup": [{
            "call": "speechbrain.inference.speaker:EncoderClassifier.from_hparams",
            "kwargs": {"source": "speechbrain/spkrec-ecapa-voxceleb", "run_opts": {"device": "cpu"}},
            "save": "encoder"}], "predict": [
                {"call": "$state.encoder.encode_file", "args": ["$inputs.audio"], "save": "a"},
                {"call": "$state.encoder.encode_file", "args": ["$inputs.reference_audio"], "save": "b"},
                {"call": "bench.suite.recipe:cosine", "args": ["$state.a", "$state.b"], "save": "sim"}],
            "output": {"similarity": "$state.sim"}}
    # Include every installed provider, including providers added after the shortlist was written.
    # Hosted entries remain in the coverage ledger with excluded_hosted status, never executed.
    from app.providers.base import REGISTRY, load_all
    load_all()
    covered = {m.provider for m in models}
    for provider_id, cls in sorted(REGISTRY.items()):
        if provider_id in covered or cls.meta.kind not in categories:
            continue
        add(f"provider-{provider_id}", cls.meta.name, cls.meta.kind, provider=provider_id,
            runtime="hosted" if cls.meta.runtime == "cloud" else "local",
            baseline=provider_id.endswith((".mock", ".none", ".passthrough", ".single_speaker")),
            options={f.key: f.default for f in cls.meta.fields if f.type != "secret"},
            notes="Discovered from the installed provider registry.")
    return Suite(categories=categories, models=models)
