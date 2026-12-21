"""Isolated X-Dub preview runner. Inputs are normalized by the OpenDub provider."""
import argparse
import gc
import json
import math
import os
from pathlib import Path


def box_overlap(box, previous):
    overlap = max(0, min(box[2], previous[2]) - max(box[0], previous[0])) * max(
        0, min(box[3], previous[3]) - max(box[1], previous[1])
    )
    area = (box[2] - box[0]) * (box[3] - box[1])
    previous_area = (previous[2] - previous[0]) * (previous[3] - previous[1])
    return overlap / max(1, area + previous_area - overlap)


def preview_plan(boxes, width, height, cuts=()):
    """Follow the first unambiguous face, bridging at most two missing observations.

    Only confident frames are composited. Gaps are context for inference, never permission
    to paint a guessed face; a cut, ambiguity, or sustained loss ends this preview track.
    """
    selected, indices = [], []
    for index, detections in enumerate(boxes):
        if selected and index in cuts:
            break
        faces = [b for b in detections if b[4] >= 0.6]
        if len(faces) > 1:
            if selected:
                break
            raise ValueError("Multiple anime faces are visible. Use a clip with one clear speaker.")
        if not faces:
            if indices and index - indices[-1] > 2:
                break
            continue
        box = [float(v) for v in faces[0][:4]]
        if selected and box_overlap(box, selected[-1]) < 0.35:
            break
        selected.append(box)
        indices.append(index)
    if len(selected) < 5:
        raise ValueError(
            "Could not track one anime face for at least 0.20 seconds. "
            "Use a clearer shot of the speaker."
        )
    left, top = min(b[0] for b in selected), min(b[1] for b in selected)
    right, bottom = max(b[2] for b in selected), max(b[3] for b in selected)
    side = math.ceil(max(right - left, bottom - top) * 1.65)
    if side > min(width, height):
        raise ValueError("The face fills too much of the frame. Use a wider single-face shot.")
    x = max(0, min(width - side, round((left + right - side) / 2)))
    y = max(0, min(height - side, round((top + bottom - side) / 2)))
    return {
        "crop": [x, y, x + side, y + side], "start": indices[0], "end": indices[-1] + 1,
        "animate_indices": indices, "total_frames": len(boxes),
        "processed_frames": len(indices), "preserved_frames": len(boxes) - len(indices),
    }


def main():
    parser = argparse.ArgumentParser()
    for name in ("video", "audio", "output", "models"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    import cv2
    import numpy as np
    import torch
    import soundfile as sf
    from PIL import Image
    from anime_face_detector._face import load_face_detector
    from diffsynth.pipelines.lip_sync import LipSyncPipeline, ModelConfig
    from utils import (
        blend_crop_video_with_ref, color_correction, paste_video_back, save_video_with_audio,
    )

    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise SystemExit("OPENDUB_INPUT_ERROR: X-Dub anime previews require a CUDA GPU")
    cap = cv2.VideoCapture(str(args.video))
    frames = []
    while len(frames) <= 75:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not frames or len(frames) > 75:
        raise SystemExit("OPENDUB_INPUT_ERROR: Use a clip between one frame and 3 seconds")
    print("Checking the anime face in every frame", flush=True)
    detector = load_face_detector("yolov3", str(args.models / "anime_face.safetensors"), "cuda")
    boxes = [detector.detect(cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2BGR)) for f in frames]
    # Also stop on a large visual change, even when two characters occupy a similar position.
    thumbnails = [np.asarray(f.resize((64, 36)), dtype=np.float32) for f in frames]
    cuts = [i for i in range(1, len(frames))
            if np.abs(thumbnails[i] - thumbnails[i - 1]).mean() > 45]
    try:
        plan = preview_plan(boxes, *frames[0].size, cuts=cuts)
    except ValueError as exc:
        raise SystemExit(f"OPENDUB_INPUT_ERROR: {exc}") from exc
    del detector
    gc.collect()
    torch.cuda.empty_cache()
    bbox = plan["crop"]
    segment = frames[plan["start"]:plan["end"]]
    original_count = len(segment)
    # The video VAE requires 4n+1 frames. Repeated tail frames are discarded on export.
    args.num_frames = max(5, math.ceil((original_count - 1) / 4) * 4 + 1)
    args.audio_feat_window_size = 0
    segment += [segment[-1]] * (args.num_frames - original_count)
    refs = [f.crop(bbox).resize((512, 512), Image.Resampling.LANCZOS) for f in segment]
    # Align audio to this track; export still uses the complete original audio and frame list.
    samples, rate = sf.read(args.audio)
    track_audio = args.output.with_name("track-audio.wav")
    sf.write(track_audio, samples[round(plan["start"] * rate / 25):
                                 round(plan["end"] * rate / 25)], rate)
    print(f"Loading X-Dub for frames {plan['start']}–{plan['end']}; "
          f"preserving {plan['preserved_frames']} original frames", flush=True)
    pipe = LipSyncPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=[ModelConfig(path=str(args.models / name)) for name in (
            "X-Dub_model.safetensors", "models_t5_umt5-xxl-enc-bf16.safetensors",
            "Wan2.2_VAE.safetensors",
        )],
        tokenizer_config=ModelConfig(path=str(args.models / "umt5-xxl")), args=args,
        whisper_ckpt_path=str(args.models / "whisper/large-v2.pt"),
        wav2vec_ckpt_path=str(args.models / "wav2vec2-base-960h"),
    )
    pipe.whisper_processor.to(dtype=torch.float32)
    pipe.wav2vec_processor.to(dtype=torch.float32)
    output, _ = pipe(
        ref_video=refs, start_idx=0, audio_wav_path=str(track_audio), prompt="",
        height=512, width=512, num_frames=args.num_frames, motion_latents_num_frames=2,
        ref_cfg_scale=2.5, audio_cfg_scale=10, num_inference_steps=args.steps, seed=42,
        use_dynamic_cfg=True, replace_border_latents=True, replace_border_latents_width=1,
    )
    output = color_correction(output, refs)
    output = blend_crop_video_with_ref(output, refs, replace_border_latents_width=1)
    generated = paste_video_back(output, segment, [bbox] * len(segment))
    for index in plan["animate_indices"]:
        frames[index] = generated[index - plan["start"]]
    save_video_with_audio(frames, str(args.audio), args.output.stem,
                          str(args.output.parent))
    args.output.with_suffix(".json").write_text(json.dumps(plan))
    print("Anime preview saved", flush=True)


if __name__ == "__main__":
    main()
