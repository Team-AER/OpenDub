"""Compare the public X-Dub model on an existing anime video, using a fixed face crop."""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from PIL import Image
from diffsynth.pipelines.lip_sync import LipSyncPipeline, ModelConfig
from utils import color_correction, blend_crop_video_with_ref, paste_video_back, save_video_with_audio, concat_pil_videos_horizontally

parser = argparse.ArgumentParser()
parser.add_argument('scene')
parser.add_argument('--frames', type=int, default=33)
parser.add_argument('--steps', type=int, default=30)
args = parser.parse_args()
args.num_frames = args.frames
args.audio_feat_window_size = 0
torch.set_num_threads(4)
root = Path('/app/data/lipsync-anime-validation')
models = Path('/models/lipsync/xdub')
cap = cv2.VideoCapture(str(root / args.scene / 'source.mp4'))
frames = []
while len(frames) < args.frames:
    ok, frame = cap.read()
    if not ok:
        break
    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
cap.release()
original_count = len(frames)
frames += [frames[-1]] * (args.frames - len(frames))
if args.scene.startswith('bright'):
    bbox = [1100, 50, 1540, 490]
elif args.scene == 'speaking':
    bbox = [620, 80, 1300, 760]
else:
    bbox = [430, 80, 1370, 1020]
refs = [im.crop(bbox).resize((512,512), Image.Resampling.LANCZOS) for im in frames]
refs[0].save(root / args.scene / 'xdub-reference.png')
started = time.monotonic()
pipe = LipSyncPipeline.from_pretrained(
    torch_dtype=torch.bfloat16, device='cuda',
    model_configs=[ModelConfig(path=str(models / name)) for name in [
        'X-Dub_model.safetensors', 'models_t5_umt5-xxl-enc-bf16.safetensors', 'Wan2.2_VAE.safetensors',
    ]],
    tokenizer_config=ModelConfig(path=str(models/'umt5-xxl')),
    args=args, whisper_ckpt_path=str(models/'whisper/large-v2.pt'),
    wav2vec_ckpt_path=str(models/'wav2vec2-base-960h'),
)
pipe.whisper_processor.to(dtype=torch.float32)
pipe.wav2vec_processor.to(dtype=torch.float32)
print('Models loaded', time.monotonic()-started, flush=True)
output, _ = pipe(
    ref_video=refs, start_idx=0, audio_wav_path=str(root/args.scene/'audio.wav'),
    prompt='', height=512, width=512, num_frames=args.frames,
    motion_latents_num_frames=2, ref_cfg_scale=2.5, audio_cfg_scale=10,
    num_inference_steps=args.steps, seed=42, use_dynamic_cfg=True,
    replace_border_latents=True, replace_border_latents_width=1,
)
output=color_correction(output,refs)
blended=blend_crop_video_with_ref(output,refs,replace_border_latents_width=1)
full=paste_video_back(blended,frames,[bbox]*len(frames))
audio=str(root/args.scene/'audio.wav')
save_video_with_audio(full[:original_count],audio,'xdub',str(root/args.scene))
save_video_with_audio(concat_pil_videos_horizontally(refs,output)[:original_count],audio,'xdub-compare',str(root/args.scene))
(root/args.scene/'xdub-run.json').write_text(json.dumps({'seconds':time.monotonic()-started,'steps':args.steps,'frames':args.frames,'bbox':bbox,'model_revision':'c84e9612b7c1160f06ea609882e12efd83cacbbe'},indent=2))
print('Completed',time.monotonic()-started,flush=True)
