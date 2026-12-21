"""Isolated diagnostic: run the installed LatentSync with recorded anime landmarks."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
import latentsync.utils.image_processor as processor
from scripts.inference import main

parser = argparse.ArgumentParser()
parser.add_argument('scene')
parser.add_argument('--manual', action='store_true')
args = parser.parse_args()
root = Path('/app/data/lipsync-anime-validation')
records = json.loads((root / args.scene / 'anime-detections.json').read_text())

class RecordedDetector:
    def __init__(self, device='cuda'):
        self.index = 0

    def __call__(self, frame):
        predictions = records[self.index]
        self.index += 1
        if not predictions:
            raise RuntimeError(f'No anime face in frame {self.index - 1}')
        pred = max(predictions, key=lambda p: p['bbox'][4])
        points = np.array(pred['keypoints'])[:, :2]
        landmarks = np.zeros((106, 2))
        if args.manual:
            if args.scene.startswith('bright'):
                anchors = np.array([[1245,220],[1375,215],[1305,284]])
            else:
                anchors = np.array([[825,340],[1040,450],[890,530]])
        else:
            left = np.median(points[11:17], axis=0)
            right = np.median(points[17:23], axis=0)
            axis = right-left
            offset = np.array([axis[1], -axis[0]])*.22
            anchors = np.array([left+offset, right+offset, points[23]])
        landmarks[[43,48,49,51,50]] = anchors[0]
        landmarks[101:106] = anchors[1]
        landmarks[[74,77,83,86]] = anchors[2]
        return pred['bbox'][:4], landmarks

processor.FaceDetector = RecordedDetector
torch.set_num_threads(4)
settings = argparse.Namespace(
    video_path=str(root / args.scene / 'source.mp4'),
    audio_path=str(root / args.scene / 'audio.wav'),
    video_out_path=str(root / args.scene / ('latentsync-manual.mp4' if args.manual else 'latentsync-eyes.mp4')),
    inference_ckpt_path='/models/lipsync/latentsync/latentsync_unet.pt',
    inference_steps=20, guidance_scale=1.5, seed=1247, enable_deepcache=False,
    temp_dir=str(root / args.scene / 'latent-temp'),
)
main(OmegaConf.load('configs/unet/stage2_512.yaml'), settings)
