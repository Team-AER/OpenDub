"""Reproduce the official MERL MRX default inference without changing project dependencies.

Usage (from repository root):
server/.venv/bin/python data/evals/song_dialogue_20261013/models/mrx/run_mrx.py \
  --manifest data/evals/song_dialogue_20261013/inputs/manifest.json \
  --output data/evals/song_dialogue_20261013/outputs/mrx

The pinned official separate_soundtrack function performs input -27 LUFS normalization and
inverse output gain. Primary background is its music+sfx outputs (consistency_mode='pass').
The separately named residual background subtracts dialogue from the unchanged source.
Output WAVs use float32 to avoid clipping/quantization changing objective metric results.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE / 'deps'))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402
from mrx import MRX  # noqa: E402
from separate import separate_soundtrack  # noqa: E402
from prepare_inputs import local_case  # noqa: E402


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def run(args):
    torch.set_num_threads(8)
    torch.manual_seed(0)
    device = torch.device(args.device)
    checkpoint = HERE / 'default_mrx_pre_trained_weights.pth'
    expected = '9cecc071c9e58afda34d1a98609a1540f61320e718bafecc4c9c1c5e3ed20a0c'
    assert digest(checkpoint) == expected, 'wrong or incomplete checkpoint'
    model = MRX().eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model = model.to(device)
    manifest = json.loads(Path(args.manifest).read_text())
    cases = [local_case(case) for case in manifest['cases']]
    if args.case:
        cases = [c for c in cases if c['name'] in args.case]
        if len(cases) != len(args.case):
            raise ValueError('case not found')
    outroot = Path(args.output).resolve()
    outroot.mkdir(parents=True, exist_ok=True)
    model_info = json.loads((HERE / 'model_manifest.json').read_text())
    report = {
        'model': 'MERL Cocktail Fork MRX default',
        'model_info': model_info,
        'runner_sha256': digest(__file__),
        'torch': torch.__version__,
        'device': str(device),
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'threads': 8, 'seed': 0, 'precision': 'float32',
        'input_lufs': -27.0, 'consistency_mode': 'pass',
        'primary_background': 'official music+sfx',
        'additional_background': 'unchanged original input - dialogue output',
        'inference': 'whole clip; original channels processed independently by official MRX',
        'resampling': 'scipy.signal.resample_poly to44100Hz before inference, restored source rate after; deterministic end length alignment only; no estimated delay/gain correction',
        'checkpoint_load_seconds': None, 'results': [],
    }
    for case in cases:
        name = case['name']
        output = outroot / name
        output.mkdir(parents=True, exist_ok=False)
        source = Path(case['source'])
        x, sr = sf.read(source, dtype='float32', always_2d=True)
        started = time.perf_counter()
        divisor = math.gcd(sr, 44100)
        audio = resample_poly(x, 44100 // divisor, sr // divisor, axis=0) if sr != 44100 else x.copy()
        normalized = torch.from_numpy(audio.T.copy()).to(device)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        with torch.inference_mode():
            prediction = separate_soundtrack(normalized, separation_model=model, device=device,
                                             consistency_mode='pass', input_lufs=-27.0)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        output_tensors = {key: value.cpu().numpy().T for key, value in prediction.items()}
        output_audio = {}
        for key, y in output_tensors.items():
            if sr != 44100:
                y = resample_poly(y, sr // divisor, 44100 // divisor, axis=0)
            # scipy's up/down conversion can introduce one extra sample, never time-shift data.
            if len(y) < len(x):
                y = np.pad(y, ((0, len(x) - len(y)), (0, 0)))
            output_audio[key] = y[:len(x)].astype(np.float32)
        output_audio['vocals'] = output_audio.pop('speech')
        output_audio['background'] = output_audio['music'] + output_audio['sfx']
        output_audio['background_residual'] = x - output_audio['vocals']
        seconds = time.perf_counter() - started
        for key, y in output_audio.items():
            if y.shape != x.shape or not np.isfinite(y).all():
                raise ValueError(f'invalid {key} output')
            sf.write(output / f'{key}.wav', y, sr, subtype='FLOAT')
        row = {
            'case': name, 'kind': case['kind'], 'status': 'done',
            'source': str(source), 'source_sha256': digest(source),
            'sample_rate': sr, 'frames': len(x), 'channels': x.shape[1],
            'duration_s': len(x) / sr,
            'elapsed_seconds': round(seconds, 3),
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
            'artifacts': {key: str(output / f'{key}.wav') for key in output_audio},
            'artifact_sha256': {key: digest(output / f'{key}.wav') for key in output_audio},
        }
        (output / 'result.json').write_text(json.dumps(row, indent=2) + '\n')
        report['results'].append(row)
        (outroot / 'run.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({'case': name, 'elapsed_seconds': row['elapsed_seconds'],
                          'peak_cuda_allocated_mb': (row['peak_cuda_allocated_bytes'] or 0) / 1e6}), flush=True)
        del normalized, prediction, output_tensors
    return 0


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--case', action='append')
    raise SystemExit(run(p.parse_args()))
