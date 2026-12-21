"""Compatibility patches for the pinned upstream inference code, applied during image build.

LatentSync uses OpenCV for inference video decoding already. Use its bundled Whisper/FFmpeg
audio decoder too, avoiding decord's missing Linux ARM wheels (training still needs decord).
ONNX face detection runs on CPU; the generation models use CUDA on both supported platforms.
"""
from pathlib import Path


def replace(path: str, old: str, new: str) -> None:
    file = Path(path)
    source = file.read_text()
    if old not in source:
        raise RuntimeError(f"Pinned upstream code changed: {path}: {old!r}")
    file.write_text(source.replace(old, new))


replace(
    "/opt/wav2lip/audio.py",
    "librosa.filters.mel(hp.sample_rate, hp.n_fft,",
    "librosa.filters.mel(sr=hp.sample_rate, n_fft=hp.n_fft,",
)
replace(
    "/opt/wav2lip/inference.py",
    "def _load(checkpoint_path):\n"
    "\tif device == 'cuda':\n"
    "\t\tcheckpoint = torch.load(checkpoint_path)\n"
    "\telse:\n"
    "\t\tcheckpoint = torch.load(checkpoint_path,\n"
    "\t\t\t\t\t\t\t\tmap_location=lambda storage, loc: storage)\n"
    "\treturn checkpoint",
    "def _load(checkpoint_path):\n"
    "\timport zipfile\n"
    "\t# The authors' linked GAN checkpoint is a TorchScript archive.\n"
    "\tif zipfile.is_zipfile(checkpoint_path):\n"
    "\t\twith zipfile.ZipFile(checkpoint_path) as archive:\n"
    "\t\t\tif any(n.endswith('/constants.pkl') for n in archive.namelist()):\n"
    "\t\t\t\tmodel = torch.jit.load(checkpoint_path, map_location='cpu')\n"
    "\t\t\t\treturn {'state_dict': model.state_dict()}\n"
    "\treturn torch.load(checkpoint_path, map_location='cpu', weights_only=True)",
)
replace(
    "/opt/wav2lip/inference.py",
    "\ti = 0\n\twhile 1:\n"
    "\t\tstart_idx = int(i * mel_idx_multiplier)\n"
    "\t\tif start_idx + mel_step_size > len(mel[0]):\n"
    "\t\t\tmel_chunks.append(mel[:, len(mel[0]) - mel_step_size:])\n"
    "\t\t\tbreak\n"
    "\t\tmel_chunks.append(mel[:, start_idx : start_idx + mel_step_size])\n"
    "\t\ti += 1",
    "\t# Cover the complete audio instead of dropping its final mel window (~120 ms).\n"
    "\tfor i in range(int(np.ceil(len(wav) / 16000. * fps))):\n"
    "\t\tstart_idx = min(int(i * mel_idx_multiplier), mel.shape[1] - 1)\n"
    "\t\tchunk = mel[:, start_idx:start_idx + mel_step_size]\n"
    "\t\tif chunk.shape[1] < mel_step_size:\n"
    "\t\t\tchunk = np.pad(chunk, ((0, 0), (0, mel_step_size - chunk.shape[1])), mode='edge')\n"
    "\t\tmel_chunks.append(chunk)",
)
replace(
    "/opt/latentsync/latentsync/utils/util.py",
    "from decord import AudioReader, VideoReader",
    "# decord is only required for training; inference uses OpenCV and FFmpeg.",
)
replace(
    "/opt/latentsync/latentsync/utils/util.py",
    "def read_video_decord(video_path: str):\n",
    "def read_video_decord(video_path: str):\n    from decord import VideoReader\n",
)
replace(
    "/opt/latentsync/latentsync/utils/util.py",
    "    ar = AudioReader(audio_path, sample_rate=audio_sample_rate, mono=True)\n"
    "\n    # To access the audio samples\n"
    "    audio_samples = torch.from_numpy(ar[:].asnumpy())\n"
    "    audio_samples = audio_samples.squeeze(0)",
    "    from latentsync.whisper.whisper.audio import load_audio\n"
    "    audio_samples = torch.from_numpy(load_audio(audio_path, sr=audio_sample_rate))",
)
replace(
    "/opt/latentsync/latentsync/utils/face_detector.py",
    'providers=["CUDAExecutionProvider"]',
    'providers=["CPUExecutionProvider"]',
)
replace(
    "/opt/latentsync/scripts/inference.py",
    '"stabilityai/sd-vae-ft-mse"',
    '"checkpoints/vae"',
)
