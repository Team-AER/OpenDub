"""diarization.ecapa_cluster: registration, cheap availability and the clustering/labelling
logic on synthetic embeddings (no speaker encoder is loaded)."""
from __future__ import annotations

import numpy as np

from app.providers.base import REGISTRY, get_provider_class, load_all
from app.providers.diarization.ecapa_cluster import assign_speaker_labels, cluster_embeddings

load_all()

PID = "diarization.ecapa_cluster"
DIM = 8


def _voice(k: int) -> np.ndarray:
    """Orthogonal 'voices' — cosine distance 1.0 between any two of them."""
    v = np.zeros(DIM)
    v[k] = 1.0
    return v


def _line(k: int, seed: int, noise: float = 0.15) -> np.ndarray:
    """A noisy sample of voice k (cosine distance to the voice well under 0.1)."""
    rng = np.random.default_rng(seed)
    return _voice(k) + noise * rng.normal(size=DIM)


def test_registered_as_local_diarization_with_tunables():
    cls = get_provider_class(PID)
    assert REGISTRY[PID] is cls
    assert cls.meta.kind == "diarization" and cls.meta.runtime == "local"
    fields = {f.key: f for f in cls.meta.fields}
    assert fields["threshold"].default == 0.55
    assert fields["num_speakers"].default == 0
    assert fields["min_lines"].default == 4
    assert "api_key" not in fields


def test_available_only_probes_imports():
    ok, reason = get_provider_class(PID)({}).available()
    assert isinstance(ok, bool) and isinstance(reason, str)
    if not ok:
        assert "not installed" in reason


def test_clusters_by_voice_and_numbers_speakers_by_first_appearance():
    order = [0, 1, 0, 2, 1, 2, 0]
    embs = [_line(k, seed=i) for i, k in enumerate(order)]
    labels = assign_speaker_labels(embs, [2.0] * len(embs), threshold=0.55)
    assert labels == ["S0", "S1", "S0", "S2", "S1", "S2", "S0"]


def test_threshold_controls_the_speaker_count():
    embs = [_line(k, seed=i) for i, k in enumerate([0, 1, 2, 0, 1, 2])]
    durations = [2.0] * len(embs)
    assert len(set(assign_speaker_labels(embs, durations, threshold=1.9))) == 1
    assert len(set(assign_speaker_labels(embs, durations, threshold=0.55))) == 3
    assert len(set(assign_speaker_labels(embs, durations, threshold=1e-6))) == 6


def test_fixed_num_speakers_overrides_the_threshold():
    embs = [_line(k, seed=i) for i, k in enumerate([0, 1, 2, 0, 1, 2])]
    durations = [2.0] * len(embs)
    two = assign_speaker_labels(embs, durations, threshold=0.55, num_speakers=2)
    assert set(two) == {"S0", "S1"}
    assert two[0] == two[3] and two[1] == two[4] and two[2] == two[5]
    assert assign_speaker_labels(embs, durations, threshold=0.55, num_speakers=1) == ["S0"] * 6
    # asking for more clusters than lines is clipped to one per line
    assert len(set(assign_speaker_labels(embs, durations, 0.55, num_speakers=50))) == 6


def test_short_line_with_embedding_joins_nearest_centroid_not_its_neighbours():
    # A A [short B] A — the short line sounds like B even though it sits between A lines.
    embs = [_line(0, 1), _line(0, 2), _line(1, 3), _line(0, 4), _line(1, 5)]
    durations = [2.0, 2.0, 0.3, 2.0, 2.0]
    assert assign_speaker_labels(embs, durations, threshold=0.55) == ["S0", "S0", "S1", "S0", "S1"]


def test_line_without_embedding_takes_nearest_labelled_line():
    # [none] A B [none] B B [none]: ties go to the earlier line (index 3 -> line 2, B).
    embs = [None, _line(0, 1), _line(1, 2), None, _line(1, 3), _line(1, 4), None]
    durations = [0.1, 2.0, 2.0, 0.1, 2.0, 2.0, 0.1]
    assert assign_speaker_labels(embs, durations, threshold=0.55) == [
        "S0", "S0", "S1", "S1", "S1", "S1", "S1",
    ]


def test_short_lines_do_not_shape_clusters_unless_nothing_else_exists():
    # Only short lines: they still get clustered among themselves.
    embs = [_line(0, 1), _line(1, 2), _line(0, 3)]
    assert assign_speaker_labels(embs, [0.3, 0.3, 0.3], threshold=0.55) == ["S0", "S1", "S0"]
    # One long line plus short ones: the long line is the sole cluster seed, shorts attach to it.
    assert assign_speaker_labels(embs, [0.3, 2.0, 0.3], threshold=0.55) == ["S0", "S0", "S0"]


def _odd_line(seed: int) -> np.ndarray:
    """A line that is its own tiny cluster: far from voice 0, nearer to voice 1 than to 0."""
    rng = np.random.default_rng(seed)
    return 0.3 * _voice(1) + 0.95 * _voice(2) + 0.05 * rng.normal(size=DIM)


def test_small_clusters_fold_into_the_closest_surviving_voice():
    embs = [_line(0, 1), _line(0, 2), _line(1, 3), _odd_line(4), _line(1, 5), _odd_line(6),
            _line(0, 7), _line(1, 8)]
    durations = [2.0] * len(embs)
    # The two odd lines form a cluster of their own (distance ~0.7 from voice 1)...
    unfolded = ["S0", "S0", "S1", "S2", "S1", "S2", "S0", "S1"]
    assert assign_speaker_labels(embs, durations, 0.55) == unfolded
    assert assign_speaker_labels(embs, durations, 0.55, min_lines=0) == unfolded
    # ...that a minimum size dissolves: its lines join voice 1, the nearest centroid.
    assert assign_speaker_labels(embs, durations, 0.55, min_lines=3) == [
        "S0", "S0", "S1", "S1", "S1", "S1", "S0", "S1",
    ]
    # A fixed speaker count disables the fold-in.
    assert assign_speaker_labels(embs, durations, 0.55, num_speakers=3, min_lines=3) == unfolded
    # If no cluster is big enough, the largest one survives and takes everything.
    assert assign_speaker_labels(embs, durations, 0.55, min_lines=10) == ["S0"] * 8


def test_degenerate_inputs():
    assert assign_speaker_labels([], [], threshold=0.55) == []
    assert assign_speaker_labels([_line(0, 1)], [2.0], threshold=0.55) == ["S0"]
    assert assign_speaker_labels([None, None], [0.1, 0.1], threshold=0.55) == ["S0", "S0"]


def test_cluster_embeddings_handles_identical_and_zero_vectors():
    same = np.stack([_voice(0)] * 4)
    assert cluster_embeddings(same, threshold=0.55) == [0, 0, 0, 0]
    with_zero = np.stack([_voice(0), np.zeros(DIM), _voice(0)])
    ids = cluster_embeddings(with_zero, threshold=0.55)
    assert ids[0] == ids[2] != ids[1]
    assert all(isinstance(c, int) for c in ids)
