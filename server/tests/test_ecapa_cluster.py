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


def test_distinct_small_clusters_survive_cleanup():
    embs = [_line(0, 1), _line(0, 2), _line(1, 3), _odd_line(4), _line(1, 5), _odd_line(6),
            _line(0, 7), _line(1, 8)]
    durations = [2.0] * len(embs)
    # The two odd lines form a cluster of their own (distance ~0.7 from voice 1)...
    unfolded = ["S0", "S0", "S1", "S2", "S1", "S2", "S0", "S1"]
    assert assign_speaker_labels(embs, durations, 0.55) == unfolded
    assert assign_speaker_labels(embs, durations, 0.55, min_lines=0) == unfolded
    # Being the nearest voice is not evidence that these are the same voice.
    assert assign_speaker_labels(embs, durations, 0.55, min_lines=3) == unfolded
    # A fixed speaker count disables the fold-in.
    assert assign_speaker_labels(embs, durations, 0.55, num_speakers=3, min_lines=3) == unfolded
    # With no well-supported voice, there is no evidence for discarding any cluster.
    assert assign_speaker_labels(embs, durations, 0.55, min_lines=10) == unfolded


def test_short_trailer_preserves_speakers_who_each_have_one_line():
    # Regression: the former min_lines=4 cleanup arbitrarily picked one of these five
    # distinct voices and assigned the entire trailer to it, irrespective of distance.
    embs = [_voice(i) for i in range(5)]
    assert assign_speaker_labels(embs, [2.0] * 5, 0.55, min_lines=4) == [
        "S0", "S1", "S2", "S3", "S4",
    ]


def test_single_appearance_survives_beside_a_frequent_speaker():
    embs = [_voice(0)] * 4 + [_voice(1)] + [_voice(0)] * 4
    labels = assign_speaker_labels(embs, [2.0] * len(embs), 0.55, min_lines=4)
    assert labels == ["S0"] * 4 + ["S1"] + ["S0"] * 4


def test_small_cluster_merges_only_with_acoustically_close_supported_voice():
    # A moderately variable established voice: the outlier is outside the average-link
    # cluster, but within threshold of its centroid. An unrelated singleton stays separate.
    angle = np.deg2rad(20)
    left, right = _voice(0) * np.cos(angle), _voice(0) * np.cos(angle)
    left[1], right[1] = np.sin(angle), -np.sin(angle)
    outlier = _voice(0) * np.cos(np.deg2rad(62)) + _voice(2) * np.sin(np.deg2rad(62))
    embs = [left, right, left, right, outlier, _voice(3)]
    assert assign_speaker_labels(embs, [2.0] * 6, 0.55, min_lines=0) == [
        "S0", "S0", "S0", "S0", "S1", "S2",
    ]
    assert assign_speaker_labels(embs, [2.0] * 6, 0.55, min_lines=4) == [
        "S0", "S0", "S0", "S0", "S0", "S1",
    ]


def test_genuine_single_speaker_is_not_artificially_split():
    embs = [_line(0, seed=i, noise=0.02) for i in range(3)]
    assert assign_speaker_labels(embs, [2.0] * 3, 0.55, min_lines=4) == ["S0"] * 3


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
