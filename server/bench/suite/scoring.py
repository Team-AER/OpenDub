"""Reference metrics independent of inference, with explicit undefined/missing values.

DER uses optimal speaker assignment, no forgiveness collar, and includes overlapping speech.
Audio metrics reject duration/rate mismatches rather than silently cropping or aligning outputs.
"""
from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path


def metric(value: float | None, higher: bool, unit: str = "ratio", note: str = "") -> dict:
    if value is not None and not math.isfinite(value):
        return {"value": None, "higher_is_better": higher, "unit": unit,
                "note": note or "undefined/non-finite metric"}
    return {"value": value, "higher_is_better": higher, "unit": unit, "note": note}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(c)[0] in ("P", "S") else c for c in text)
    return " ".join(text.split())


def edit_distance(ref: list, hyp: list) -> int:
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        cur = [i]
        for j, b in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1]


def text_metrics(ref: str, hyp: str) -> tuple[dict, dict]:
    r, h = normalize(ref), normalize(hyp)
    words, chars = r.split(), list(r.replace(" ", ""))
    we = edit_distance(words, h.split())
    ce = edit_distance(chars, list(h.replace(" ", "")))
    scores = {"wer": metric(we / len(words) if words else None, False,
                             note="NFKC/lowercase/punctuation stripped; whitespace tokenization"),
              "cer": metric(ce / len(chars) if chars else None, False,
                             note="NFKC/lowercase; punctuation and whitespace stripped"),
              "silence_insertions": metric(len(h.split()) if not words else None, False, "words")}
    return scores, {"word_errors": we, "ref_words": len(words), "char_errors": ce,
                    "ref_chars": len(chars), "reference": ref, "hypothesis": hyp}


def merge_spans(spans: list[dict], duration: float | None = None) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    for span in sorted(spans, key=lambda s: s["start"]):
        start, end = float(span["start"]), float(span["end"])
        if not math.isfinite(start + end) or not 0 <= start < end:
            raise ValueError("invalid predicted/reference span")
        if duration is not None and end > duration + 0.001:
            raise ValueError("span extends beyond the recording")
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def overlap(a: list[tuple], b: list[tuple]) -> float:
    return sum(max(0, min(a1, b1) - max(a0, b0)) for a0, a1 in a for b0, b1 in b)


def matching(weights):
    from scipy.optimize import linear_sum_assignment

    return linear_sum_assignment(weights, maximize=True)


def detection_metrics(ref: list[dict], hyp: list[dict], duration: float) -> tuple[dict, dict]:
    import numpy as np

    a, b = merge_spans(ref, duration), merge_spans(hyp, duration)
    tp = overlap(a, b)
    fp, fn = sum(e - s for s, e in b) - tp, sum(e - s for s, e in a) - tp
    ious = np.zeros((len(a), len(b)))
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            inter = overlap([x], [y])
            ious[i, j] = inter / (x[1] - x[0] + y[1] - y[0] - inter)
    pairs = matching((ious >= 0.5).astype(float)) if a and b else ([], [])
    event_tp = sum(ious[i, j] >= 0.5 for i, j in zip(*pairs))
    return {
        "precision": metric(tp / (tp + fp) if tp + fp else None, True),
        "recall": metric(tp / (tp + fn) if tp + fn else None, True),
        "f1": metric(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None, True),
        "iou": metric(tp / (tp + fp + fn) if tp + fp + fn else None, True),
        "event_f1": metric(2 * event_tp / (len(a) + len(b)) if a or b else None, True,
                           note="one-to-one event matching at temporal IoU >= 0.5"),
        "false_alarm_seconds": metric(fp, False, "s"),
        "missed_seconds": metric(fn, False, "s"),
    }, {"tp": tp, "fp": fp, "fn": fn, "event_tp": int(event_tp),
        "ref_events": len(a), "hyp_events": len(b)}


def diarization_metrics(ref: list[dict], hyp: list[dict], uem: list[dict] | None = None):
    import numpy as np

    for segments in (ref, hyp):
        merge_spans(segments)  # validate timing; do not merge overlapping speakers
        if any("speaker" not in s for s in segments):
            raise ValueError("diarization segments require speaker labels")
    rlabels = sorted({s["speaker"] for s in ref})
    hlabels = sorted({s["speaker"] for s in hyp})
    times = {t for s in ref + hyp for t in (s["start"], s["end"])}
    if uem is not None:
        merge_spans(uem)
        times.update(t for s in uem for t in (s["start"], s["end"]))
    times = sorted(times)
    intervals = []
    intersections = np.zeros((len(rlabels), len(hlabels)))
    rd, hd = np.zeros(len(rlabels)), np.zeros(len(hlabels))
    for a, b in zip(times, times[1:]):
        mid = (a + b) / 2
        if uem is not None and not any(s["start"] <= mid < s["end"] for s in uem):
            continue
        r = {rlabels.index(s["speaker"]) for s in ref if s["start"] <= mid < s["end"]}
        h = {hlabels.index(s["speaker"]) for s in hyp if s["start"] <= mid < s["end"]}
        for i in r:
            rd[i] += b - a
            for j in h:
                intersections[i, j] += b - a
        for j in h:
            hd[j] += b - a
        intervals.append((b - a, r, h))
    pairs = matching(intersections) if rlabels and hlabels else ([], [])
    mapping = {j: i for i, j in zip(*pairs)}
    miss = false = confusion = 0.0
    for duration, r, h in intervals:
        correct = len(r & {mapping[j] for j in h if j in mapping})
        miss += duration * max(0, len(r) - len(h))
        false += duration * max(0, len(h) - len(r))
        confusion += duration * (min(len(r), len(h)) - correct)
    total = float(rd.sum())
    unions = rd[:, None] + hd[None, :] - intersections
    jaccard = np.divide(intersections, unions, out=np.zeros_like(intersections), where=unions > 0)
    jpairs = matching(jaccard) if rlabels and hlabels else ([], [])
    active_refs = int(np.count_nonzero(rd))
    jer = (active_refs - sum(jaccard[i, j] for i, j in zip(*jpairs))) / active_refs \
        if active_refs else None
    return {"der": metric((miss + false + confusion) / total if total else None, False,
                           note="collar=0; overlap included; optimal speaker mapping"),
            "jer": metric(jer, False), "missed_seconds": metric(miss, False, "speaker-s"),
            "false_alarm_seconds": metric(false, False, "speaker-s"),
            "confusion_seconds": metric(confusion, False, "speaker-s")}, {
                "speaker_error_seconds": miss + false + confusion, "ref_speaker_seconds": total}


def aligned_audio(reference: str, hypothesis: str):
    import soundfile as sf

    ref, sr = sf.read(reference, dtype="float64", always_2d=True)
    hyp, hr = sf.read(hypothesis, dtype="float64", always_2d=True)
    if sr != hr or len(ref) != len(hyp) or not len(ref):
        raise ValueError("audio reference/output must have identical nonzero length and rate")
    return ref.mean(axis=1), hyp.mean(axis=1), sr


def si_sdr(ref, hyp) -> float:
    import numpy as np

    ref, hyp = ref - ref.mean(), hyp - hyp.mean()
    energy = float(np.dot(ref, ref))
    if energy < 1e-12:
        raise ValueError("SI-SDR is undefined for a silent reference")
    if float(np.dot(hyp, hyp)) < 1e-12:
        return -120.0  # explicit floor: silence must not score 0 dB through epsilon/epsilon
    target = ref * (np.dot(hyp, ref) / energy)
    noise = hyp - target
    return float(10 * np.log10((np.dot(target, target) + 1e-12) /
                               (np.dot(noise, noise) + 1e-12)))


def audio_metrics(inputs: dict, refs: dict, pred: dict, task: str):
    import numpy as np
    import soundfile as sf

    wav, sr = sf.read(pred["audio"], always_2d=True)
    if not wav.size or not np.isfinite(wav).all():
        raise ValueError("generated audio is empty or non-finite")
    duration = len(wav) / sr
    peak = float(np.max(np.abs(wav)))
    scores = {"generated_seconds": metric(duration, False, "s"),
              "clipped_fraction": metric(float(np.mean(np.abs(wav) >= 0.9999)), False),
              "degenerate": metric(float(duration < 0.25 or peak < 10 ** (-50 / 20)), False)}
    budget = inputs.get("target_duration", inputs.get("duration"))
    if budget and task == "tts":
        scores["duration_error"] = metric(abs(duration - budget), False, "s")
        scores["duration_ratio"] = metric(duration / budget, False)
        scores["overflow"] = metric(float(duration > budget), False)
    if "audio" in refs:
        ref, hyp, _ = aligned_audio(refs["audio"], pred["audio"])
        score = si_sdr(ref, hyp)
        scores["si_sdr"] = metric(score, True, "dB", "silent estimates are floored at -120 dB")
        if "audio" in inputs:
            _, mix, _ = aligned_audio(refs["audio"], inputs["audio"])
            scores["si_sdri"] = metric(score - si_sdr(ref, mix), True, "dB")
        if "background" in refs and "background" in pred:
            bed, est, _ = aligned_audio(refs["background"], pred["background"])
            scores["background_si_sdr"] = metric(si_sdr(bed, est), True, "dB")
    if task == "separation" and any(k in refs for k in ("overlap", "dialogue", "singing")):
        from bench.metrics.dialogue import overlap_scores

        measured = overlap_scores(
            Path(pred["audio"]), Path(pred.get("background", "__missing_background__")),
            {k: Path(refs[k]) if k in refs else None for k in ("dialogue", "background", "singing")},
            refs.get("overlap"), refs.get("speech"), pred.get("segments"),
        )
        scores.update({m.name.removeprefix("separation."): m.as_dict() for m in measured})
    return scores, {"generated_seconds": duration}


def alignment_metrics(ref: list[dict], hyp: list[dict]):
    # Match exact normalized tokens in sequence (LCS). Missing words remain failures in recall.
    merge_spans(ref)
    merge_spans(hyp)
    a, b = [normalize(w["text"]) for w in ref], [normalize(w["text"]) for w in hyp]
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) - 1, -1, -1):
        for j in range(len(b) - 1, -1, -1):
            table[i][j] = (1 + table[i + 1][j + 1] if a[i] == b[j]
                           else max(table[i + 1][j], table[i][j + 1]))
    errors, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            errors.extend([abs(ref[i]["start"] - hyp[j]["start"]),
                           abs(ref[i]["end"] - hyp[j]["end"])])
            i, j = i + 1, j + 1
        elif table[i + 1][j] >= table[i][j + 1]:
            i += 1
        else:
            j += 1
    scores = {"boundary_mae": metric(sum(errors) / len(errors) if errors else None, False, "s"),
              "word_coverage": metric(len(errors) / (2 * len(ref)) if ref else None, True)}
    for threshold in (0.05, 0.1, 0.2):
        scores[f"boundary_recall_{int(threshold * 1000)}ms"] = metric(
            sum(e <= threshold for e in errors) / (2 * len(ref)) if ref else None, True)
    return scores, {}


def boundary_metrics(ref: list[float], hyp: list[float], tolerance: float = 0.1):
    import numpy as np

    distances = np.abs(np.array(ref)[:, None] - np.array(hyp)[None, :])
    pairs = matching((distances <= tolerance).astype(float)) if ref and hyp else ([], [])
    tp = sum(distances[i, j] <= tolerance for i, j in zip(*pairs))
    return {"boundary_f1": metric(2 * tp / (len(ref) + len(hyp)) if ref or hyp else None, True,
                                  note=f"one-to-one matching; tolerance={tolerance}s")}, {
        "event_tp": int(tp), "ref_events": len(ref), "hyp_events": len(hyp)}


def validate_prediction(task: str, pred: dict) -> None:
    if not isinstance(pred, dict):
        raise ValueError("prediction must be an object")
    keys = {"asr": "text", "text": "text", "translation": "text", "tts": "audio", "separation": "audio",
            "enhancement": "audio", "diarization": "segments", "detection": "spans",
            "alignment": "words", "classification": "label", "regression": "score",
            "verification": "similarity", "ocr": "text", "boundary": "boundaries",
            "lipsync": "video", "video": "video", "watermark": "bits", "pipeline": "metrics"}
    key = keys[task]
    if key not in pred:
        raise ValueError(f"prediction is missing {key}")
    if key in ("audio", "video") and not Path(pred[key]).is_file():
        raise ValueError(f"output media does not exist: {pred[key]}")
    if key in ("text", "label") and not isinstance(pred[key], str):
        raise ValueError(f"{key} must be text")
    if key in ("score", "similarity") and (isinstance(pred[key], bool)
            or not isinstance(pred[key], (int, float)) or not math.isfinite(pred[key])):
        raise ValueError(f"{key} must be a finite number")


def score_example(task: str, row: dict, pred: dict) -> tuple[dict, dict]:
    validate_prediction(task, pred)
    inputs, refs = row["inputs"], row["references"]
    if task in ("asr", "ocr", "text"):
        return text_metrics(refs["text"], pred["text"])
    if task == "translation":
        from sacrebleu.metrics import CHRF

        chrf = CHRF(word_order=2)
        value = chrf.sentence_score(pred["text"], [refs["text"]]).score
        return {"chrf++": metric(value, True, "0-100")}, {
            "reference": refs["text"], "hypothesis": pred["text"], "source": inputs["text"]}
    if task in ("tts", "enhancement", "separation"):
        return audio_metrics(inputs, refs, pred, task)
    if task == "diarization":
        return diarization_metrics(refs["segments"], pred["segments"], refs.get("uem"))
    if task == "detection":
        return detection_metrics(refs["spans"], pred["spans"], inputs["duration"])
    if task == "alignment":
        return alignment_metrics(refs["words"], pred["words"])
    if task == "classification":
        return {"accuracy": metric(float(refs["label"] == pred["label"]), True)}, {
            "ref_label": refs["label"], "hyp_label": pred["label"]}
    if task == "regression":
        return {"mae": metric(abs(refs["score"] - pred["score"]), False, "score")}, {
            "ref_score": refs["score"], "hyp_score": pred["score"]}
    if task == "verification":
        return {}, {"same_speaker": bool(refs["same_speaker"]), "similarity": pred["similarity"]}
    if task == "boundary":
        return boundary_metrics(refs["boundaries"], pred["boundaries"])
    if task == "watermark":
        a, b = refs["bits"], pred["bits"]
        if len(a) != len(b) or not a or any(x not in (0, 1) for x in list(a) + list(b)):
            raise ValueError("watermark bits must be equal-length nonempty binary lists")
        return {"bit_error_rate": metric(sum(x != y for x, y in zip(a, b)) / len(a), False)}, {}
    if task == "pipeline":
        # Pipeline reference-free metrics remain labeled as proxies by the legacy scorer.
        return pred["metrics"], {}
    # Video quality requires an independent local evaluator; never accept a generator's score.
    return {}, {}


def summarize(records: list[dict], task: str) -> dict[str, dict]:
    """Corpus metrics use sufficient statistics, not averages of sentence WER/BLEU/F1."""
    scores: dict[str, dict] = {}
    keys = {key for r in records for key in r.get("scores", {})}
    for key in sorted(keys):
        items = [r["scores"][key] for r in records if r.get("scores", {}).get(key, {}).get("value")
                 is not None]
        if items:
            scores[key] = {**items[0], "value": sum(x["value"] for x in items) / len(items),
                           "n": len(items)}
    stats = [r.get("stats", {}) for r in records]

    def ratio(name: str, numerator: str, denominator: str, higher: bool = False):
        valid = [s for s in stats if numerator in s and denominator in s]
        den = sum(s[denominator] for s in valid)
        scores[name] = {**metric(sum(s[numerator] for s in valid) / den if den else None, higher),
                        "n": len(valid)}

    if task in ("asr", "ocr", "text") or any("word_errors" in s for s in stats):
        prefix = "round_trip_" if task == "tts" else ""
        ratio(prefix + "wer", "word_errors", "ref_words")
        ratio(prefix + "cer", "char_errors", "ref_chars")
    if task == "translation" and stats:
        from sacrebleu.metrics import BLEU, CHRF

        valid = [s for s in stats if "hypothesis" in s]
        if valid:
            hyps, refs = [s["hypothesis"] for s in valid], [[s["reference"] for s in valid]]
            for key, scorer in [("chrf++", CHRF(word_order=2)), ("bleu", BLEU(tokenize="intl"))]:
                value = scorer.corpus_score(hyps, refs).score
                scores[key] = {**metric(value, True, "0-100", str(scorer.get_signature())),
                               "n": len(valid)}
    if task == "diarization":
        ratio("der", "speaker_error_seconds", "ref_speaker_seconds")
    if task == "detection":
        tp, fp, fn = (sum(s.get(k, 0) for s in stats) for k in ("tp", "fp", "fn"))
        for name, num, den in [("precision", tp, tp + fp), ("recall", tp, tp + fn),
                               ("f1", 2 * tp, 2 * tp + fp + fn), ("iou", tp, tp + fp + fn)]:
            scores[name] = {**metric(num / den if den else None, True), "n": len(stats)}
    if task in ("detection", "boundary"):
        tp, r, h = (sum(s.get(k, 0) for s in stats)
                    for k in ("event_tp", "ref_events", "hyp_events"))
        scores["event_f1" if task == "detection" else "boundary_f1"] = {
            **metric(2 * tp / (r + h) if r + h else None, True), "n": len(stats)}
    if task == "classification":
        valid = [s for s in stats if "ref_label" in s]
        labels = {s[k] for s in valid for k in ("ref_label", "hyp_label")}
        f1s = []
        for label in labels:
            tp = sum(s["ref_label"] == label == s["hyp_label"] for s in valid)
            den = sum((s["ref_label"] == label) + (s["hyp_label"] == label) for s in valid)
            f1s.append(2 * tp / den)
        scores["macro_f1"] = {**metric(sum(f1s) / len(f1s) if f1s else None, True), "n": len(valid)}
    if task == "regression":
        import numpy as np
        from scipy.stats import spearmanr

        valid = [s for s in stats if "ref_score" in s]
        a, b = [s["ref_score"] for s in valid], [s["hyp_score"] for s in valid]
        usable = len(a) > 1 and len(set(a)) > 1 and len(set(b)) > 1
        scores["pearson"] = {**metric(float(np.corrcoef(a, b)[0, 1]) if usable else None,
                                     True, "r"), "n": len(valid)}
        scores["spearman"] = {**metric(float(spearmanr(a, b).statistic) if usable else None,
                                      True, "rho"), "n": len(valid)}
    if task == "verification":
        valid = [s for s in stats if "same_speaker" in s]
        pos = [s["similarity"] for s in valid if s["same_speaker"]]
        neg = [s["similarity"] for s in valid if not s["same_speaker"]]
        eer = None
        if pos and neg:
            thresholds = [-math.inf, *sorted(set(pos + neg)), math.inf]
            curve = [(sum(x < t for x in pos) / len(pos), sum(x >= t for x in neg) / len(neg))
                     for t in thresholds]
            for (f0, a0), (f1, a1) in zip(curve, curve[1:]):
                if f0 <= a0 and f1 >= a1:
                    weight = (a0 - f0) / ((f1 - a1) - (f0 - a0))
                    eer = f0 + weight * (f1 - f0)
                    break
        scores["eer"] = {**metric(eer, False, note="linear interpolation of empirical ROC"),
                         "n": len(valid)}
    return scores


def parse_syncnet(text: str) -> dict[str, dict]:
    """Parse the explicit labels emitted by the official SyncNet evaluator."""
    patterns = {"lse_c": r"(?:Confidence|LSE[-_]C)\s*[:=]\s*([-+\d.eE]+)",
                "lse_d": r"(?:Min dist|LSE[-_]D)\s*[:=]\s*([-+\d.eE]+)",
                "av_offset_frames": r"(?:AV offset|Offset)\s*[:=]\s*([-+\d.eE]+)"}
    out = {}
    for name, pattern in patterns.items():
        values = [float(x) for x in re.findall(pattern, text, re.IGNORECASE)]
        if values:
            out[name] = metric(sum(values) / len(values), name == "lse_c",
                               "frames" if name == "av_offset_frames" else "score")
    if "lse_c" not in out or "lse_d" not in out:
        raise ValueError("SyncNet output must include Confidence/LSE-C and Min dist/LSE-D")
    return out
