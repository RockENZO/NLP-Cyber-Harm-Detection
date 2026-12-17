"""Score predictions on a held-out CSV without depending on ML packages."""

import argparse
import csv
import json
import hashlib
import io
import tempfile
from collections import Counter
from pathlib import Path


def score_rows(rows, labels=None):
    # Keep label-pair counts rather than retaining all prediction row objects.
    # Inputs may be single-pass iterators; metadata fields are not model features.
    counts, observed, samples = Counter(), set(), 0
    for row in rows:
        if any(not isinstance(row.get(field), str) or not row[field].strip()
               for field in ("true_label", "predicted_label")):
            raise ValueError("Prediction labels must be nonempty strings")
        actual, predicted = row["true_label"], row["predicted_label"]
        counts[actual, predicted] += 1
        observed.update((actual, predicted))
        samples += 1
    if not samples:
        raise ValueError("Prediction file has no data rows")
    if labels is not None and not isinstance(labels, (list, tuple)):
        raise ValueError("Labels must be an ordered array of nonempty strings")
    labels = list(labels) if labels is not None else sorted(observed)
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("Labels must be nonempty strings")
    if not labels or len(set(labels)) != len(labels) or not observed.issubset(labels):
        raise ValueError("Labels must be unique and include every observed label")
    per_class = {}
    for label in labels:
        tp = counts[label, label]
        fp = sum(counts[actual, label] for actual in labels if actual != label)
        fn = sum(counts[label, predicted] for predicted in labels if predicted != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"support": tp + fn, "precision": precision,
                            "recall": recall, "f1": f1}
    legitimate_support = sum(counts['legitimate', predicted] for predicted in labels)
    false_positives = sum(counts['legitimate', predicted] for predicted in labels if predicted != 'legitimate')
    return {
        "labels": labels,
        "legitimate_false_positive_rate": false_positives / legitimate_support if legitimate_support else None,
        "samples": samples,
        "accuracy": sum(counts[label, label] for label in labels) / samples,
        "macro_f1": sum(item["f1"] for item in per_class.values()) / len(labels),
        "per_class": per_class,
        "confusion_matrix": {actual: {predicted: counts[actual, predicted]
                                       for predicted in labels} for actual in labels},
    }


def validate_csv_quotes(text):
    """Reject bare quotes that csv's strict dialect still accepts literally."""
    state = "start"
    for char in text:
        if state == "quoted":
            if char == '"':
                state = "after_quote"
        elif state == "after_quote":
            if char == '"':
                state = "quoted"
            elif char == ',' or char in '\r\n':
                state = "start"
            else:
                raise ValueError("Unexpected character after a closing CSV quote")
        elif char == '"':
            if state != "start":
                raise ValueError("Bare quote in an unquoted CSV field")
            state = "quoted"
        elif char == ',' or char in '\r\n':
            state = "start"
        else:
            state = "unquoted"
    if state == "quoted":
        raise ValueError("Unterminated quoted CSV field")


def read_expected_ids(snapshot):
    """Read the frozen list into a set of IDs still to be scored."""
    ids = json.loads(snapshot.decode("utf-8"))
    if not isinstance(ids, list) or not ids or any(
        not isinstance(item, str) or not item.strip() for item in ids
    ):
        raise ValueError("Expected IDs must be a nonempty JSON array of nonempty strings")
    remaining = set(ids)
    if len(remaining) != len(ids):
        raise ValueError("Expected IDs must be unique")
    return remaining


def csv_rows(snapshot, *, reference=False, require_id=False):
    """Apply the same strict dialect and width checks to all input snapshots."""
    text = snapshot.decode("utf-8")
    validate_csv_quotes(text)
    with io.StringIO(text, newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        if any(not name.strip() for name in fields) or len(set(fields)) != len(fields):
            raise ValueError("CSV column names must be nonempty and unique")
        if reference:
            if set(fields) != {"sample_id", "true_label"}:
                raise ValueError("Reference must contain only sample_id and true_label")
        elif not {"true_label", "predicted_label"}.issubset(fields):
            raise ValueError("CSV must contain true_label and predicted_label columns")
        if require_id and "sample_id" not in fields:
            raise ValueError("CSV must contain sample_id for frozen evaluation")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"CSV row ending at line {reader.line_num} has the wrong number of columns")
            yield reader.line_num, row


def read_reference(snapshot):
    truth = {}
    for line, row in csv_rows(snapshot, reference=True):
        key = row["sample_id"]
        if not key.strip() or key in truth or not row["true_label"].strip():
            raise ValueError(f"Invalid reference or repeated ID at CSV line {line}")
        truth[key] = row["true_label"]
    if not truth:
        raise ValueError("Reference has no data rows")
    return truth


def checked_rows(snapshot, expected=None, truth=None):
    remaining = set(truth) if truth is not None else expected
    for line, row in csv_rows(snapshot, require_id=remaining is not None):
        if remaining is not None:
            key = row["sample_id"]
            if key not in remaining:
                raise ValueError(f"Unexpected or repeated sample ID at CSV line {line}")
            remaining.remove(key)
            if truth is not None and row["true_label"] != truth[key]:
                raise ValueError(f"Ground truth mismatch at CSV line {line}")
        yield row
    if remaining:
        raise ValueError(f"Predictions are missing {len(remaining)} expected sample IDs")


def compare_predictions(candidate, baseline, truth, labels):
    """Align by ID and count paired outcomes without publishing sample identifiers."""
    previous = {}

    def remember_baseline():
        for row in checked_rows(baseline, truth=truth):
            previous[row["sample_id"]] = row["predicted_label"]
            yield row

    baseline_scores = score_rows(remember_baseline(), labels)
    outcomes = {label: dict(both_correct=0, fixed=0, regressed=0, both_wrong=0)
                for label in baseline_scores["labels"]}

    def compare_rows():
        for row in checked_rows(candidate, truth=truth):
            actual = row["true_label"]
            before = previous[row["sample_id"]] == actual
            after = row["predicted_label"] == actual
            if before:
                outcome = "both_correct" if after else "regressed"
            else:
                outcome = "fixed" if after else "both_wrong"
            outcomes[actual][outcome] += 1
            yield row

    result = score_rows(compare_rows(), labels)
    result["comparison"] = {
        "baseline": baseline_scores,
        "by_true_label": outcomes,
        "delta": {key: result[key] - baseline_scores[key] for key in ("accuracy", "macro_f1")},
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path,
                        help="CSV with true_label and predicted_label columns")
    parser.add_argument("--output", type=Path, default=Path("evaluation.json"))
    parser.add_argument('--labels', type=Path, default=Path(__file__).with_name('labels.json'), help='Explicit ordered label universe JSON')
    membership = parser.add_mutually_exclusive_group()
    membership.add_argument("--expected-ids", type=Path,
                            help="JSON array of frozen sample IDs for exact CSV coverage")
    membership.add_argument("--reference", type=Path,
                            help="Frozen CSV with sample_id,true_label for exact coverage and truth checks")
    parser.add_argument("--baseline", type=Path,
                        help="Compare with another prediction CSV on the same --reference")
    args = parser.parse_args(argv)
    if args.baseline and not args.reference:
        parser.error("--baseline requires --reference")
    sources = {"predictions": args.predictions, "labels": args.labels}
    for key in ("expected_ids", "reference", "baseline"):
        if getattr(args, key) is not None:
            sources[key] = getattr(args, key)
    for source in sources.values():
        if args.output.resolve() == source.resolve() or (
            args.output.exists() and source.exists() and args.output.samefile(source)
        ):
            parser.error("Output report must not overwrite an evaluation input")
    # Each digest covers the very same bytes consumed by the parser.
    try:
        snapshots = {key: path.read_bytes() for key, path in sources.items()}
        universe = json.loads(snapshots["labels"].decode("utf-8"))
        if not isinstance(universe, list):
            raise ValueError("Labels JSON must be an ordered array of nonempty strings")
        expected = read_expected_ids(snapshots["expected_ids"]) if args.expected_ids else None
        truth = read_reference(snapshots["reference"]) if args.reference else None
        if args.baseline:
            result = compare_predictions(snapshots["predictions"], snapshots["baseline"], truth, universe)
        else:
            result = score_rows(checked_rows(snapshots["predictions"], expected, truth), universe)
    except (csv.Error, OSError, ValueError) as error:
        parser.error(str(error))
    for key, snapshot in snapshots.items():
        result[key + "_sha256"] = hashlib.sha256(snapshot).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent,
                                         prefix=".evaluation-", delete=False) as report:
            temporary = Path(report.name)
            report.write(json.dumps(result, indent=2) + "\n")
        # Replace the directory entry rather than following an output alias
        # created after the initial input-identity check.
        temporary.replace(args.output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
