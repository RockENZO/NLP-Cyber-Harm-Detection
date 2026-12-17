"""Exercise the scorer with synthetic labels and no model or corpus."""
import contextlib
import hashlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluate_predictions import compare_predictions, main, score_rows


HEADER = 'sample_id,true_label,predicted_label\n'


class PairedEvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.reference = root / 'reference.csv'
        self.baseline = root / 'baseline.csv'
        self.candidate = root / 'candidate.csv'
        self.report = root / 'report.json'
        self.labels = root / 'labels.json'
        self.labels.write_text('["fraud","legitimate","absent"]')
        self.reference.write_bytes(b'sample_id,true_label\r\nprivate-a,fraud\r\nprivate-b,legitimate\r\n')
        self.baseline.write_text(HEADER + 'private-a,fraud,legitimate\nprivate-b,legitimate,legitimate\n')
        self.candidate.write_text(HEADER + 'private-b,legitimate,fraud\nprivate-a,fraud,fraud\n')
        self.args = [str(self.candidate), '--labels', str(self.labels), '--output', str(self.report)]
        self.frozen = ['--reference', str(self.reference)]
        self.paired = self.frozen + ['--baseline', str(self.baseline)]

    def evaluate(self, options):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            main(self.args + options)
        self.assertNotIn('private-', stdout.getvalue())
        self.assertEqual(json.loads(stdout.getvalue()), json.loads(self.report.read_text()))
        return json.loads(stdout.getvalue())

    def reject(self, options):
        self.report.write_bytes(b'previous')
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit):
            main(self.args + options)
        self.assertNotIn('private-', errors.getvalue())
        self.assertEqual(self.report.read_bytes(), b'previous')

    def test_equal_scores_hide_regressions(self):
        single = self.evaluate(self.frozen)
        self.assertNotIn('comparison', single)
        report = self.evaluate(self.paired)
        comparison = report.pop('comparison')
        report.pop('baseline_sha256')
        self.assertEqual(report, single)
        self.assertEqual(comparison['delta'], {'accuracy': 0, 'macro_f1': 0})
        self.assertEqual(comparison['by_true_label']['fraud']['fixed'], 1)
        self.assertEqual(comparison['by_true_label']['legitimate']['regressed'], 1)
        self.assertEqual(sum(comparison['by_true_label']['absent'].values()), 0)
        self.assertEqual(comparison['baseline']['legitimate_false_positive_rate'], 0)
        self.assertEqual(report['legitimate_false_positive_rate'], 1)

    def test_reject_mismatches_in_either_export(self):
        for path in (self.candidate, self.baseline):
            original = path.read_bytes()
            for rows in ['private-a,fraud,fraud\n', 'private-a,fraud,fraud\n' * 2,
                         'private-b,fraud,fraud\nprivate-a,legitimate,legitimate\n',
                         'private-x,fraud,fraud\nprivate-b,legitimate,fraud\n',
                         'private-a,fraud,unknown\nprivate-b,legitimate,fraud\n']:
                with self.subTest(path=path.name, rows=rows):
                    path.write_text(HEADER + rows)
                    self.reject(self.paired)
            path.write_bytes(original)

    def test_bad_reference_and_options(self):
        self.reject(['--baseline', str(self.baseline)])
        self.reject(self.frozen + ['--expected-ids', str(self.labels)])
        for data in ['sample_id,true_label\n', 'sample_id,true_label\nprivate-a,fraud\nprivate-a,fraud\nprivate-b,legitimate\n',
                     'sample_id,true_label\n ,fraud', 'sample_id,true_label\nprivate-a,',
                     'sample_id,true_label\nprivate-a,fraud,extra',
                     'sample_id,true_label\nprivate-a,"fraud', HEADER + 'private-a,fraud,fraud']:
            self.reference.write_text(data)
            self.reject(self.frozen)

    def test_protect_input_aliases(self):
        for path in (self.reference, self.baseline):
            original = path.read_bytes()
            self.report.symlink_to(path)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(self.args + self.paired)
            self.assertEqual(path.read_bytes(), original)
            self.report.unlink()

    def test_hashes_track_original_bytes(self):
        paths = {'reference': self.reference, 'baseline': self.baseline, 'predictions': self.candidate}
        hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}

        def replace_then_score(*args, **kwargs):
            for path in paths.values():
                path.write_text('changed')
            return score_rows(*args, **kwargs)

        with patch('evaluate_predictions.score_rows', side_effect=replace_then_score):
            report = self.evaluate(self.paired)
        for key, digest in hashes.items():
            self.assertEqual(report[key + '_sha256'], digest)

    def test_shuffled_multiclass_against_independent_counts(self):
        rng = random.Random(41)
        labels = ['a', 'b', 'c']
        truth = {str(i): rng.choice(labels) for i in range(300)}
        before, after = ({key: rng.choice(labels) for key in truth} for _ in range(2))

        def export(values):
            rows = [f'{key},{truth[key]},{value}\n' for key, value in values.items()]
            rng.shuffle(rows)
            return (HEADER + ''.join(rows)).encode()

        report = compare_predictions(export(after), export(before), truth, labels)
        comparison = report['comparison']
        for label in labels:
            ids = {key for key in truth if truth[key] == label}
            old = {key for key in ids if before[key] == label}
            new = {key for key in ids if after[key] == label}
            self.assertEqual(comparison['by_true_label'][label], {
                'fixed': len(new - old), 'regressed': len(old - new),
                'both_correct': len(old & new), 'both_wrong': len(ids - old - new)})
        delta = sum(int(after[k] == v) - int(before[k] == v) for k, v in truth.items())
        self.assertAlmostEqual(comparison['delta']['accuracy'], delta / len(truth))
