import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import performance_study
from performance_study import LABELS,prepare,template_id,source_role,read_split,metrics,select

class StudyTests(unittest.TestCase):
    def test_template_normalization(self):
        self.assertEqual(template_id('Pay 123 at https://a.example NOW'),template_id('pay 456 at https://b.example now'))
        self.assertEqual(template_id('CONTACT a@example.com'),template_id('contact b@example.org'))
        self.assertNotEqual(template_id('pay fee'),template_id('appointment confirmed'))

    def test_official_roles_and_disjoint_groups(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);data=root/'data.csv';origins=root/'provenance.jsonl';rows=[];provenance=[]
            for label in LABELS:
                for role,filename in [('train','train'),('val','validation'),('test','test')]:
                    text=label+' '+role+' distinctive message'
                    rows.append(dict(text=text,detailed_category=label,binary_label='0' if label=='legitimate' else '1',data_type='email'))
                    provenance.append(dict(sample_id=hashlib.sha256(text.encode()).hexdigest(),row_index=len(provenance),dataset='difraud_fixture',source_file='difraud/fixture/'+filename+'.jsonl'))
            with data.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
            origins.write_text(''.join(json.dumps(row)+'\n' for row in provenance))
            report=prepare(data,origins,root/'study')
            self.assertEqual(report['counts'],{'train':9,'val':9,'test':9})
            self.assertEqual(len(read_split(root/'study','train')),9)
            study_rows=[json.loads(line) for line in (root/'study/train.jsonl').read_text().splitlines()]
            study_rows[0]['text']='changed'
            (root/'study/train.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in study_rows))
            with self.assertRaisesRegex(ValueError,'identities'):read_split(root/'study','train')
            manifest=json.loads((root/'study/manifest.json').read_text())
            ids={role:{row['group_id'] for row in records} for role,records in manifest['split_ids'].items()}
            for left,right in [('train','val'),('train','test'),('val','test')]:self.assertFalse(ids[left]&ids[right])
            with self.assertRaises(ValueError):prepare(data,origins,root/'study')
            provenance[0]['sample_id']='bad';origins.write_text(''.join(json.dumps(row)+'\n' for row in provenance))
            with self.assertRaisesRegex(ValueError,'identity'):prepare(data,origins,root/'bad')

    def test_prediction_cardinality_must_match_rows(self):
        rows=[{'detailed_category':'legitimate'}, {'detailed_category':'phishing'}]
        # Short predictions previously discarded the unpredicted fraud row and
        # falsely reported perfect binary accuracy on only one sample.
        for predictions in [['legitimate'], ['legitimate','phishing','legitimate']]:
            with self.subTest(predictions=predictions):
                with self.assertRaisesRegex(ValueError,'Prediction count'):
                    metrics(rows,predictions)

    def test_aligned_predictions_score_every_row_in_both_tasks(self):
        rows=[{'detailed_category':'legitimate'}, {'detailed_category':'phishing'}]
        report=metrics(rows,['legitimate','phishing'])
        self.assertEqual(report['nine_class']['samples'],2)
        self.assertEqual(report['binary']['samples'],2)
        self.assertEqual(report['binary']['accuracy'],1.0)
        self.assertEqual(report['binary']['per_class']['fraud']['support'],1)

    def test_predictions_iterable_is_reused_for_both_reports(self):
        rows=[{'detailed_category':'legitimate'}, {'detailed_category':'phishing'}]
        self.assertEqual(metrics(rows,iter(['legitimate','phishing'])),
                         metrics(rows,['legitimate','phishing']))

    def test_unknown_official_split_rejected(self):
        with self.assertRaises(ValueError):source_role({'dataset':'difraud_sms','source_file':'other.csv'})

def write_fixture(root,skip=None):
    data=root/'data.csv';origins=root/'provenance.jsonl';rows=[];provenance=[]
    for label in LABELS:
        for role,filename in [('train','train'),('val','validation'),('test','test')]:
            if (label,role)==skip:continue
            text=label+' '+role+' distinctive message'
            rows.append(dict(text=text,detailed_category=label))
            provenance.append(dict(sample_id=hashlib.sha256(text.encode()).hexdigest(),row_index=len(provenance),dataset='difraud_fixture',source_file='difraud/fixture/'+filename+'.jsonl'))
    with data.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    origins.write_text(''.join(json.dumps(row)+'\n' for row in provenance))
    return data,origins


class InputSnapshotTests(unittest.TestCase):
    def test_manifest_hashes_identify_the_parsed_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            data,origins=write_fixture(root)
            originals={path:path.read_bytes() for path in (data,origins)}
            original_template_id=performance_study.template_id
            def replace_inputs_mid_parse(text):
                # A dataset rebuild atomically replaces both inputs while prepare
                # is still parsing the previous files.
                for path in originals:
                    if path.read_bytes()==originals[path]:
                        (root/'rebuilt').write_bytes(b'rebuilt '+path.name.encode())
                        (root/'rebuilt').replace(path)
                return original_template_id(text)
            with mock.patch.object(performance_study,'template_id',replace_inputs_mid_parse):
                report=prepare(data,origins,root/'study')
            # The manifest used to hash the replaced files, not the rows it split.
            self.assertEqual(report['input_sha256'],hashlib.sha256(originals[data]).hexdigest())
            self.assertEqual(report['provenance_sha256'],hashlib.sha256(originals[origins]).hexdigest())
            self.assertEqual(report['counts'],{'train':9,'val':9,'test':9})
            self.assertEqual(len(read_split(root/'study','test')),9)


class FrozenOutputTests(unittest.TestCase):
    def test_failed_prepare_leaves_no_partial_study(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            data,origins=write_fixture(root,skip=('phishing','val'))
            # The coverage check used to run after train.jsonl was written, so the
            # retry below was refused with 'Output already exists'.
            with self.assertRaisesRegex(ValueError,'all nine classes'):prepare(data,origins,root/'study')
            self.assertEqual(sorted(p.name for p in root.iterdir()),['data.csv','provenance.jsonl'])
            data,origins=write_fixture(root)
            self.assertEqual(prepare(data,origins,root/'study')['counts'],{'train':9,'val':9,'test':9})
            self.assertEqual(sorted(p.name for p in (root/'study').iterdir()),
                             ['manifest.json','test.jsonl','train.jsonl','val.jsonl'])
            self.assertEqual(len(read_split(root/'study','val')),9)
            self.assertEqual(sorted(p.name for p in root.iterdir()),['data.csv','provenance.jsonl','study'])

    def test_failed_select_leaves_no_run_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            run=Path(temporary)/'models'
            def crash(study,staging):
                (staging/'word_baseline.joblib').write_bytes(b'partial')
                raise MemoryError('fit failed')
            with mock.patch.object(performance_study,'_select',crash):
                with self.assertRaises(MemoryError):select(Path(temporary)/'split',run)
            self.assertEqual(list(Path(temporary).iterdir()),[])
            def finish(study,staging):(staging/'selection.json').write_text('{}')
            with mock.patch.object(performance_study,'_select',finish):select(Path(temporary)/'split',run)
            self.assertEqual([p.name for p in run.iterdir()],['selection.json'])
            with self.assertRaisesRegex(ValueError,'Run exists'):select(Path(temporary)/'split',run)


if __name__=='__main__':unittest.main()
