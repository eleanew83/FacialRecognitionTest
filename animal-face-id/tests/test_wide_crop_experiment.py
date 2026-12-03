"""Verify image provenance, unchanged folds and pairing across different crop pixels."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from build_reviewed_wide_dataset import build, encode_crop, expand_box, process_item, read, recover_box, sha, write
from compare_wide_experiment import compare, matched_settings, paired_rows
from compare_reviewed_results import metrics, paired_accuracy, save_csv
from train_reviewed_wide import preflight
from submit_reviewed_wide import submit
from src.datasets.split_integrity import file_fingerprint


class WideCropTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.rng=np.random.default_rng(42)
        cv2.setNumThreads(1)

    def fixture(self):
        root=self.root
        registry=root/'registry.json'
        identities={n:{'gender':s,'current_group':'G','source_directory':f'G/{s}/{n}'}
                    for n,s in [('A','females'),('B','males')]}
        write(registry,{'version':'fixture','aliases':{},'identities':identities})
        payload={s:[] for s in ('train','val','test')};items=[]
        for split in payload:
            for identity in identities:
                source=root/(split+identity+'.jpg')
                ok,encoded=cv2.imencode('.jpg',self.rng.integers(0,256,(96,96,3),dtype=np.uint8))
                self.assertTrue(ok);source.write_bytes(encoded.tobytes())
                rgb=cv2.cvtColor(cv2.imdecode(encoded,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
                encoder='historical_opencv95' if identity=='A' else 'manual_pillow95_444'
                relative=f'{split}/{identity}/face.jpg'
                face=root/'narrow'/relative;face.parent.mkdir(parents=True,exist_ok=True)
                face.write_bytes(encode_crop(rgb,[24,24,72,72],encoder))
                row={'path':relative,'id':identity,**identities[identity],
                     'identity_registry_version':'fixture',**file_fingerprint(face),
                     'source_group':split+identity,'camera_aliases':[split+identity]}
                payload[split].append(row)
                items.append({'split':split,'baseline':row,'baseline_path':str(face),
                              'source_path':str(source),'source_sha256':sha(source),'encoder':encoder,
                              'normalized_box':None if identity=='A' else [.25,.25,.5,.5]})
        manifest=root/'narrow/splits.json';write(manifest,payload)
        benchmark={'schema_version':1,'name':'fixture','class_names':['A','B'],
                   'reference_evaluation':{'tta_mode':'mean','tta_angles':[-30,-20,-10,0,10,20,30],
                                           'logit_adjust_tau':0},'splits':{}}
        for split in ('val','test'):
            benchmark['splits'][split]=[{**r,'current_path':str(root/'narrow'/r['path']),
                                        'historical_path':str(root/'narrow'/r['path'])} for r in payload[split]]
        benchmark_path=root/'baseline_benchmark.json';write(benchmark_path,benchmark)
        cfg={'name':'control','data':{'raw_root':str(root/'narrow'),'splits_path':str(manifest),
             'identity_registry':str(registry),'evaluation_subset':str(benchmark_path),
             'evaluation_subset_sha256':sha(benchmark_path),'evaluation_tta':'mean','image_size':224},
             'model':{'head':'arcface'},'trainer':{'seed':42,'max_epochs':30,'checkpoint_dir':str(root/'weights')},
             'inference':{}}
        config=root/'baseline.yaml';config.write_text(yaml.safe_dump(cfg))
        plan={'name':'fixture_wide','factor':1.5,'output':str(root/'wide'),'run_directory':str(root/'run'),
              'baseline_config':str(config),'baseline_benchmark':str(benchmark_path),
              'baseline_benchmark_sha256':sha(benchmark_path),'items':items,'policy':'test',
              'effective_train_validation_test':{'train':2,'val':2,'test':2},
              'input_sha256':{str(p):sha(p) for p in (registry,manifest,benchmark_path,config)}}
        return plan,payload,cfg

    def test_expansion_is_centered_and_clipped_without_moving_the_target(self):
        self.assertEqual(expand_box([20,20,60,60],(100,100)),[10,10,70,70])
        self.assertEqual(expand_box([0,0,40,40],(50,50)),[0,0,50,50])
        with self.assertRaises(ValueError):expand_box([0,0,10,10],(20,20),1)
        with self.assertRaises(ValueError):expand_box([-1,0,10,10],(20,20))

    def test_recovers_approved_face_with_exact_historical_jpeg_proof(self):
        plan,_,_=self.fixture();item=plan['items'][0]
        result=process_item(item)
        self.assertEqual(result['face_box_xyxy'],[24,24,72,72])
        self.assertEqual(result['wide_box_xyxy'],[12,12,84,84])
        self.assertTrue(result['exact_narrow_jpeg_recreation'])

    def test_wrong_source_or_manual_coordinates_are_rejected(self):
        plan,_,_=self.fixture();item=copy.deepcopy(plan['items'][1])
        item['normalized_box']=[0,0,.5,.5]
        with self.assertRaisesRegex(ValueError,'recreate approved JPEG'):process_item(item)
        item=copy.deepcopy(plan['items'][0]);item['source_sha256']='changed'
        with self.assertRaisesRegex(ValueError,'source changed'):process_item(item)
        rgb=self.rng.integers(0,256,(96,96,3),dtype=np.uint8)
        with self.assertRaisesRegex(ValueError,'uniquely recreate'):
            recover_box(rgb,rgb[24:72,24:72],'wrong-hash','historical_opencv95')

    def test_complete_build_preserves_samples_folds_registry_and_eval_cohort(self):
        plan,payload,_=self.fixture();build(plan,workers=2)
        cfg,outputs,summary=preflight(plan)
        self.assertEqual(summary['exact_narrow_jpeg_recreation'],6)
        self.assertEqual(summary['expanded_samples'],6)
        self.assertEqual(summary['physical_splits'],{'train':2,'val':2,'test':2})
        self.assertEqual(sha(cfg['data']['identity_registry']),sha(self.root/'registry.json'))
        self.assertEqual(cfg['trainer']['seed'],42)
        self.assertNotIn('auxiliary_sex',cfg['trainer'])
        generated=read(cfg['data']['splits_path'])
        for split,rows in generated.items():
            for original,row in zip(payload[split],rows):
                self.assertEqual(row['baseline_face_sha256'],original['sha256'])
                self.assertEqual(row['source_group'],original['source_group'])
                self.assertNotEqual(row['pixels_sha256'],original['pixels_sha256'])
        self.assertTrue(outputs['best.pt'].endswith('fixture_wide_best.pt'))

    def test_changed_input_aborts_build_before_output_publication(self):
        plan,_,_=self.fixture();Path(plan['baseline_config']).write_text('changed')
        with self.assertRaisesRegex(ValueError,'input changed'):build(plan,workers=1)
        self.assertFalse(Path(plan['output']).exists())

    def test_failed_geometry_does_not_publish_a_partial_training_dataset(self):
        plan,_,_=self.fixture();plan['items'][1]['normalized_box']=[0,0,.5,.5]
        with self.assertRaises(ValueError):build(plan,workers=1)
        self.assertFalse(Path(plan['output']).exists())

    def test_fold_or_source_group_changes_are_rejected_even_with_updated_file_hash(self):
        plan,_,_=self.fixture();build(plan,workers=1)
        path=Path(plan['output'])/'faces/splits.json'
        manifest=read(path);manifest['train'][0]['source_group']='different';write(path,manifest)
        summary_path=Path(plan['output'])/'summary.json';summary=read(summary_path)
        summary['manifest_sha256']=sha(path);write(summary_path,summary)
        with self.assertRaisesRegex(ValueError,'camera groups or folds changed'):preflight(plan)

    def test_pairing_allows_different_pixels_but_keeps_reviewed_sample_keys(self):
        plan,_,cfg=self.fixture();build(plan,workers=1)
        old=read(plan['baseline_benchmark']);new=read(Path(plan['output'])/'benchmark.json')
        original_rows=[{'image_path':s['current_path'],'true_id':s['id'],'pred_id':'B'} for s in old['splits']['test']]
        wide_rows=[{'image_path':s['current_path'],'true_id':s['id'],'pred_id':s['id']} for s in reversed(new['splits']['test'])]
        a,b=paired_rows(original_rows,wide_rows,old,new)
        self.assertEqual(paired_accuracy(a,b,repeats=20)['accuracy_delta'],.5)
        trained=yaml.safe_load((Path(plan['output'])/'train_config.yaml').read_text())
        matched_settings(cfg,trained)
        trained['trainer']['seed']=43
        with self.assertRaisesRegex(ValueError,'change only image crops'):matched_settings(cfg,trained)
        new['splits']['test'][0]['baseline_sha256']='not-a-reviewed-crop'
        with self.assertRaises(KeyError):paired_rows(original_rows,wide_rows,old,new)

    def test_submission_uses_afterok_and_records_both_jobs_without_touching_control(self):
        plan,_,_=self.fixture();plan_path=self.root/'submission/plan.json'
        before=sha(plan['baseline_config'])
        with patch('submit_reviewed_wide.create_plan',return_value=plan), \
             patch('submit_reviewed_wide.ROOT',self.root), \
             patch('submit_reviewed_wide.subprocess.check_output',side_effect=['12345\n','12346\n']) as call:
            submit(plan_path,do_submit=True)
            args=call.call_args_list[1].args[0]
            self.assertIn('--dependency=afterok:12345',args)
            self.assertIn('--kill-on-invalid-dep=yes',args)
            self.assertEqual(read(plan_path.with_name('plan_jobs.json'))['training_job'],'12346')
            with self.assertRaises(FileExistsError):submit(plan_path,do_submit=True)
        self.assertEqual(sha(plan['baseline_config']),before)

    def test_final_reports_compare_both_historical_and_cleaned_predictions(self):
        plan,_,control=self.fixture();build(plan,workers=1)
        output=Path(plan['output']);wide=yaml.safe_load((output/'train_config.yaml').read_text())
        old=read(plan['baseline_benchmark']);new=read(output/'benchmark.json')
        narrow_rows=[{'image_path':s['current_path'],'true_id':s['id'],'pred_id':'B'} for s in old['splits']['test']]
        wide_rows=[{'image_path':s['current_path'],'true_id':s['id'],'pred_id':s['id']} for s in new['splits']['test']]
        save_csv(self.root/'baseline_predictions.csv',narrow_rows)
        runs=[self.root/'clean_run',self.root/'wide_run']
        for run,cfg,rows,benchmark_path in [(runs[0],control,narrow_rows,Path(plan['baseline_benchmark'])),
                                           (runs[1],wide,wide_rows,output/'benchmark.json')]:
            (run/'eval').mkdir(parents=True)
            (run/'config.yaml').write_text(yaml.safe_dump(cfg))
            summary={**metrics(rows,['A','B']),'split':'test','tta_mode':'mean','logit_adjust_tau':0,
                     'tta_angles':[-30,-20,-10,0,10,20,30],
                     'evaluation_benchmark':{'sha256':sha(benchmark_path)}}
            write(run/'eval/toy_metrics_summary.json',summary)
            save_csv(run/'eval/toy_hard_examples.csv',list(reversed(rows)))
        write(runs[0]/'paired_comparison.json',{})
        write(runs[1]/'setup.json',plan)
        compare(runs[1],runs[0])
        for name in ('historical','clean_baseline'):
            result=read(runs[1]/(name+'_comparison.json'))
            self.assertEqual(result['accuracy_delta'],.5)
            self.assertEqual(result['baseline']['num_samples'],2)
        self.assertTrue((runs[1]/'per_individual_comparison.csv').is_file())


if __name__=='__main__':
    unittest.main()
