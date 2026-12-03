"""Protect the ID-only control and exercise actual multitask gradients/I/O."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
from src.training.sex_auxiliary import (
    UNKNOWN_SEX, auxiliary_sex_loss, build_sex_head, sex_confusion, sex_index,
    sex_labels, sex_metrics, sex_settings,
)
from src.training.train import _run_phase, _save_checkpoint, train_closed_set
from src.training.evaluate import _collect_outputs, _load_checkpoint, run_final_evaluation
from compare_sex_experiment import compare_runs, error_breakdown, individual_metrics, matched_settings
from compare_reviewed_results import metrics


class Loader(list):
    dataset = SimpleNamespace(classes=('A','B','C','D','E'),
        class_to_idx={name:i for i,name in enumerate('ABCDE')})


class SexAuxiliaryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = nn.Linear(4,3)
        self.head = nn.Linear(3,5)
        self.batch = {'image':torch.randn(5,4), 'label':torch.arange(5)}
        self.loader = Loader([self.batch])
        self.targets = torch.tensor([0,1,0,1,0])

    def test_head_initialization_preserves_main_rng_stream(self):
        before=torch.get_rng_state().clone()
        head=build_sex_head(3)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertEqual(head.weight.shape,(2,3))

    def test_sex_loss_backpropagates_to_shared_features_and_auxiliary_head(self):
        features=torch.randn(4,3,requires_grad=True)
        head=build_sex_head(3)
        auxiliary_sex_loss(head(features),torch.tensor([0,1,0,1])).backward()
        self.assertGreater(features.grad.abs().sum().item(),0)
        self.assertGreater(head.weight.grad.abs().sum().item(),0)

    def test_zero_auxiliary_weight_matches_the_id_only_optimizer_step(self):
        model,head=copy.deepcopy(self.model),copy.deepcopy(self.head)
        aux=build_sex_head(3)
        control=torch.optim.SGD(list(self.model.parameters())+list(self.head.parameters()),lr=.01)
        treatment=torch.optim.SGD(list(model.parameters())+list(head.parameters())+list(aux.parameters()),lr=.01)
        baseline=_run_phase(self.model,self.head,self.loader,nn.CrossEntropyLoss(),torch.device('cpu'),
                            'linear',optimizer=control,grad_clip=None)
        result=_run_phase(model,head,self.loader,nn.CrossEntropyLoss(),torch.device('cpu'),
                          'linear',optimizer=treatment,grad_clip=None,
                          sex_head=aux,sex_targets=self.targets,sex_weight=0)
        self.assertEqual(baseline['loss'],result['loss'])
        self.assertEqual(baseline['top1'],result['top1'])
        for a,b in zip(list(self.model.parameters())+list(self.head.parameters()),
                       list(model.parameters())+list(head.parameters())):
            torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_nonzero_auxiliary_loss_changes_shared_learning_and_trains_sex_head(self):
        aux=build_sex_head(3);before=aux.weight.detach().clone()
        control_model,control_head=copy.deepcopy(self.model),copy.deepcopy(self.head)
        optimizer=torch.optim.SGD(list(self.model.parameters())+list(self.head.parameters())+list(aux.parameters()),lr=.03)
        control=torch.optim.SGD(list(control_model.parameters())+list(control_head.parameters()),lr=.03)
        result=_run_phase(self.model,self.head,self.loader,nn.CrossEntropyLoss(),torch.device('cpu'),
                          'linear',optimizer=optimizer,grad_clip=None,
                          sex_head=aux,sex_targets=self.targets,sex_weight=.1)
        _run_phase(control_model,control_head,self.loader,nn.CrossEntropyLoss(),torch.device('cpu'),
                   'linear',optimizer=control,grad_clip=None)
        self.assertFalse(torch.equal(before,aux.weight))
        self.assertFalse(torch.equal(self.model.weight,control_model.weight))
        self.assertAlmostEqual(result['total_loss'],result['loss']+.1*result['sex_loss'],places=6)
        self.assertEqual(result['sex_known_samples'],5)

    def test_unknown_labels_do_not_produce_nan_or_update_auxiliary_parameters(self):
        aux=build_sex_head(3);before=aux.weight.detach().clone()
        optimizer=torch.optim.AdamW(list(self.model.parameters())+list(self.head.parameters())+list(aux.parameters()),lr=.01)
        result=_run_phase(self.model,self.head,self.loader,nn.CrossEntropyLoss(),torch.device('cpu'),
                          'linear',optimizer=optimizer,sex_head=aux,
                          sex_targets=torch.full((5,),UNKNOWN_SEX),sex_weight=.1)
        self.assertIsNone(result['sex_loss'])
        self.assertEqual(result['sex_unknown_samples'],5)
        self.assertEqual(result['total_loss'],result['loss'])
        self.assertTrue(torch.equal(before,aux.weight))

    def test_balanced_sex_accuracy_does_not_reward_majority_class_only(self):
        confusion=torch.tensor([[9,0],[1,0]])
        result=sex_metrics(confusion,12)
        self.assertEqual(result['sex_accuracy'],.9)
        self.assertEqual(result['sex_balanced_accuracy'],.5)
        self.assertEqual(result['sex_unknown_samples'],2)

    def test_explicit_unknown_sex_overrides_folder_sex_without_guessing(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'registry.json'
            p.write_text(json.dumps({'identities':{'A':{'gender':'females','sex_label':'unknown'},
                                                  'B':{'gender':'males'}}}))
            values,info=sex_labels(['B','A'],p)
            self.assertEqual(values.tolist(),[1,UNKNOWN_SEX])
            self.assertEqual(info['unknown_identities'],['A'])
        with self.assertRaises(ValueError):sex_index('probably male')

    def test_id_probabilities_are_independent_of_sex_labels_and_predictions(self):
        model=nn.Flatten();head=nn.Linear(3,5)
        images=torch.randn(5,7,3,1,1)
        loader=[{'image':images,'label':torch.arange(5),'path':list('abcde')}]
        baseline=_collect_outputs(model,head,loader,torch.device('cpu'),'linear',tta_mode='mean')
        head.auxiliary_sex=build_sex_head(3)
        treatment=_collect_outputs(model,head,loader,torch.device('cpu'),'linear',tta_mode='mean',sex_targets=self.targets)
        flipped=_collect_outputs(model,head,loader,torch.device('cpu'),'linear',tta_mode='mean',sex_targets=1-self.targets)
        np.testing.assert_array_equal(baseline['logits'],treatment['logits'])
        np.testing.assert_array_equal(treatment['logits'],flipped['logits'])
        expected=torch.stack([head.auxiliary_sex(view.flatten(1)).softmax(1) for view in images.unbind(1)],1).mean(1)
        np.testing.assert_allclose(treatment['sex_probabilities'],expected.detach().numpy(),atol=1e-7)

    def test_one_epoch_saves_auxiliary_state_and_loads_with_existing_id_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);registry=root/'registry.json'
            registry.write_text(json.dumps({'identities':{n:{'gender':'females' if i%2==0 else 'males'}
                for i,n in enumerate('ABCDE')}}))
            config={'name':'pilot','data':{'dataset_name':'macaque_faces','num_classes':5,'identity_registry':str(registry)},
                'model':{'backbone':'fixture','embedding_dim':3,'head':'linear','pretrained':False},
                'trainer':{'device':'cpu','amp':False,'max_epochs':1,'lr':.01,'seed':42,
                           'checkpoint_dir':str(root),'auxiliary_sex':{'enabled':True,'loss_weight':.1}}}
            with patch('src.training.train.build_dataloader',return_value=self.loader), \
                 patch('src.training.train.build_backbone',return_value=self.model):
                train_closed_set(config)
            payload=torch.load(root/'pilot_best.pt',map_location='cpu')
            self.assertEqual(payload['auxiliary_heads']['sex']['loss_weight'],.1)
            self.assertEqual(set(payload['head_state']),{'weight','bias'})
            plain=nn.Linear(3,5);plain.load_state_dict(payload['head_state'],strict=True)
            with patch('src.training.evaluate.build_backbone',return_value=nn.Linear(4,3)):
                _,loaded=_load_checkpoint(config,str(root/'pilot_best.pt'),torch.device('cpu'))
            torch.testing.assert_close(loaded.auxiliary_sex.weight,payload['auxiliary_heads']['sex']['state_dict']['weight'])
            with (root/'pilot_metrics.csv').open() as stream:row=next(csv.DictReader(stream))
            self.assertIn('val_sex_balanced_accuracy',row)
            self.assertIn('train_total_loss',row)
            self.assertEqual(payload['best_top1'],float(row['val_top1']))

    def test_baseline_checkpoint_schema_does_not_gain_auxiliary_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'baseline.pt'
            optimizer=torch.optim.SGD(list(self.model.parameters())+list(self.head.parameters()),lr=.1)
            _save_checkpoint(p,self.model,self.head,optimizer,1,.5,{},list('ABCDE'))
            self.assertNotIn('auxiliary_heads',torch.load(p,map_location='cpu'))

    def test_final_evaluation_writes_sex_predictions_and_annotation_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);registry=root/'registry.json'
            identities={}
            for i,name in enumerate('ABCDE'):
                gender='females' if i%2==0 else 'males'
                identities[name]={'gender':gender,'current_group':'G',
                                  'source_directory':f'G/{gender}/{name}'}
            identities['E']['sex_label']='unknown'
            registry.write_text(json.dumps({'version':'fixture','aliases':{},'identities':identities}))
            config={'data':{'dataset_name':'macaque_faces','raw_root':str(root),
                            'identity_registry':str(registry)},'model':{'head':'linear'}}
            loader=Loader([{'image':torch.randn(5,3,1,1),'label':torch.arange(5),'path':list('abcde')}])
            head=nn.Linear(3,5);head.output_class_names=list('ABCDE')
            head.auxiliary_sex=build_sex_head(3)
            with patch('src.training.evaluate.build_dataloader',return_value=loader), \
                 patch('src.training.evaluate._load_checkpoint',return_value=(nn.Flatten(),head)):
                result=run_final_evaluation(config,'fixture.pt',device='cpu',out_dir=root,
                                            make_plots=False,write_report=False)
            self.assertEqual(result['num_samples'],5)
            self.assertEqual(result['auxiliary_sex']['sex_known_samples'],4)
            self.assertEqual(result['auxiliary_sex']['sex_unknown_samples'],1)
            self.assertFalse(result['auxiliary_sex']['used_to_filter_id_predictions'])
            with next(root.glob('*_sex_predictions.csv')).open() as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),5)
            self.assertEqual(rows[-1]['true_sex'],'unknown')
            for row in rows:
                self.assertAlmostEqual(float(row['female_probability'])+float(row['male_probability']),1,places=6)

    def test_completed_runs_produce_a_paired_per_individual_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);registry=root/'registry.json'
            registry.write_text(json.dumps({'identities':{'A':{'gender':'females'},'B':{'gender':'males'}}}))
            paths=[root/'a.jpg',root/'b.jpg']
            samples=[]
            for name,path in zip('AB',paths):
                path.write_bytes(name.encode())
                samples.append({'id':name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                                'source_group':name,'current_path':str(path),'historical_path':'old/'+name})
            benchmark={'class_names':['A','B'],'splits':{'test':samples},
                       'reference_evaluation':{'tta_angles':[-30,-20,-10,0,10,20,30]}}
            encoded=json.dumps(benchmark);digest=hashlib.sha256(encoded.encode()).hexdigest()
            runs=[root/'baseline',root/'sex']
            for index,run in enumerate(runs):
                (run/'eval').mkdir(parents=True)
                (run/'benchmark.json').write_text(encoded)
                config={'name':run.name,'inference':{},
                        'data':{'identity_registry':str(registry),'evaluation_subset':str(run/'benchmark.json'),
                                'evaluation_subset_sha256':digest},'trainer':{'seed':42}}
                if index:config['trainer']['auxiliary_sex']={'enabled':True,'loss_weight':.1}
                (run/'config.yaml').write_text(yaml.safe_dump(config))
                rows=[{'image_path':str(path),'true_id':name,'pred_id':name if index else 'B'}
                      for name,path in zip('AB',paths)]
                summary={**metrics(rows,['A','B']),'split':'test','tta_mode':'mean',
                         'tta_angles':benchmark['reference_evaluation']['tta_angles'],
                         'evaluation_benchmark':{'sha256':digest}}
                if index:summary['auxiliary_sex']={'used_to_filter_id_predictions':False}
                (run/'eval/toy_metrics_summary.json').write_text(json.dumps(summary))
                with (run/'eval/toy_hard_examples.csv').open('w',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                    writer.writeheader();writer.writerows(reversed(rows))
            result=compare_runs(*runs)
            self.assertEqual(result['accuracy_delta'],.5)
            self.assertEqual(result['baseline_error_types']['cross_sex_errors'],1)
            with (runs[1]/'per_individual_comparison.csv').open() as stream:
                by_id={row['identity']:row for row in csv.DictReader(stream)}
            self.assertEqual(float(by_id['A']['recall_delta']),1)
            self.assertEqual(int(by_id['B']['baseline_false_positives']),1)

    def test_matched_comparison_rejects_changed_augmentation_or_seed(self):
        baseline={'name':'base','inference':{},'data':{'evaluation_subset':'a','evaluation_subset_sha256':'same','degrees':45},'trainer':{'seed':42}}
        sex=copy.deepcopy(baseline);sex['name']='sex';sex['data']['evaluation_subset']='b'
        sex['trainer']['auxiliary_sex']={'enabled':True,'loss_weight':.1}
        self.assertEqual(matched_settings(baseline,sex)['loss_weight'],.1)
        sex['trainer']['seed']=43
        with self.assertRaisesRegex(ValueError,'matched ablation'):matched_settings(baseline,sex)

    def test_unknown_and_same_sex_id_errors_are_counted_separately(self):
        rows=[{'true_id':'A','pred_id':'B'},{'true_id':'A','pred_id':'C'},
              {'true_id':'A','pred_id':'D'},{'true_id':'B','pred_id':'B'}]
        result=error_breakdown(rows,{'A':0,'B':0,'C':1,'D':UNKNOWN_SEX})
        self.assertEqual(result,{'same_sex_errors':1,'cross_sex_errors':1,'unknown_sex_errors':1})
        self.assertEqual(individual_metrics(rows,list('ABCD'))['B']['false_positives'],1)


if __name__=='__main__':
    unittest.main()
