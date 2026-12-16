"""Frozen native-26 BACH benign/invasive evaluation; no training or organ input."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from prepare_external_bach import MAPPING, atomic_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    import torch
    from PIL import Image
    from predict_image import load_runtime
    from evaluate_external_lunghist700 import targeted_metrics

    data = args.data_dir
    inventory = json.loads((data/'verified_inventory.json').read_text())
    cohort = json.loads((data/'cohort_contract.json').read_text())
    assert cohort['mapping'] == MAPPING
    assert len(inventory) == 200 and len({r['relative_path'] for r in inventory}) == 200
    assert {k:sum(r['leaf']==v for r in inventory) for k,v in MAPPING.items()} == {'Benign':100,'Invasive':100}
    for row in inventory:
        path = data/'images'/row['relative_path']
        assert row['leaf'] == MAPPING[Path(row['relative_path']).parts[0]]
        assert sha(path) == row['sha256'], path
        with Image.open(path) as image:
            image.load()
            assert image.size == (2048,1536)
    model, transform, classes, _, metadata = load_runtime(
        args.checkpoint, ROOT/'config/live_demo_resnet18_lastblock_v1.json', args.device)
    assert len(classes) == 26
    args.output_dir.mkdir(parents=True, exist_ok=True)
    identity = {'cohort_sha256':sha(data/'cohort_contract.json'),
                'inventory_sha256':sha(data/'verified_inventory.json'),
                'checkpoint_sha256':sha(args.checkpoint),
                'evaluator_sha256':sha(Path(__file__)),
                'predict_image_sha256':sha(ROOT/'src/predict_image.py'),
                'train_sha256':sha(ROOT/'src/train.py'),
                'classes':classes, 'preprocessing':cohort['preprocessing'],
                'image_count':200, 'class_counts':{'breast_benign':100,'breast_malignant':100},
                'does_not_train':True, 'does_not_supply_organ':True,
                'macro_average_scope':'Two supported ground-truth leaves; native prediction across all 26 outputs',
                'device':metadata['device']}
    lock = args.output_dir/'evaluation_contract.json'
    # Device may differ after a disconnect; the experiment itself may not.
    if lock.exists():
        previous=json.loads(lock.read_text())
        assert {k:v for k,v in previous.items() if k!='device'} == {k:v for k,v in identity.items() if k!='device'}, 'Changed evaluation contract'
    else: atomic_json(lock, identity)
    atomic_json(args.output_dir/'preflight.json', {**identity,'status':'bach_preflight_complete','inference_started':False})
    if args.preflight_only:
        print('PREFLIGHT PASSED: 200 images; 26 outputs; no inference.', flush=True)
        return
    completed=args.output_dir/'predictions.json'
    rows=json.loads(completed.read_text()) if completed.exists() else []
    assert len(rows)<=200
    for row, expected in zip(rows, inventory):
        assert row['relative_path']==expected['relative_path'] and row['true_leaf']==expected['leaf']
        assert len(row['probabilities'])==26
        assert classes[max(range(26), key=lambda i:row['probabilities'][i])]==row['predicted_leaf']
    with torch.inference_mode():
        for start in range(len(rows),200,16):
            batch=inventory[start:start+16]
            tensors=[]
            for entry in batch:
                with Image.open(data/'images'/entry['relative_path']) as image:
                    tensors.append(transform(image.convert('RGB')))
            probabilities=model(torch.stack(tensors).to(metadata['device'])).softmax(1)
            if not torch.isfinite(probabilities).all():
                raise ValueError('Non-finite model probabilities; no batch saved')
            probs=probabilities.cpu().tolist()
            for entry, probability in zip(batch,probs):
                index=max(range(26),key=lambda i:probability[i])
                rows.append({'relative_path':entry['relative_path'],'true_leaf':entry['leaf'],
                             'predicted_leaf':classes[index],'correct':classes[index]==entry['leaf'],
                             'confidence':probability[index],'probabilities':probability})
            atomic_json(completed,rows)
            print(f'CHECKPOINT {len(rows)}/200',flush=True)
    assert sha(args.checkpoint)==identity['checkpoint_sha256']
    metrics=targeted_metrics([r['true_leaf'] for r in rows],[r['predicted_leaf'] for r in rows],list(MAPPING.values()))
    with (args.output_dir/'predictions.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader()
        writer.writerows([{**r,'probabilities':json.dumps(r['probabilities'])} for r in rows])
    # Two truth rows and all 26 possible predicted columns; no restricted-organ scoring.
    matrix={truth:{pred:sum(r['true_leaf']==truth and r['predicted_leaf']==pred for r in rows)
                   for pred in classes} for truth in MAPPING.values()}
    report={'status':'resnet18_external_bach_v1_complete','native26':metrics,
            'outside_breast_predictions':sum(r['predicted_leaf'] not in MAPPING.values() for r in rows),
            'confusion_counts':matrix,'contract':identity,
            'limitations':['Only benign and invasive BACH labels included; not all breast conditions.',
                           'Same H&E modality does not establish identical acquisition or physical field of view.',
                           'No complete patient-ID linkage or source near-duplicate exclusion has been established.']}
    atomic_json(args.output_dir/'summary.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--preflight-only',action='store_true')
    run(parser.parse_args())
