"""Fail closed if the deployed model is stale, incomplete or not validated."""
import hashlib,json
from pathlib import Path

def check(root):
 root=Path(root); models=root/'models'
 labels=list(json.loads((root/'training/catalog_event_6.json').read_text()))
 m=json.loads((models/'model-manifest.json').read_text());r=json.loads((models/'training-report.json').read_text())
 def require(condition,message):
  if not condition:raise ValueError(message)
 require(m.get('profile')==r.get('profile')=='event6-v1','wrong profile')
 require(m.get('format')=='onnx-mobilenet-v3-small-v1' and m.get('input_size')==224,'model format')
 require(m.get('labels')==r.get('class_order')==labels,'wrong labels')
 require(r.get('trained_on')=='automatically collected and screened photos','not a release model')
 require(r.get('train_per_class')==dict.fromkeys(labels,100) and r.get('holdout_per_class')==dict.fromkeys(labels,20),'photo counts')
 require(r.get('train_images')==700 and r.get('validation_images')==140,'total photo counts')
 require(m.get('sha256')==hashlib.sha256((models/'object-model.onnx').read_bytes()).hexdigest(),'weights hash')
 require(m.get('report_sha256')==hashlib.sha256((models/'training-report.json').read_bytes()).hexdigest(),'report hash')
 require(m.get('validation_accuracy')==r.get('holdout_accuracy') and r['holdout_accuracy']>=.80,'validation accuracy')
 require(set(r['per_class_recall'])==set(labels) and all(v>=(.9 if k=='__background__' else .7) for k,v in r['per_class_recall'].items()),'class recall')
 require(m.get('min_score')==r.get('min_score')==0 and m.get('min_margin')==r.get('min_margin')==0,'decision rule')
 return m,r

if __name__=='__main__':
 check(Path(__file__).resolve().parent.parent);print('event6 model checks passed')
