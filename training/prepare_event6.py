"""Collect candidates and enforce exact, deduplicated event splits. CI only.
Automatic image search and semantic screening are not human label verification.
"""
from pathlib import Path
import argparse, hashlib, json, logging, random, shutil
from collections import Counter
import numpy as np
from PIL import Image, ImageOps
from collect_commons import collect, UA

HERE = Path(__file__).parent
CATALOG = json.loads((HERE/'catalog_event_6.json').read_text())
# Separate pen quotas ensure markers cannot be crowded out by ordinary pens.
GROUPS = {
 'pen_ballpoint': ('pen', 50, 10, ['ballpoint pen stationery', 'retractable ballpoint pen on desk', 'blue black ballpoint pens', 'capped ballpoint writing pen']),
 'pen_marker': ('pen', 50, 10, ['whiteboard dry erase marker pen', 'felt tip marker pen stationery', 'permanent marker pen', 'colored felt tip marker pen']),
 'a4paper': ('a4paper', 100, 20, ['blank white A4 paper sheet on desk', 'white printer copy paper sheets', 'single blank A4 sheet held in hand', 'stack of white A4 printing paper']),
 'traffic_cone': ('traffic_cone', 100, 20, ['school gymnasium orange plastic tall sports cone pointed top', 'physical education tall conical training cone gym floor', 'orange upright safety cone square base full cone', 'school PE red yellow blue tall plastic marker cone', 'football training tall pointed plastic cone full cone']),
 'cell phone': ('cell phone', 100, 20, ['smartphone on desk', 'smartphone front back held in hand', 'mobile phone smartphone real photo', 'smartphone black screen on table']),
 'bottle': ('bottle', 100, 20, ['reusable drinking water bottle school', 'plastic bottled drinking water', 'sports water bottle with cap', 'transparent reusable water bottle desk']),
 'mouse': ('mouse', 100, 20, ['wired computer mouse desk', 'wireless computer mouse', 'computer mouse top side view', 'optical computer mouse held in hand']),
 '__background__': ('__background__', 100, 20, ['empty school gymnasium floor', 'empty classroom desk', 'empty hands classroom', 'empty school wall floor', 'empty classroom table'])
}
EXTS={'.jpg','.jpeg','.png','.webp'}

def images(root):
 return [p for p in sorted(root.glob('*')) if p.is_file() and p.suffix.lower() in EXTS and p.stem.lower()!='contact_sheet']

def fingerprint(path):
 with Image.open(path) as im:
  im=ImageOps.exif_transpose(im).convert('RGB')
  if min(im.size)<160: raise ValueError('small image')
  digest=hashlib.sha256(im.resize((64,64),Image.Resampling.BILINEAR).tobytes()).hexdigest()
  a=np.asarray(im.convert('L').resize((9,8),Image.Resampling.BILINEAR))
  ph=int.from_bytes(np.packbits((a[:,1:]>a[:,:-1]).ravel()).tobytes(),'big')
  return digest,ph

class ConeScreen:
 """Training-only CLIP screening, never included in the web release."""
 def __init__(self):
  import torch
  from transformers import CLIPModel, CLIPProcessor
  torch.set_num_threads(3);self.torch=torch
  model='openai/clip-vit-base-patch32'
  self.model=CLIPModel.from_pretrained(model).eval()
  self.processor=CLIPProcessor.from_pretrained(model)
  self.prompts=[
   'a real photo of a tall upright pointed plastic traffic cone with a wide base on a gym floor or field',
   'a real photo of a full size tall orange red yellow or blue conical sports training cone with a pointed tip',
   'a flat low saucer disc marker or dome agility marker cone',
   'a flat triangular sign or road sign or a cone shaped diagram or illustration',
   'a bollard or cylindrical pole or square pyramid block or hurdle',
   'an ice cream cone or party hat or funnel or unrelated object',
   'a distant crowded scene without a clearly visible complete upright sports cone']
 def __call__(self, paths):
  out=[]
  for i in range(0,len(paths),16):
   batch=paths[i:i+16]; ims=[]; valid=[]
   for p in batch:
    try:
     with Image.open(p) as im: ims.append(ImageOps.exif_transpose(im).convert('RGB'));valid.append(p)
    except Exception: pass
   if not ims: continue
   inputs=self.processor(text=self.prompts,images=ims,return_tensors='pt',padding=True)
   with self.torch.inference_mode(): scores=self.model(**inputs).logits_per_image.softmax(dim=1)
   for p,s in zip(valid,scores):
    if int(s.argmax())<2 and float(s[:2].sum())>=.65:out.append(p)
  return out

def collect_group(name, queries, root):
 import requests
 from icrawler.builtin import BingImageCrawler
 dest=root/name;dest.mkdir(parents=True,exist_ok=True)
 session=requests.Session();session.headers['User-Agent']=UA
 # Targeted queries only. No generic "cone" or flat-disc search fallback.
 collect(name,queries,dest,250,session)
 for i,query in enumerate(queries):
  if len(images(dest))>=360:break
  tmp=root/f'_tmp_{name}_{i}';shutil.rmtree(tmp,ignore_errors=True);tmp.mkdir()
  try:
   crawler=BingImageCrawler(feeder_threads=1,parser_threads=2,downloader_threads=4,storage={'root_dir':str(tmp)},log_level=logging.ERROR)
   crawler.crawl(keyword=query+' real photograph',max_num=100)
   for p in images(tmp):
    digest=hashlib.sha256(p.read_bytes()).hexdigest()[:24]
    target=dest/f'bing_{digest}{p.suffix.lower()}'
    if not target.exists():shutil.copy2(p,target)
  except Exception as e:print(f'{name}: crawler warning {e}',flush=True)
  finally:shutil.rmtree(tmp,ignore_errors=True)
 print(f'{name}: {len(images(dest))} raw candidates',flush=True)

def prepare(root,train,holdout,cone_screen):
 rng=random.Random(42);seen=set();hashes=[];selected={};counts={}
 for name,(label,n,m,_) in GROUPS.items():
  candidates=images(root/name)
  if name=='traffic_cone':candidates=cone_screen(candidates)
  rng.shuffle(candidates);chosen=[]
  for p in candidates:
   try:digest,ph=fingerprint(p)
   except Exception:continue
   if digest in seen or any((ph^h).bit_count()<=3 for h in hashes):continue
   seen.add(digest);hashes.append(ph);chosen.append(p)
   if len(chosen)==n+m:break
  if len(chosen)!=n+m:raise RuntimeError(f'{name}: {len(chosen)} unique screened photos; need {n} train + {m} holdout. Existing deployment must remain unchanged.')
  selected[name]=chosen;counts[name]={'train':n,'holdout':m}
 for dest in (train,holdout):shutil.rmtree(dest,ignore_errors=True)
 for name,(label,n,m,_) in GROUPS.items():
  for dest,files in [(train,selected[name][:n]),(holdout,selected[name][n:])]:
   d=dest/label;d.mkdir(parents=True,exist_ok=True)
   for i,p in enumerate(files):
    with Image.open(p) as im:
     im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((640,640));im.save(d/f'{name}_{i:04d}.jpg',quality=92)
 for label in CATALOG:
  assert len(images(train/label))==100 and len(images(holdout/label))==20,label
 print(json.dumps(counts,ensure_ascii=False),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--candidates',type=Path,default=HERE/'candidates_event6');p.add_argument('--data',type=Path,default=HERE/'data');p.add_argument('--holdout',type=Path,default=HERE/'holdout');p.add_argument('--skip-collect',action='store_true');a=p.parse_args()
 if not a.skip_collect:
  for name,(_,_,_,queries) in GROUPS.items():collect_group(name,queries,a.candidates)
 prepare(a.candidates,a.data,a.holdout,ConeScreen())
