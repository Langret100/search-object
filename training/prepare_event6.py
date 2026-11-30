"""Collect candidates and enforce exact, deduplicated event splits. CI only.
Automatic image search and semantic screening are not human label verification.
"""
from pathlib import Path
import argparse, hashlib, json, logging, random, shutil, time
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
EXTRA_QUERIES = {
 'pen_ballpoint': ['single ballpoint pen on white paper','ballpoint pen held in hand writing','black ink ballpoint pen close up','blue biro pen school desk'],
 'pen_marker': ['single dry erase marker on desk','whiteboard marker held in hand','felt tip marker uncapped on paper','school colored marker pen close up'],
 'a4paper': ['single blank white sheet of A4 paper on wooden table','blank A4 paper held upright by hand','white photocopy paper sheet on dark desk','white printer paper lying flat on table photograph','blank white paper sheet classroom desk','A4 size copy paper sheet portrait landscape photo','plain white office paper in hand','blank A4 paper sheet overhead on colored surface','白い A4 用紙 机 写真','A4 흰 종이 한 장 책상 사진','blank white A4 sheet on blue background','white copier paper single sheet on floor'],
 'traffic_cone': ['tall pointed orange PE cone indoor gymnasium floor','full height conical plastic school sports cone wide base','tall red pointed training cone gym hall','upright yellow conical traffic cone on sports court'],
 'cell phone': ['single smartphone front view black screen desk','smartphone back view camera on table','mobile phone held vertically hand school','smartphone sideways on wooden desk'],
 'bottle': ['school reusable water bottle on desk','single clear plastic drinking bottle with cap','sports water flask held in hand','colored reusable drinking bottle on table'],
 'mouse': ['single wired optical computer mouse close up','wireless computer mouse on wooden desk','computer mouse held in hand top view','black white computer mouse side view'],
 '__background__': ['empty indoor school sports hall floor close up','empty classroom wooden desk surface','empty gym floor court markings','empty classroom white wall','empty school table overhead','open empty hand palm classroom','empty school hallway floor','empty desk surface against wall','empty gym mat floor photograph']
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

def normalized_copy(p,dest):
 # Strip metadata and cap cache size. The bytes used for deduplication are also
 # the bytes copied to the training and holdout directories (no re-encoding).
 import io
 with Image.open(p) as im:
  im=ImageOps.exif_transpose(im).convert('RGB')
  if min(im.size)<160: return
  im.thumbnail((640,640))
  buf=io.BytesIO();im.save(buf,'JPEG',quality=90,optimize=True)
  data=buf.getvalue()
 target=dest/(hashlib.sha256(data).hexdigest()+'.jpg')
 if not target.exists():target.write_bytes(data)
 return target

def select_group(name,root,cone_screen,seen,hashes,limit,screen_cache):
 # Previously screened cone photos do not need to be re-evaluated after every query.
 paths=images(root/name)
 if name=='traffic_cone':
  pending=[p for p in paths if p not in screen_cache]
  if pending:
   accepted=set(cone_screen(pending))
   screen_cache.update({p:p in accepted for p in pending})
  paths=[p for p in paths if screen_cache[p]]
 local_seen=set(seen);local_hashes=list(hashes);chosen=[]
 # Fixed selection ordering for the same cache; do not select on validation accuracy.
 random.Random(42).shuffle(paths)
 for p in paths:
  try:digest,ph=fingerprint(p)
  except Exception:continue
  if digest in local_seen or any((ph^h).bit_count()<=3 for h in local_hashes):continue
  local_seen.add(digest);local_hashes.append(ph);chosen.append(p)
  if len(chosen)==limit:break
 return chosen

def collect_group(name,queries,root,session,select,need):
 from icrawler.builtin import BingImageCrawler
 dest=root/name;dest.mkdir(parents=True,exist_ok=True)
 def count():return len(select())
 if count()>=need:
  print(f'{name}: cache already sufficient; skip network',flush=True);return
 # Use a small Commons batch, and stop using Commons for this run on rate limit.
 if not getattr(session,'commons_blocked',False):
  tmp=root/f'_tmp_commons_{name}';shutil.rmtree(tmp,ignore_errors=True);tmp.mkdir()
  try:
   collect(name,queries,tmp,35,session)
   renamed={}
   for f in images(tmp):
    try:
     target=normalized_copy(f,dest)
     if target:renamed[f.name]=target.name
    except Exception:pass
   if (tmp/'ATTRIBUTIONS.jsonl').is_file():
    with (dest/'ATTRIBUTIONS.jsonl').open('a') as out:
     for line in (tmp/'ATTRIBUTIONS.jsonl').read_text().splitlines():
      record=json.loads(line)
      if record.get('file') in renamed:
       record['file']=renamed[record['file']];out.write(json.dumps(record,ensure_ascii=False)+'\n')
  finally:shutil.rmtree(tmp,ignore_errors=True)
 if count()>=need:return
 # Do not stop at a raw file count. Query until the distinct screened quota
 # is reached, or until the bounded list of distinct search terms is exhausted.
 progress=dest/'collection_round.txt'
 try:round_no=int(progress.read_text())
 except (ValueError,OSError):round_no=0
 terms=list(dict.fromkeys(queries+EXTRA_QUERIES.get(name,[])))
 modifiers=['',' close up',' indoor natural lighting',' different angles']
 modifier=modifiers[round_no%len(modifiers)]
 for i,query in enumerate(terms):
  have=count()
  if have>=need:break
  tmp=root/f'_tmp_{name}_{i}';shutil.rmtree(tmp,ignore_errors=True);tmp.mkdir()
  try:
   crawler=BingImageCrawler(feeder_threads=1,parser_threads=1,downloader_threads=2,storage={'root_dir':str(tmp)},log_level=logging.ERROR)
   crawler.crawl(keyword=query+modifier+' real photograph',max_num=min(100,max(40,(need-have)*3)))
   for f in images(tmp):
    try:normalized_copy(f,dest)
    except Exception:pass
  except Exception as e:print(f'{name}: crawler warning {e}',flush=True)
  finally:shutil.rmtree(tmp,ignore_errors=True)
  print(f'{name}: {count()}/{need} unique usable after query {i+1}',flush=True)
  time.sleep(1)
 progress.write_text(str(round_no+1))

def prepare(root,train,holdout,cone_screen,collect_missing=False):
 import requests
 session=requests.Session();session.headers['User-Agent']=UA
 seen=set();hashes=[];selected={};counts={};shortages={};screen_cache={}
 for name,(label,n,m,queries) in GROUPS.items():
  def select():return select_group(name,root,cone_screen,seen,hashes,n+m,screen_cache)
  if collect_missing:collect_group(name,queries,root,session,select,n+m)
  chosen=select()
  if len(chosen)!=n+m:shortages[name]={'available':len(chosen),'required':n+m}
  for p in chosen:
   digest,ph=fingerprint(p);seen.add(digest);hashes.append(ph)
  selected[name]=chosen;counts[name]={'available':len(chosen),'required':n+m}
  print(f'{name}: {len(chosen)}/{n+m} unique screened photos',flush=True)
 session.close()
 print(json.dumps(counts,ensure_ascii=False),flush=True)
 if shortages:raise RuntimeError(f'Insufficient unique photos: {json.dumps(shortages)}. Candidates saved for next run; no deployment.')
 for dest in (train,holdout):shutil.rmtree(dest,ignore_errors=True)
 for name,(label,n,m,_) in GROUPS.items():
  for dest,files in [(train,selected[name][:n]),(holdout,selected[name][n:])]:
   d=dest/label;d.mkdir(parents=True,exist_ok=True)
   for i,p in enumerate(files):shutil.copy2(p,d/f'{name}_{i:04d}{p.suffix.lower()}')
 for label in CATALOG:
  assert len(images(train/label))==100 and len(images(holdout/label))==20,label
 print('Prepared 700 training and 140 independent holdout photos.',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--candidates',type=Path,default=HERE/'candidates_event6');p.add_argument('--data',type=Path,default=HERE/'data');p.add_argument('--holdout',type=Path,default=HERE/'holdout');p.add_argument('--skip-collect',action='store_true');a=p.parse_args()
 prepare(a.candidates,a.data,a.holdout,ConeScreen(),collect_missing=not a.skip_collect)
