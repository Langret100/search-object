"""Package only a validated event6 model, excluding training photos and tools."""
import zipfile
from pathlib import Path
from check_event6 import check
root=Path(__file__).resolve().parent.parent
check(root)
models=root/'models';runtime=root/'vendor/ort'
if not ((runtime/'ort.min.js').is_file() and list(runtime.glob('*.wasm')) and list(runtime.glob('*.mjs'))):raise RuntimeError('local runtime incomplete')
out=root/'AI_Object_Detective_event6.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
 html=(root/'index.html').read_text().replace('<script src="js/vendor-loader.js','<script>window.DETECTIVE_LOCAL_ONLY=true;</script><script src="js/vendor-loader.js',1)
 if 'DETECTIVE_LOCAL_ONLY=true' not in html:raise RuntimeError('local mode not enabled')
 z.writestr('index.html',html)
 for name in ('style.css','atlas.json'):z.write(root/name,name)
 for folder in ('assets','js','vendor/ort'):
  for file in (root/folder).rglob('*'):
   if file.is_file() and file.suffix!='.txt':z.write(file,file.relative_to(root))
 for name in ('object-model.onnx','model-manifest.json','training-report.json'):z.write(models/name,'models/'+name)
print(out)
