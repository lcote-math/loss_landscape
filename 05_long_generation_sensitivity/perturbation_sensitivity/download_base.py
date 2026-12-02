#!/usr/bin/env python3
"""Download the pinned official pretrained-only Qwen3-0.6B-Base snapshot."""
import concurrent.futures
import hashlib
import json
import time
import urllib.request
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
MODEL=WORK/'models/qwen3_06b_base'
REPO='Qwen/Qwen3-0.6B-Base'
REVISION='da87bfb608c14b7cf20ba1ce41287e8de496c0cd'
FILES=['model.safetensors','tokenizer.json','merges.txt','vocab.json','LICENSE',
       'config.json','README.md','tokenizer_config.json','generation_config.json']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(8*1024*1024):h.update(chunk)
    return h.hexdigest()


def get(name):
    path=MODEL/name
    url=f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}'
    t=time.monotonic()
    if not path.exists():
        partial=path.with_name(path.name+'.part')
        req=urllib.request.Request(url,headers={'User-Agent':'small-parameter-perturbation-study/1.0'})
        count=0;last=0
        with urllib.request.urlopen(req,timeout=120) as response,partial.open('wb') as f:
            expected=response.headers.get('Content-Length')
            while chunk:=response.read(4*1024*1024):
                f.write(chunk);count+=len(chunk)
                if count-last>256*1024*1024:
                    print(json.dumps({'event':'download_progress','file':name,'bytes':count,'seconds':time.monotonic()-t}),flush=True);last=count
        if expected is not None:assert count==int(expected)
        partial.replace(path)
    row={'repo':REPO,'revision':REVISION,'file':name,'path':str(path),
         'source_url':url,'bytes':path.stat().st_size,'sha256':sha(path)}
    print(json.dumps({'event':'downloaded_or_verified',**row,'seconds':time.monotonic()-t}),flush=True)
    return row


def main():
    MODEL.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        records=list(pool.map(get,FILES))
    manifest={'repo':REPO,'revision':REVISION,'directory':str(MODEL),
       'model_card_training_stage':'Pretraining',
       'source':'https://huggingface.co/Qwen/Qwen3-0.6B-Base',
       'downloaded_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
       'files':records}
    (HERE/'base_model_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'event':'complete','bytes':sum(x['bytes'] for x in records)}),flush=True)


if __name__=='__main__':main()
