import argparse, json, os, sys
from pathlib import Path
from run import run
from src.io_utils import read_jsonl,write_jsonl
from src.llm import ChatModel
os.environ.update(SCIAUDIT_BASE_URL='http://127.0.0.1:18080/v1',SCIAUDIT_MODEL='qwen2.5-3b-instruct',SCIAUDIT_JSON_SCHEMA='1',SCIAUDIT_TEMPERATURE='0')
model=ChatModel()
areas=[('baseline','data/submission/inputs.jsonl','baseline'),('agent','data/submission/inputs.jsonl','agent'),('agent','data/robustness/inputs.jsonl','robustness')]
for method,inputfile,name in areas:
 direct=Path('outputs/experiment')/name
 direct.mkdir(parents=True,exist_ok=True)
 rows=read_jsonl(inputfile)
 for row in rows:
  prefix=direct/row['instance_id']
  out=Path(str(prefix)+'.prediction.jsonl')
  if out.exists(): continue
  source=Path(str(prefix)+'.input.jsonl'); write_jsonl(source,[row]); error=None
  for attempt in range(1,4):
   log=Path(str(prefix)+f'.attempt{attempt}.log.jsonl')
   if log.exists(): continue
   cfg=argparse.Namespace(method=method,input=source,output=out,log=log,top_k=20,context_chars=4500,no_self_check=False)
   try:
    run(cfg,model); break
   except Exception as exc:
    error=str(exc); print(f'{name} {row["instance_id"]}: attempt {attempt}: {error}',flush=True)
  if not out.exists(): print(f'{name} {row["instance_id"]}: failed: {error}',flush=True)
  else: print(f'{name} {row["instance_id"]}: ok',flush=True)
