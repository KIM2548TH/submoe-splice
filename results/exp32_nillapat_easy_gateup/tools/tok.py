# Same corpora, order, filters and 512-token chunks as experiments/26b_*.py
import numpy as np,sys
from datasets import load_dataset
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download
d=snapshot_download("Qwen/Qwen4-35B-A3B",allow_patterns=["tokenizer*","tokenizer-compat/*","config.json"])
t=AutoTokenizer.from_pretrained(d,subfolder="tokenizer-compat"); enc=lambda s:t.encode(s,add_special_tokens=False)
W="Salesforce/wikitext"; C="wikitext-2-raw-v1"
def save(n,ids): np.array(ids,dtype=np.int32).tofile(n+'.bin'); print(n,len(ids),ids[:5])
cal=enc("\n\n".join(x for x in load_dataset(W,C,split="validation")["text"] if len(x.strip())>30))
save('cal',cal[:8*512])
save('en',enc("\n\n".join(x for x in load_dataset(W,C,split="test")["text"] if len(x.strip())>20))[:48*512])
py=enc("\n\n".join(x["output"] for x in load_dataset("iamtarun/python_code_instructions_18k_alpaca",split="train").select(range(800)) if len(x["output"])>120)); save('py',py[:32*512])
p=[]
for r in load_dataset("wikimedia/wikipedia","20231101.th",split="train",streaming=True):
    if len(r["text"])>400: p.append(r["text"])
    if len(p)>=80: break
save('th',enc("\n\n".join(p))[:32*512])
