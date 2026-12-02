"""Diagnose batch-size-dependent numerical changes without altering baseline."""
import json
from pathlib import Path
import torch,whisper
from local_whisper.decoder import Engine,CacheSession
import importlib.machinery,importlib.util,sys
# Preserve the stopped batched implementation as a reproducible diagnostic.
loader=importlib.machinery.SourceFileLoader("local_whisper._batched_diagnostic",
    str(Path(__file__).resolve().parents[1]/"results/branch_batched_source.py.txt"))
spec=importlib.util.spec_from_loader(loader.name,loader)
batched=importlib.util.module_from_spec(spec)
sys.modules[loader.name]=batched
loader.exec_module(batched)
BranchPolicy=batched.BranchPolicy
decode_alternatives=batched.decode_alternatives
torch.set_num_threads(4)
model=whisper.load_model("turbo",download_root="models",device="cuda").eval().half()
for m in model.modules():
    if isinstance(m,torch.nn.LayerNorm):m.float()
engine=Engine(model)
row=json.loads(Path("data/manifest.jsonl").read_text().splitlines()[0])
f,_,_=engine.encode(row["audio"])
trace=engine.greedy(f)
out=decode_alternatives(engine,f,BranchPolicy(trigger="probability"))
index=next((i for i,(a,b) in enumerate(zip(trace.tokens,out["tokens"])) if a!=b),None)
print("primary",trace.text)
print("batched",out["text"])
print("first difference",index)
if index is None:
    print("No batch-induced output difference observed in this run.")
    sys.exit(0)
print("baseline top",[(engine.tokenizer.decode([i]),p) for i,p in zip(trace.stats[index]["top_ids"],trace.stats[index]["top_probs"])][:3])
with torch.inference_mode():
    with CacheSession(model,f,trace.snapshots[index-1]) as session:
        session.select([0,0])
        raw=session.step(torch.tensor([[trace.tokens[index-1]]]*2,device=engine.device))
    history=torch.tensor([engine.initial+trace.tokens[:index]]*2,device=engine.device)
    probs=engine.filtered(raw,history).softmax(-1)
    values,ids=probs.topk(3)
    print("same-prefix batch2",[(engine.tokenizer.decode([i]),p) for i,p in zip(ids[0].tolist(),values[0].tolist())])
    print("logit maxabs",float((raw[0]-trace.logits[index][0]).abs().max()))
