"""Matched waveform corruptions; generated noise, real recorded speech."""
import hashlib,json
from pathlib import Path
import numpy as np,soundfile as sf
ROOT=Path(__file__).resolve().parents[1]
rows=[json.loads(s) for s in (ROOT/"data/manifest.jsonl").read_text().splitlines()]
chosen=[]
for corpus in sorted({r["corpus"] for r in rows}):
    pool=sorted([r for r in rows if r["corpus"]==corpus],
                key=lambda r:hashlib.sha256(("noise:"+r["id"]).encode()).hexdigest())
    chosen+=pool[:3]
out=[]
for row in chosen:
    x,sr=sf.read(ROOT/row["audio"],dtype="float32")
    rng=np.random.default_rng(int(hashlib.sha256(row["id"].encode()).hexdigest()[:8],16))
    noise=rng.standard_normal(len(x)).astype(np.float32)
    noise=noise/max(np.sqrt(np.mean(noise**2)),1e-9)*np.sqrt(np.mean(x**2))
    for condition,snr,localized in [("global10",10,False),("global0",0,False),("local0",0,True)]:
        n=noise*10**(-snr/20)
        if localized:
            mask=np.zeros(len(x),np.float32);middle=len(x)//2
            mask[max(0,middle-sr//2):min(len(x),middle+sr//2)]=1
            n=n*mask
        y=x+n
        y=y/max(1,float(abs(y).max())/.99)
        uid=row["id"]+"_"+condition
        path=ROOT/"data/audio"/(uid+".wav");sf.write(path,y,sr,subtype="FLOAT")
        out.append({**row,"id":uid,"parent_id":row["id"],"audio":str(path.relative_to(ROOT)),
                    "clean_corpus":row["corpus"],"corpus":row["corpus"]+"_"+condition,
                    "condition":condition,"perturbation":{"snr_db":snr,"rms_basis":"whole original clip",
                    "noise":"seeded white Gaussian","localized_seconds":1 if localized else None},
                    "audio_sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
(ROOT/"data/noise_manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in out))
print("prepared",len(out),"corrupted clips from",len(chosen),"recordings")
