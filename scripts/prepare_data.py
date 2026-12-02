"""Download public data and select clips BEFORE decoding. No model outputs used."""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, io, json, re, shutil, subprocess, tarfile
import time, urllib.request
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "downloads"
AUDIO = DATA / "audio"
PRIMOCK_REV = "cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5"

def fetch(url, dst):
    dst = Path(dst)
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    for retry in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "WhisperLocalResearch/0.1"})
            with urllib.request.urlopen(req, timeout=90) as src, dst.with_suffix(dst.suffix+".part").open("wb") as out:
                shutil.copyfileobj(src, out)
            dst.with_suffix(dst.suffix+".part").replace(dst)
            return dst
        except Exception:
            if retry == 3: raise
            time.sleep(2**retry)

def get_json(url):
    return json.load(urllib.request.urlopen(url, timeout=60))

def rank(value):
    return hashlib.sha256(("20261105:" + value).encode()).hexdigest()

def clip(source, start, end, uid):
    dest = AUDIO / (uid + ".wav")
    if not dest.exists():
        subprocess.run(["ffmpeg","-nostdin","-v","error","-ss",str(start),
                        "-i",str(source),"-t",str(end-start),"-ar","16000",
                        "-ac","1","-c:a","pcm_s16le",str(dest)], check=True)
    info = sf.info(dest)
    return str(dest.relative_to(ROOT)), info.duration

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    return h.hexdigest()

def primock():
    tree=get_json(f"https://api.github.com/repos/babylonhealth/primock57/git/trees/{PRIMOCK_REV}?recursive=1")
    names=sorted({Path(x["path"]).stem.removesuffix("_doctor") for x in tree["tree"]
                  if x["path"].startswith("transcripts/") and x["path"].endswith("_doctor.TextGrid")}, key=rank)[:8]
    rows=[]
    for group_i, name in enumerate(names):
        for role in ["doctor","patient"]:
            stem=f"{name}_{role}"
            grid=fetch(f"https://raw.githubusercontent.com/babylonhealth/primock57/{PRIMOCK_REV}/transcripts/{stem}.TextGrid", RAW/(stem+".TextGrid"))
            intervals=re.findall(r'intervals \[\d+\]:\s*xmin = ([\d.]+)\s*xmax = ([\d.]+)\s*text = "((?:""|[^"])*)"',grid.read_text())
            eligible=[]
            for i,(start,end,text) in enumerate(intervals):
                text=text.replace('""','"').strip()
                start,end=float(start),float(end)
                if 4 <= end-start <= 25 and len(text.split())>=8 and "<" not in text:
                    eligible.append((i,start,end,text))
            chosen=sorted(eligible,key=lambda x:rank(stem+":"+str(x[0])))[:3]
            wav=fetch(f"https://media.githubusercontent.com/media/babylonhealth/primock57/{PRIMOCK_REV}/audio/{stem}.wav",RAW/(stem+".wav"))
            for i,start,end,text in chosen:
                uid=f"primock_{stem}_{i:03d}"
                path,duration=clip(wav,start,end,uid)
                rows.append(dict(id=uid,audio=path,duration=duration,reference=text,
                    corpus="primock",group=name,split="dev" if group_i<2 else "eval",
                    role=role,start=start,end=end,source_revision=PRIMOCK_REV,
                    source="https://github.com/babylonhealth/primock57",license="CC-BY-4.0"))
            print("prepared",stem,len(chosen),flush=True)
    return rows

def lessons():
    repo="litosway/MedicalLessons"
    rev="140ac00edad6abd0e3b67b3417032ce97ae54675"  # revision used in the recorded experiment
    tree=get_json(f"https://huggingface.co/api/datasets/{repo}/tree/{rev}/GT")
    files=sorted([x["path"] for x in tree if x["path"].endswith(".json")])
    rows=[]
    for n,path in enumerate(files):
        stem=Path(path).stem.removesuffix("_transcript")
        js=fetch(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}",RAW/(stem+".json"))
        segments=json.loads(js.read_text())
        if isinstance(segments,dict):segments=segments["segments"]
        eligible=[(i,s) for i,s in enumerate(segments) if 4<=s["end"]-s["start"]<=29 and len(s["text"].split())>=8]
        chosen=sorted(eligible,key=lambda x:rank(stem+":"+str(x[0])))[:4]
        wav=fetch(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/Medical_Audio/{stem}.wav",RAW/(stem+".wav"))
        for i,s in chosen:
            uid=f"lesson_{n}_{i:03d}"
            audio,duration=clip(wav,s["start"],s["end"],uid)
            rows.append(dict(id=uid,audio=audio,duration=duration,reference=s["text"].strip(),
                corpus="medical_lessons",group="lessons_single_presenter",recording=stem,
                split="dev" if n<2 else "eval",start=s["start"],end=s["end"],
                source_revision=rev,source=f"https://huggingface.co/datasets/{repo}",license="MIT (dataset card)"))
        print("prepared",stem,len(chosen),flush=True)
    return rows

def libri(subset):
    name=f"test-{subset}"
    url=f"https://www.openslr.org/resources/12/{name}.tar.gz"
    archive=fetch(url,RAW/(name+".tar.gz"))
    records={}
    with tarfile.open(archive,"r:gz") as tf:
        for member in tf:
            if member.isfile() and member.name.endswith(".trans.txt"):
                for line in tf.extractfile(member).read().decode().splitlines():
                    uid,text=line.split(" ",1)
                    records[uid]=text
    speakers=sorted({k.split("-")[0] for k in records},key=rank)[:12]
    chosen={}
    for si,speaker in enumerate(speakers):
        ids=sorted([k for k in records if k.split("-")[0]==speaker and len(records[k].split())>=8],key=rank)
        chosen[speaker]=[si,ids,0]
    rows=[]
    # Iterate the archive once, deterministically retain the first ranked two
    # eligible clips per speaker after inspecting durations.
    blobs={}
    with tarfile.open(archive,"r:gz") as tf:
        for member in tf:
            if member.isfile() and member.name.endswith(".flac"):
                uid=Path(member.name).stem
                if uid.split("-")[0] in chosen:
                    raw=tf.extractfile(member).read()
                    audio,sr=sf.read(io.BytesIO(raw),dtype="float32")
                    if 4<=len(audio)/sr<=25:blobs[uid]=(audio,sr)
    for speaker,(si,ids,_) in chosen.items():
        for uid in [k for k in ids if k in blobs][:2]:
            audio,sr=blobs[uid]
            outid=f"libri_{subset}_{uid}"
            target=AUDIO/(outid+".wav")
            sf.write(target,audio,sr)
            rows.append(dict(id=outid,audio=str(target.relative_to(ROOT)),duration=len(audio)/sr,
                reference=records[uid],corpus=f"libri_{subset}",group=f"libri_{speaker}",
                split="dev" if si<4 else "eval",source=url,license="CC-BY-4.0",
                archive_sha256=sha(archive)))
    print("prepared",name,len(rows),flush=True)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--corpora",nargs="+",default=["primock","lessons","clean","other"])
    args=p.parse_args()
    RAW.mkdir(parents=True,exist_ok=True);AUDIO.mkdir(parents=True,exist_ok=True)
    functions={"primock":primock,"lessons":lessons,"clean":lambda:libri("clean"),"other":lambda:libri("other")}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(functions[k]):k for k in args.corpora}
        for future in concurrent.futures.as_completed(futures):
            corpus=futures[future]
            rows=future.result()
            (DATA/(corpus+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
    rows=[]
    for corpus in args.corpora:
        rows += [json.loads(x) for x in (DATA/(corpus+".jsonl")).read_text().splitlines()]
    # Mix datasets for fairer timing under time-varying GPU load.
    rows.sort(key=lambda r:rank(r["id"]))
    for row in rows:row["audio_sha256"]=sha(ROOT/row["audio"])
    (DATA/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    print("TOTAL",len(rows),"seconds",sum(r["duration"] for r in rows),flush=True)

if __name__=="__main__":main()
