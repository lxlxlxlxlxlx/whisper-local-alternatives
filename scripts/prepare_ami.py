"""Freeze an ASR-independent, short single-speaker AMI distant-mic pilot."""
from __future__ import annotations
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import struct
import time
import urllib.request
import wave
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
BASE = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"
MEETINGS = {group+suffix: split for group, split in
            {"ES2004":"dev", "IS1009":"dev", "ES2014":"eval", "TS3003":"eval"}.items()
            for suffix in "abcd"}
NITE = "{http://nite.sourceforge.net/}"
SEED = "ami-sdm-pilot-v1-20261105"


def fetch_range(url, start, end):
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=30) as f:
                if f.status != 206 or not f.headers["Content-Range"].startswith(f"bytes {start}-{end}/"):
                    raise ValueError("Server did not honor the audio range")
                payload = f.read()
                if len(payload) != end-start+1:
                    raise ValueError("Incomplete audio range")
                return payload
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1)


def audio_header(url):
    data = fetch_range(url, 0, 4095)
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    offset, fmt = 12, None
    while offset+8 <= len(data):
        chunk, size = struct.unpack_from("<4sI", data, offset)
        if chunk == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", data, offset+8)
        if chunk == b"data":
            assert fmt is not None and fmt[0:3] == (1,1,16000) and fmt[4:] == (2,16)
            return offset+8, size//2
        offset += 8+size+(size%2)
    raise ValueError("WAV header not found")


def select(z, meeting):
    files = sorted(n for n in z.namelist() if n.startswith(f"words/{meeting}.") and n.endswith(".xml"))
    all_words, speakers = [], {}
    for filename in files:
        speaker = filename.split(".")[-3]
        elems = list(ET.fromstring(z.read(filename)))
        speakers[speaker] = elems
        for elem in elems:
            if elem.tag == "w" and elem.get("punc") != "true" and elem.text:
                all_words.append({"speaker": speaker, "start":float(elem.get("starttime")),
                                  "end":float(elem.get("endtime")), "id":elem.get(NITE+"id")})
    candidates, excluded = [], collections.Counter()
    for speaker, elems in speakers.items():
        ids = {el.get(NITE+"id"): i for i, el in enumerate(elems)}
        segs = ET.fromstring(z.read(f"segments/{meeting}.{speaker}.segments.xml"))
        for seg in segs:
            href = seg.find(NITE+"child").get("href")
            refs = re.findall(r"id\(([^)]+)\)", href)
            selected = elems[ids[refs[0]]:ids[refs[-1]]+1]
            words = [w for w in selected if w.tag == "w" and w.get("punc") != "true" and w.text]
            if len(words) < 6:
                excluded["fewer_than_6_words"] += 1; continue
            if any(w.get("trunc") == "true" or w.tag in ("gap", "disfmarker") or
                   (w.text and "UNINTELLIGIBLE" in w.text.upper()) for w in selected):
                excluded["incomplete_reference"] += 1; continue
            start = min(float(w.get("starttime")) for w in words)
            end = max(float(w.get("endtime")) for w in words)
            if not 4 <= end-start <= 20:
                excluded["duration_outside_4_20s"] += 1; continue
            own_ids = {w.get(NITE+"id") for w in words}
            other = [w for w in all_words if w["id"] not in own_ids]
            if any(w["start"] < end and w["end"] > start for w in other):
                excluded["overlapping_reference_speech"] += 1; continue
            before = max([w["end"] for w in other if w["end"] <= start]+[0])
            after = min([w["start"] for w in other if w["start"] >= end]+[end+1])
            start = max(0, start-.15, (before+start)/2)
            end = min(end+.15, (after+end)/2)
            ref = " ".join(w.text for w in selected if w.tag == "w" and w.text)
            ref = re.sub(r"\s+([.,!?;:])", r"\1", ref)
            identifier = f"ami_{meeting}_{speaker}_{seg.get(NITE+'id').rsplit('.',1)[-1]}"
            candidates.append({"id":identifier, "meeting":meeting, "speaker":speaker,
                "split":MEETINGS[meeting], "corpus":"ami_sdm", "reference":ref,
                "source_start":start, "source_end":end, "duration":end-start,
                "segment_id":seg.get(NITE+"id"), "source_url":f"{BASE}/{meeting}/audio/{meeting}.Array1-01.wav",
                "audio":f"data/audio/ami/{identifier}.wav"})
    candidates.sort(key=lambda r: hashlib.sha256((SEED+r["id"]).encode()).digest())
    chosen = []
    for row in candidates:
        if any(row["source_start"] < r["source_end"] and r["source_start"] < row["source_end"] for r in chosen):
            continue
        chosen.append(row)
        if len(chosen) == 6:
            break
    return chosen, {"eligible_segments":len(candidates), "selected":len(chosen), "excluded":dict(excluded)}


def main():
    manifest = ROOT/"data/ami_v2_manifest.jsonl"
    if manifest.exists():
        raise FileExistsError(manifest)
    cache = ROOT/"data/cache/ami"
    cache.mkdir(parents=True, exist_ok=True)
    annotations = cache/"ami_public_manual_1.6.2.zip"
    if not annotations.exists():
        urllib.request.urlretrieve(ANNOTATIONS, annotations)
    records, counts = [], {}
    with zipfile.ZipFile(annotations) as z:
        for meeting in MEETINGS:
            rows, info = select(z, meeting)
            records += rows
            counts[meeting] = info
    metadata = {"selection_seed":SEED, "meetings":MEETINGS, "counts":counts,
        "annotation_url":ANNOTATIONS, "annotation_sha256":hashlib.sha256(annotations.read_bytes()).hexdigest(),
        "licence":"CC BY 4.0", "source_homepage":"https://groups.inf.ed.ac.uk/ami/corpus/",
        "selection":"At most 6 hash-ranked segments per predefined meeting (16 meetings in four speaker groups). Expanded before any ASR decoding because the initial four-meeting sample yielded only 33 eligible segments. 4-20s of annotated words, >=6 words, no word-level overlap or truncated/unintelligible reference. Up to 150ms padding bounded by surrounding words. Selection uses no model outputs. Own meeting-held-out exploratory split; not the full official AMI benchmark."}
    # Freeze all selected IDs, references, and splits before decoding or fetching clips.
    (ROOT/"data/ami_v2_selection.json").write_text(json.dumps({**metadata,"records":records},indent=2)+"\n")
    print(json.dumps(counts), flush=True)
    (ROOT/"data/audio/ami").mkdir(parents=True, exist_ok=True)
    for meeting in MEETINGS:
        rows = [r for r in records if r["meeting"] == meeting]
        if not rows:
            continue
        offset, frames = audio_header(rows[0]["source_url"])
        def fetch_clip(row):
            start, end = round(row["source_start"]*16000), round(row["source_end"]*16000)
            if not 0 <= start < end <= frames:
                raise ValueError("Audio timestamps exceed source WAV")
            dest = ROOT/row["audio"]
            if not dest.exists():
                pcm = fetch_range(row["source_url"], offset+2*start, offset+2*end-1)
                with wave.open(str(dest), "wb") as f:
                    f.setparams((1,2,16000,0,"NONE","not compressed")); f.writeframes(pcm)
            with wave.open(str(dest), "rb") as f:
                assert f.getnframes() == end-start and f.getframerate() == 16000
            row["audio_sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
            row["duration"] = (end-start)/16000
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(fetch_clip, rows))
        print(f"downloaded {meeting}: {len(rows)} clips", flush=True)
    manifest.write_text("".join(json.dumps(row)+"\n" for row in records))
    metadata.update(manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    clips=len(records), seconds=sum(r["duration"] for r in records))
    (ROOT/"data/ami_v2_manifest.meta.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps({"clips":metadata["clips"],"seconds":metadata["seconds"]}), flush=True)


if __name__ == "__main__":
    main()