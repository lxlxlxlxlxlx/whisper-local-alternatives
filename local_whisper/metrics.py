"""Reference-based evaluation lives here, separate from decoding."""
from __future__ import annotations
import math,re
from functools import lru_cache
import numpy as np
import jiwer
from whisper.normalizers import EnglishTextNormalizer

normalizer=EnglishTextNormalizer()
@lru_cache(maxsize=20000)
def normalize(text):return normalizer(text).strip()

def errors(reference,hypothesis):
    ref,hyp=normalize(reference),normalize(hypothesis)
    out=jiwer.process_words(ref,hyp)
    return {"reference_words":len(ref.split()),"substitutions":out.substitutions,
            "deletions":out.deletions,"insertions":out.insertions,
            "errors":out.substitutions+out.deletions+out.insertions,"wer":out.wer}

def word_error_labels(reference,words,hypothesis=None):
    """Align full normalized text, then map tokens back to lexical units.

    Normalizing word by word changes numbers (twenty five -> 20 5 instead of
    25). A second alignment maps this expanded lexical stream onto the actual
    full normalized hypothesis. Merged spans conservatively share labels.
    """
    pieces=[normalize(w["text"]).split() for w in words]
    owner=[i for i,p in enumerate(pieces) for _ in p]
    expanded=" ".join(t for p in pieces for t in p)
    actual=normalize(hypothesis if hypothesis is not None else " ".join(w["text"] for w in words))
    mapping=[set() for _ in actual.split()]
    bridge=jiwer.process_words(expanded,actual)
    for chunk in bridge.alignments[0]:
        if chunk.type=="equal":
            for r,h in zip(range(chunk.ref_start_idx,chunk.ref_end_idx),range(chunk.hyp_start_idx,chunk.hyp_end_idx)):
                mapping[h].add(owner[r])
        else:
            source=set(owner[chunk.ref_start_idx:chunk.ref_end_idx])
            for h in range(chunk.hyp_start_idx,chunk.hyp_end_idx):mapping[h].update(source)
    aligned=jiwer.process_words(normalize(reference),actual)
    labels=[False]*len(words)
    for chunk in aligned.alignments[0]:
        if chunk.type in ("substitute","insert"):
            for h in range(chunk.hyp_start_idx,chunk.hyp_end_idx):
                for i in mapping[h]:labels[i]=True
    return labels,aligned.deletions

def low_runs(values,threshold=.6):
    runs=[];i=0
    while i<len(values):
        if values[i]>=threshold:i+=1;continue
        start=i
        while i<len(values) and values[i]<threshold:i+=1
        runs.append({"start":start,"end":i,"length":i-start})
    return runs

def recoveries(values,low=.6,high=.8,stable=2):
    out=[]
    for r in low_runs(values,low):
        # Distance is to the FIRST word of the sustained recovery pair,
        # counted from the last low-confidence word.
        last=r["end"]-1
        distance=None
        for i in range(last+1,len(values)-stable+1):
            if all(p>=high for p in values[i:i+stable]):
                distance=i-last;break
        out.append({**r,"distance":distance,"followup_words":len(values)-last-1,
                    "within3_evaluable":len(values)-last-1>=3+stable-1})
    return out

def convergence(baseline,continuation,window=8,match=2):
    a=normalize(baseline).split()[:window];b=normalize(continuation).split()[:window]
    matches=[]
    for i in range(max(0,len(a)-match+1)):
        for j in range(max(0,len(b)-match+1)):
            if a[i:i+match]==b[j:j+match]:
                matches.append((max(i,j),i,j))
    if not matches:return {"matched":False,"baseline_words":len(a),"branch_words":len(b)}
    _,i,j=min(matches)
    return {"matched":True,"baseline_offset":i,"branch_offset":j,
            "match_words":a[i:i+match],"baseline_words":len(a),"branch_words":len(b)}

def auc(labels,scores):
    """AUROC with tie handling, None when only one class is observed."""
    y=np.array(labels,dtype=bool);s=np.array(scores,dtype=float)
    if y.sum()==0 or (~y).sum()==0:return None
    order=np.argsort(s,kind="stable");ranks=np.zeros(len(s));i=0
    while i<len(s):
        j=i+1
        while j<len(s) and s[order[j]]==s[order[i]]:j+=1
        ranks[order[i:j]]=(i+1+j)/2;i=j
    return float((ranks[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum()))

def term_counts(reference,hypothesis,terms):
    # Whole normalized phrase occurrences; separate misses and false additions.
    ref=" "+normalize(reference)+" ";hyp=" "+normalize(hypothesis)+" "
    counts={"reference_terms":0,"matched_terms":0,"missed_terms":0,"false_terms":0}
    for term in terms:
        pattern=r"(?<!\w)"+re.escape(normalize(term))+r"(?!\w)"
        r=len(re.findall(pattern,ref));h=len(re.findall(pattern,hyp))
        counts["reference_terms"]+=r;counts["matched_terms"]+=min(r,h)
        counts["missed_terms"]+=max(0,r-h);counts["false_terms"]+=max(0,h-r)
    return counts
