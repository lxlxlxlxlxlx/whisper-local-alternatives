"""Instrumented greedy decoding and bounded complete-word search.

Research backend: OpenAI Whisper 20250625. English word boundaries only.
No reference transcript is accepted by any generation/ranking API.
"""
from __future__ import annotations
from contextlib import AbstractContextManager
from dataclasses import dataclass
import math, re, time
import numpy as np
import torch
import whisper
from whisper.decoding import DecodingOptions, DecodingTask

def synchronize(device):
    if torch.device(device).type == "cuda": torch.cuda.synchronize(device)

class Timer:
    def __init__(self,device):self.device=device
    def __enter__(self):
        synchronize(self.device);self.start=time.perf_counter();return self
    def __exit__(self,*exc):
        synchronize(self.device);self.seconds=time.perf_counter()-self.start

class CacheSession(AbstractContextManager):
    """Only one session may be attached to a model at a time.

    Whisper hooks replace tensors on append, so shallow snapshot dictionaries
    remain immutable. Reindex ALL cached projections when changing batch size.
    """
    def __init__(self,model,features,cache=None):
        self.model=model;self.features=features;self.seed=cache
    def __enter__(self):
        self.cache,self.hooks=self.model.install_kv_cache_hooks(self.seed)
        return self
    def __exit__(self,*exc):
        for h in self.hooks:h.remove()
    def step(self,tokens):
        return self.model.decoder(tokens,self.features,kv_cache=self.cache)[:,-1,:].float()
    def select(self,indices):
        index=torch.tensor(indices,device=self.features.device)
        for module,value in list(self.cache.items()):
            self.cache[module]=value.index_select(0,index)
    def snapshot(self):
        return dict(self.cache)
    def restore(self, cache):
        """Swap a prefix snapshot without replacing the hooks' dictionary."""
        self.cache.clear()
        self.cache.update(cache)

@dataclass
class Trace:
    tokens:list[int]
    stats:list[dict]
    words:list[dict]
    snapshots:list[dict]
    logits:list[torch.Tensor]
    text:str
    seconds:float
    truncated:bool

def word_spans(tokenizer,tokens,stats=None):
    """Lexical units with exact token offsets; punctuation stays outside words."""
    texts,groups=tokenizer.split_to_word_tokens(list(tokens))
    result=[];offset=0
    for text,group in zip(texts,groups):
        start=offset;offset+=len(group)
        if not any(c.isalnum() for c in text):continue
        row={"text":text,"start":start,"end":offset,"token_count":len(group)}
        if stats is not None:
            selected=stats[start:offset]
            ps=[s["prob"] for s in selected]
            row.update(confidence=min(ps),geomean=math.exp(sum(math.log(max(p,1e-30)) for p in ps)/len(ps)),
                       first_prob=ps[0],mean_prob=sum(ps)/len(ps),
                       raw_min_prob=min(s["raw_prob"] for s in selected),
                       entropy=max(s["entropy"] for s in selected),
                       margin=min(s["margin"] for s in selected))
        result.append(row)
    assert offset==len(tokens)
    return result

def boundary_mask(tokenizer,vocab):
    """Whitespace, punctuation delimiters or EOT; apostrophe/hyphen continue words."""
    mask=torch.zeros(vocab,dtype=torch.bool)
    for token in range(tokenizer.eot):
        s=tokenizer.decode([token])
        mask[token]=bool(s) and (s[0].isspace() or s[0] in ".,!?;:")
    mask[tokenizer.eot]=True
    return mask

class Engine:
    def __init__(self,model,language="en",max_tokens=224):
        if language!="en":raise ValueError("Prototype supports English lexical boundaries only")
        self.model=model;self.device=model.device;self.max_tokens=max_tokens
        self.options=DecodingOptions(language=language,task="transcribe",temperature=0,
                                    without_timestamps=True,fp16=self.device.type=="cuda",
                                    sample_len=max_tokens)
        self.task=DecodingTask(model,self.options)
        self.tokenizer=self.task.tokenizer
        self.initial=list(self.task.initial_tokens)
        boundary=boundary_mask(self.tokenizer,model.dims.n_vocab)
        self.boundary_ids=set(boundary.nonzero().flatten().tolist())
        self.boundary=boundary.to(self.device)

    def filtered(self,raw,tokens):
        logits=raw.clone()
        for filt in self.task.logit_filters:filt.apply(logits,tokens)
        return logits

    @torch.inference_mode()
    def encode(self,path):
        audio=whisper.load_audio(str(path))
        if len(audio)==0 or len(audio)>30*16000:
            raise ValueError("Expected nonempty audio of at most 30 seconds; segment long recordings explicitly")
        mel=whisper.log_mel_spectrogram(whisper.pad_or_trim(audio),n_mels=self.model.dims.n_mels).to(self.device)
        mel=mel.half() if self.options.fp16 else mel.float()
        with Timer(self.device) as timer:features=self.model.encoder(mel[None])
        return features,timer.seconds,len(audio)/16000

    @torch.inference_mode()
    def official(self,features,beam=None):
        opts=DecodingOptions(**{**self.options.__dict__,"beam_size":beam})
        with Timer(self.device) as timer:
            out=whisper.decode(self.model,features,opts)[0]
        return {"text":out.text,"tokens":out.tokens,"seconds":timer.seconds,
                "avg_logprob":out.avg_logprob}

    @torch.inference_mode()
    def greedy(self,features,retain_cache=True):
        tokens=torch.tensor([self.initial],device=self.device)
        ids=[];stats=[];snapshots=[];saved_logits=[];ended=False
        with Timer(self.device) as timer, CacheSession(self.model,features) as session:
            raw=session.step(tokens)
            for _ in range(self.max_tokens):
                logits=self.filtered(raw,tokens)
                lp=logits.log_softmax(-1);probs=lp.exp()
                topv,topi=probs.topk(8,dim=-1)
                token=int(topi[0,0])
                if token==self.tokenizer.eot:
                    ended=True;break
                if retain_cache:
                    snapshots.append(session.snapshot());saved_logits.append(raw.detach())
                raw_prob=raw.softmax(-1)[0,token]
                entropy=-(torch.where(probs>0,probs*lp,0)).sum()
                stats.append({"token":token,"prob":float(topv[0,0]),"raw_prob":float(raw_prob),
                    "entropy":float(entropy),"margin":float(topv[0,0]-topv[0,1]),
                    "top_ids":topi[0].tolist(),"top_probs":topv[0].tolist()})
                ids.append(token)
                tokens=torch.cat([tokens,torch.tensor([[token]],device=self.device)],dim=1)
                if tokens.shape[-1]>=self.model.dims.n_text_ctx:break
                raw=session.step(tokens[:,-1:])
        return Trace(ids,stats,word_spans(self.tokenizer,ids,stats),snapshots,saved_logits,
                     self.tokenizer.decode(ids).strip(),timer.seconds,not ended)

    def _valid_candidate(self,ids,max_words):
        text=self.tokenizer.decode(ids)
        if "\ufffd" in text or not any(c.isalnum() for c in text):return False
        return len(text.split())==max_words

    @torch.inference_mode()
    def candidates(self,features,trace,word_index,width=4,max_steps=12,span_words=1,candidate_words=None):
        """Beam over subword continuations, ending with marginal boundary mass.

        Raw path probability upper-bounds completed-word probability, allowing
        safe stopping *within the pruned beam*. No guarantee of global top K.
        """
        if width<2 or max_steps<1 or span_words<1:
            raise ValueError("width >=2, max_steps >=1, span_words >=1 required")
        words=trace.words
        span_words=min(span_words,len(words)-word_index)
        candidate_words=span_words if candidate_words is None else candidate_words
        if candidate_words<1:raise ValueError("candidate_words must be positive")
        start=words[word_index]["start"]
        last=min(word_index+span_words-1,len(words)-1)
        end=words[last]["end"]
        prefix=self.initial+trace.tokens[:start]
        original=trace.tokens[start:end]
        require_space=self.tokenizer.decode(original).startswith(" ") and start>0
        active=[[]];path_scores=[0.0];completed={}
        forward_rows=0;steps=0
        raw=trace.logits[start]
        with Timer(self.device) as timer, CacheSession(self.model,features,trace.snapshots[start]) as session:
            for step in range(max_steps+1):
                batch=torch.tensor([prefix+p for p in active],device=self.device)
                lp=self.filtered(raw,batch).log_softmax(-1)
                endings=torch.logsumexp(lp[:,self.boundary],dim=-1).tolist()
                for i,path in enumerate(active):
                    if self._valid_candidate(path,candidate_words):
                        key=tuple(path);score=path_scores[i]+endings[i]
                        if key not in completed or completed[key]["generation_score"]<score:
                            completed[key]={"tokens":path.copy(),"generation_score":score,
                                            "text":self.tokenizer.decode(path)}
                if step==max_steps:break
                if len(completed)>=width:
                    cutoff=sorted((v["generation_score"] for v in completed.values()),reverse=True)[width-1]
                    if max(path_scores)<=cutoff:break
                # A broad per-parent token shortlist prevents space/punctuation
                # constraints from exhausting all candidates at a word boundary.
                values,indices=lp.topk(min(32,lp.shape[-1]),dim=-1)
                proposals=[]
                for i,path in enumerate(active):
                    for value,tid in zip(values[i].tolist(),indices[i].tolist()):
                        if tid>=self.tokenizer.eot or not math.isfinite(value):continue
                        piece=self.tokenizer.decode([tid])
                        if not path:
                            if require_space and not piece.startswith(" "):continue
                            if not any(c.isalnum() for c in piece) and "\ufffd" not in piece:continue
                        elif tid in self.boundary_ids and len(self.tokenizer.decode(path).split())>=candidate_words:
                            continue
                        candidate=path+[tid]
                        if len(self.tokenizer.decode(candidate).split())>candidate_words:continue
                        proposals.append((path_scores[i]+value,i,candidate,tid))
                proposals.sort(key=lambda p:p[0],reverse=True)
                proposals=proposals[:width]
                if not proposals:break
                session.select([p[1] for p in proposals])
                active=[p[2] for p in proposals];path_scores=[p[0] for p in proposals]
                new=torch.tensor([[p[3]] for p in proposals],device=self.device)
                raw=session.step(new);forward_rows+=len(proposals);steps+=1
        # Keep baseline unconditionally and at most width-1 alternatives.
        options=sorted(completed.values(),key=lambda x:x["generation_score"],reverse=True)
        selected=[{"tokens":original,"text":self.tokenizer.decode(original),"is_baseline":True}]
        seen={self.tokenizer.decode(original).strip().casefold()}
        for candidate in options:
            key=candidate["text"].strip().casefold()
            if key in seen:continue
            seen.add(key);candidate["is_baseline"]=False;selected.append(candidate)
            if len(selected)>=width:break
        return {"start":start,"end":end,"word_index":word_index,"span_words":span_words,
                "candidates":selected,"seconds":timer.seconds,
                "decoder_rows":forward_rows,"decoder_steps":steps,
                "candidate_search_capped":steps>=max_steps}

    @torch.inference_mode()
    def rescore(self,features,trace,region,horizons=(0,1,3),anchor_eot=False):
        """Joint candidate + common predicted suffix, using each branch's cache.

        Includes marginal probability of a lexical boundary so that zero-word
        lookahead does not reward unfinished subwords. Equal suffix text, not
        equal token count across candidates. All references stay outside here.
        """
        index=region["word_index"];span=region["span_words"]
        start,end=region["start"],region["end"]
        prefix=self.initial+trace.tokens[:start]
        suffixes={};terminal={}
        for h in horizons:
            last=min(index+span+h-1,len(trace.words)-1)
            bound=trace.words[last]["end"] if h else end
            terminal[h]=anchor_eot and h>=len(trace.words)-index-span
            suffixes[h]=(trace.tokens[end:]+[self.tokenizer.eot]) if terminal[h] else trace.tokens[end:bound]
        seqs=[c["tokens"]+suffixes[max(horizons)] for c in region["candidates"]]
        endpoints=[{h:len(c["tokens"])+len(suffixes[h]) for h in horizons} for c in region["candidates"]]
        batch_size=len(seqs)
        scores=torch.zeros(batch_size,device=self.device)
        results=[{} for _ in seqs];final_probs=[None for _ in seqs]
        history=torch.tensor([prefix]*batch_size,device=self.device)
        raw=trace.logits[start].expand(batch_size,-1)
        rows=0
        with Timer(self.device) as timer, CacheSession(self.model,features,trace.snapshots[start]) as session:
            session.select([0]*batch_size)
            for t in range(max(map(len,seqs))+1):
                lp=self.filtered(raw,history).log_softmax(-1)
                boundary_lp=torch.logsumexp(lp[:,self.boundary],dim=-1)
                for i in range(batch_size):
                    for h,pos in endpoints[i].items():
                        if t==pos:
                            results[i][str(h)]=float(scores[i]+(0 if terminal[h] else boundary_lp[i]))
                    if t==len(seqs[i]):final_probs[i]=lp[i].exp().detach()
                if t==max(map(len,seqs)):break
                targets=torch.tensor([s[t] if t<len(s) else self.tokenizer.eot for s in seqs],device=self.device)
                scores+=lp.gather(1,targets[:,None]).squeeze(1)
                history=torch.cat([history,targets[:,None]],1)
                raw=session.step(targets[:,None]);rows+=batch_size
        baseline=final_probs[0]
        convergence=[]
        for candidate,prob in zip(region["candidates"],final_probs):
            mixture=(baseline+prob)/2
            kl1=torch.where(baseline>0,baseline*(baseline.clamp_min(1e-30).log()-mixture.clamp_min(1e-30).log()),0).sum()
            kl2=torch.where(prob>0,prob*(prob.clamp_min(1e-30).log()-mixture.clamp_min(1e-30).log()),0).sum()
            convergence.append({"js_nats":float((kl1+kl2)/2),
                                "next_argmax_equal":bool(baseline.argmax()==prob.argmax())})
        for i,c in enumerate(region["candidates"]):
            c["scores"]=results[i];c["distribution_after_context"]=convergence[i]
        region.update(rescore_seconds=timer.seconds,rescore_rows=rows,eot_anchored=anchor_eot,
                      context_words_available=min(max(horizons),len(trace.words)-index-span),
                      context_high_confidence=all(w["confidence"]>=.8 for w in trace.words[index+span:index+span+max(horizons)]))
        return region

    @torch.inference_mode()
    def continuation(self,features,trace,region,candidate,max_tokens=12):
        """Diagnostic free continuation after committing a completed word.

        First successor is constrained to a lexical boundary; later tokens greedy.
        Returns truncated continuations, so failure to match is horizon-censored.
        """
        start=region["start"];prefix=self.initial+trace.tokens[:start]
        history=torch.tensor([prefix],device=self.device)
        raw=trace.logits[start]
        out=[]
        with CacheSession(self.model,features,trace.snapshots[start]) as session:
            for token in candidate["tokens"]:
                history=torch.cat([history,torch.tensor([[token]],device=self.device)],1)
                raw=session.step(history[:,-1:])
            for n in range(max_tokens):
                logits=self.filtered(raw,history)
                if n==0:logits[:,~self.boundary]=-torch.inf
                tid=int(logits.argmax(-1))
                if tid==self.tokenizer.eot:break
                out.append(tid)
                history=torch.cat([history,torch.tensor([[tid]],device=self.device)],1)
                raw=session.step(history[:,-1:])
        return {"text":self.tokenizer.decode(out),"tokens":out,"capped":len(out)==max_tokens}

def select_regions(words,threshold=.6,budget=3):
    """Lowest-confidence lexical words; no reference-derived selection."""
    return sorted(sorted([i for i,w in enumerate(words) if w["confidence"]<threshold],
                         key=lambda i:(words[i]["confidence"],i))[:budget])

def replace_regions(tokens,regions,horizon,margin=0.0):
    result=list(tokens);selections=[]
    for region in sorted(regions,key=lambda r:r["start"],reverse=True):
        cs=region["candidates"]
        best=max(range(len(cs)),key=lambda i:cs[i]["scores"][str(horizon)])
        gain=cs[best]["scores"][str(horizon)]-cs[0]["scores"][str(horizon)]
        if gain<=margin:best=0
        result[region["start"]:region["end"]]=cs[best]["tokens"]
        selections.append({"word_index":region["word_index"],"candidate":best,"gain":gain})
    return result,list(reversed(selections))
