"""Lean fixed-horizon branching: inline, no full trace or second pass."""
from __future__ import annotations
import torch
from .decoder import CacheSession,Timer

@torch.inference_mode()
def inline_decode(engine,features,threshold=.6,width=3,lookahead=4,budget=3):
    if width<2 or lookahead<1:raise ValueError("width >=2 and lookahead >=1 required")
    tok=engine.tokenizer
    history=torch.tensor([engine.initial],device=engine.device)
    output=[];events=[];rows=0;finished=False
    with Timer(engine.device) as timer, CacheSession(engine.model,features) as session:
        raw=session.step(history);rows+=1
        while len(output)<engine.max_tokens:
            lp=engine.filtered(raw,history).log_softmax(-1)
            best=int(lp.argmax(-1))
            if best==tok.eot:finished=True;break
            prob=float(lp[0,best].exp())
            remaining=engine.max_tokens-len(output)
            if prob<threshold and len(events)<budget and remaining>lookahead+1:
                # Top K initial alternatives; EOT is not an alternative word.
                values,ids=lp[0,:tok.eot].topk(width)
                branch_ids=ids[:,None]
                branch_scores=values.clone()
                session.select([0]*width)
                history=history.expand(width,-1).clone()
                history=torch.cat([history,branch_ids],1)
                alive=torch.ones(width,dtype=torch.bool,device=engine.device)
                for _ in range(lookahead):
                    raw_next=session.step(history[:,-1:]);rows+=width
                    lp_next=engine.filtered(raw_next,history).log_softmax(-1)
                    next_ids=lp_next.argmax(-1)
                    next_ids=torch.where(alive,next_ids,tok.eot)
                    branch_scores+=torch.where(alive,lp_next.gather(1,next_ids[:,None]).squeeze(1),0)
                    alive &= next_ids!=tok.eot
                    history=torch.cat([history,next_ids[:,None]],1)
                    branch_ids=torch.cat([branch_ids,next_ids[:,None]],1)
                    if not bool(alive.any()):break
                winner=int(branch_scores.argmax())
                paths=branch_ids.tolist()
                event={"token_offset":len(output),"trigger_probability":prob,"selected_rank":winner,
                       "scores":branch_scores.tolist(),"token_paths":paths,
                       "texts":[tok.decode([t for t in p if t<tok.eot]) for p in paths]}
                events.append(event)
                chosen=paths[winner]
                session.select([winner]);history=history[winner:winner+1]
                if tok.eot in chosen:
                    output+=chosen[:chosen.index(tok.eot)];finished=True;break
                output+=chosen
                # Cache contains the chosen path except its final token.
                raw=session.step(history[:,-1:]);rows+=1
            else:
                output.append(best)
                history=torch.cat([history,torch.tensor([[best]],device=engine.device)],1)
                raw=session.step(history[:,-1:]);rows+=1
    return {"tokens":output,"text":tok.decode(output).strip(),"events":events,
            "seconds":timer.seconds,"decoder_rows":rows,"truncated":not finished}
