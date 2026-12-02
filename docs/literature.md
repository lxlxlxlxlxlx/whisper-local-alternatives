# Research notes and primary sources

Reviewed 2026-11-05. These sources informed the experiments; their results are
not results on this checkpoint or sample unless explicitly stated.

## Architecture and implementation

The [official Turbo model card](https://huggingface.co/openai/whisper-large-v3-turbo)
describes a pruned, fine-tuned large-v3 with four decoder layers rather than 32.
The loaded checkpoint has 32 encoder layers, four decoder layers, width 1280,
20 attention heads, 128 mel bins, 1500 encoder positions, 448 text positions and
51,866 vocabulary entries. The model card gives approximately 809M parameters.
The [release discussion](https://github.com/openai/whisper/discussions/2363)
provides original release context. We did not assume Turbo is identical to
Distil-Whisper or that published speed ratios transfer to this machine.

The installed OpenAI implementation (20250625) exposes the components needed for
a research decoder in [decoding.py](https://github.com/openai/whisper/blob/main/whisper/decoding.py):
DecodingTask, logit filters, GreedyDecoder, BeamSearchDecoder and PyTorchInference.
Beam decoding reindexes cached states; final sequence ranking uses cumulative
scores and length handling. We use identical upstream filters and compare the
instrumented output against upstream greedy token-for-token.

[model.py](https://github.com/openai/whisper/blob/main/whisper/model.py) implements
a causal text decoder attending to the encoded audio. The whole supplied audio
window is already encoded. Later generated text provides a scoring constraint,
not newly acquired audio. Different token prefixes retain different self-attention
keys/values even after they emit matching suffix text. Cache sharing is safe for
the common prefix; discarding losers and retaining the winner is safe; treating
matching suffixes as identical states is not generally exact.

The [tokenizer implementation](https://github.com/openai/whisper/blob/main/whisper/tokenizer.py)
provides word-to-token grouping. Tokens are subword/byte units, so replacing an
isolated token is not the same as proposing a word. This project keeps token
offsets, extends multiple subwords to a lexical boundary, and excludes
punctuation from the confidence aggregation. It currently supports English
boundaries; multilingual segmentation needs a separate design.

## Relevant methods

| Source | What it contributes | Implication here |
|---|---|---|
| [Do et al., Using fine-tuning and Min Lookahead beam search to improve Whisper (2023)](https://arxiv.org/abs/2309.10299) | Filter-Ends and lookahead scoring; experiments on multiple pre-Turbo sizes and languages. | The most directly relevant predecessor. Its probability-weighted lookahead differs from our fixed predicted-suffix rescoring and short greedy rollouts. Its theoretical result is not a guarantee of WER improvement for Turbo. |
| [Adopting Whisper for Confidence Estimation (2025)](https://arxiv.org/abs/2502.13446) | C-Whisper adapts the decoder with a learned scalar confidence head and training labels. | Raw token softmax is not the only confidence signal. This approach adds training and evaluation requirements; it is not a free calibrated probability available from unmodified Turbo. |
| [Identifying and Calibrating Overconfidence in Noisy Speech Recognition (2025)](https://arxiv.org/abs/2509.07195) | Examines overconfident errors under added noise and post-hoc calibration. | Motivates measuring high-confidence mistakes and testing noise, rather than assuming low-confidence gating captures every error. |
| [Oneață et al., An evaluation of word-level confidence estimation for end-to-end ASR (2021)](https://arxiv.org/abs/2101.05525) | Studies uncertainty aggregation from autoregressive outputs to words. | Compare first-token, minimum, mean and geometric-mean scores; evaluate error detection rather than calling a heuristic calibrated. |
| [Zapotoczny et al., Lattice Generation in Attention-Based Speech Recognition Models (2019)](https://www.isca-archive.org/interspeech_2019/zapotoczny19_interspeech.html) | Enables hypothesis merging with an architecture designed to compare compatible states. | Convergence/recombination is a real research direction, but its architectural assumptions do not grant exact merging to an arbitrary Whisper transformer. |
| [Zhou et al., Robust Beam Search ... Without Length Bias (2020)](https://arxiv.org/abs/2005.09265) | Investigates length/stopping behavior in attention-based ASR beam search. | Candidate lengths and termination need explicit treatment. A shorter phrase's prefix probability is not a fair score for replacing a longer acoustic span. |
| [Wullach and Chazan, Don't Be So Sure! (2022/AAAI 2023)](https://arxiv.org/abs/2212.13378) | Confidence relaxation and intermediate-layer aggregation for SSL-based ASR. | Supports investigating distribution sharpness, but is not direct evidence for Turbo and is not implemented here. |
| [Sudo et al., Attention-Based Bias Phrase Boosted Beam Search (2024)](https://arxiv.org/abs/2401.10449) | Learned contextual biasing and phrase-aware search using editable phrase lists. | Domain vocabulary can address missing rare-term candidates; the published method involves training, not merely a drop-in glossary bonus. |
| [Bondarenko et al., Pisets (NAACL Industry 2025)](https://aclanthology.org/2025.naacl-industry.74/) | A speech pipeline with filtering and uncertainty analysis. | Error concentration can guide review, but findings on different corpora/models do not establish Turbo locality or recover deletions. |

## Existing implementations worth building on

- [OpenAI Whisper](https://github.com/openai/whisper): best starting point for
  inspecting exact cache/filter behavior. That is the backend used here.
- [whisper-timestamped](https://github.com/linto-ai/whisper-timestamped):
  word timestamps and confidence output, useful for an interface or confidence
  baseline. Timestamp alignment and word confidence do not themselves produce
  independently decoded word alternatives.
- [CTranslate2 Whisper](https://opennmt.net/CTranslate2/python/ctranslate2.models.Whisper.html):
  encoded features can be reused; generate exposes beam_size, num_hypotheses,
  return_scores and return_logits_vocab. The inspected public Python Whisper API
  does not expose a per-token callback or mutable KV-cache branching interface.
  Generator callbacks belong to a different API. An efficient local-search port
  would require backend changes or a separate decoding implementation.
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper): a practical optimized
  deployment backend, but ensure beam settings match when benchmarking. Its
  default beam width differs from simple greedy setups.
- [CAIMAN-ASR adaptive beam decoding](https://caiman-asr.myrtle.ai/training/beam_decoder.html):
  an existing example of confidence/score-based pruning to reduce search work.
  Its decoder is not a drop-in Whisper implementation.

## What this pilot adds, and what it does not

It provides actual Turbo measurements of sparse uncertainty, bounded textual
agreement, branch-conditioned distributions, candidate oracle coverage, selected
WER, short-phrase failure modes, and matched decoder latency. It does not establish
novelty for local/adaptive search, reproduce every cited paper, train a confidence
estimator, fine-tune Turbo, or benchmark CTranslate2 against this PyTorch backend.
