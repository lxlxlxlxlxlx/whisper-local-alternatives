# Data provenance and limits

All audio was downloaded from public sources and processed locally. No private
patient data or paid inference was used.

## Main sample

| Corpus | Clips | Reference words | Selection |
|---|---:|---:|---|
| PriMock57 | 48 | 1,031 | Eight hash-ranked consultations; three eligible utterances from each doctor/patient channel |
| MedicalLessons | 24 | 1,196 | Four hash-ranked eligible segments from each of six lesson recordings |
| LibriSpeech test-clean | 24 | 606 | Twelve hash-ranked speakers, two eligible utterances each |
| LibriSpeech test-other | 24 | 561 | Twelve hash-ranked speakers, two eligible utterances each |
| Total | 120 | 3,394 | 1,258.62 seconds / 20.98 minutes |

Selection uses SHA-256 of a fixed seed and example identity, before decoding.
Manifest rows include source URL/revision, clip offsets, duration, grouping,
split, reference and audio SHA-256.

[PriMock57](https://github.com/babylonhealth/primock57) is a dataset of simulated
primary-care consultations, not authentic patient encounters. License CC BY 4.0.
Original paper: [PriMock57: A Dataset Of Primary Care Mock Consultations](https://arxiv.org/abs/2204.00333).
Revision cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5. Utterances containing uncertain or
unintelligible annotation tags were excluded. Duration 4–25 seconds, at least
eight whitespace-separated reference words. This selects clearer speech and
underrepresents ambiguous/difficult clinical audio.

[MedicalLessons](https://huggingface.co/datasets/litosway/MedicalLessons) revision
140ac00edad6abd0e3b67b3417032ce97ae54675. Dataset card lists MIT and says its
transcripts were manually verified. This is educational medical terminology,
not conversational clinical care. All six recordings share one presenter;
we treat them as ONE statistical cluster. Eligible segments: 4–29 seconds and
at least eight words. Some supplied segments end mid-sentence or have loose
boundaries. Their references are not independently adjudicated in this study.

[LibriSpeech](https://www.openslr.org/12) test-clean and test-other, CC BY 4.0.
Archives and checksums are recorded; clips retain speaker IDs. Eligible duration
4–25 seconds and at least eight words. This is read English speech. It is not
a sample of accents, hospitals, drug dictation or noisy clinical environments.

Audio was converted to mono 16 kHz PCM WAV. The original recording files remain
under data/downloads, selected clips under data/audio.

## Splits and statistical units

A fixed dev/eval assignment leaves 36 dev clips and 84 eval clips (2,276 words).
For PriMock, assignment is consultation-based. LibriSpeech uses speaker groups.
MedicalLessons uses recording-based assignment but the SAME presenter remains
on both sides, so it is not speaker-held-out.

The first two smoke-test clips were development clips. Initial thresholds and
budgets were not tuned to evaluation WER. The inline and phrase algorithms were
designed after inspecting the pilot; even their evaluation-slice results remain
exploratory and are not an independent validation of the revised methods.

Main WER-difference intervals use 2,000 resamples of 33 source clusters:
24 LibriSpeech speakers, eight consultations and one lesson presenter.
Clinicians may recur across PriMock consultations, so consultation clusters are
not guaranteed independent speakers. The medical-lesson-only interval is
undefined with one speaker; analysis emits null, not a misleading zero-width CI.

## Noise conditions

Twelve source clips, three per corpus, were selected using a separate fixed hash.
For each: whole-clip Gaussian noise at 10 dB and 0 dB SNR, plus a one-second
central burst at 0 dB relative to whole-clip RMS. The last condition does NOT
claim 0 dB SNR within the burst's local speech interval. Noise is seeded per
source clip, and peak normalization avoids clipping.

These are 36 perturbations of 12 originals, not 36 independent speakers. The
source waveforms are real speech; the corruption is synthetic white noise,
not realistic hospital noise. Report per-condition paired results.

## Text and medical evaluation

WER uses Whisper's EnglishTextNormalizer on complete reference/hypothesis
strings, with corpus sums of substitutions + deletions + insertions divided by
reference words. Spelling variants and reference imperfections still matter.
For example, the supplied PriMock reference has "Paracetemol"; the hypothesis
"paracetamol" is a medically sensible spelling but still affects strict WER.

The frozen broad glossary data/medical_terms.txt was written before evaluating
results and is used ONLY for evaluation. It contains 20 occurrences in this
sample, all recognized by greedy. It therefore cannot demonstrate a gain.

After reading references, we created two explicit post-hoc audit lists:
clinical_audit_terms.txt (100 occurrences) and affix_audit_terms.txt (56).
They are never inference inputs. These are descriptive diagnostics, not an
independent medical benchmark. Counts compare normalized phrase occurrences per
clip; repeated occurrences are matched by count, not temporal location. Related
terms may overlap. Recall and false additions should be read with those limits.

Observed medical improvements are too sparse to support a population claim.
A stronger follow-up needs an independently annotated medical-term set, more
speakers, rare drugs/diseases, negations/doses and natural noise.
