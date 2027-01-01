# Fine-tuning Parakeet on a CPU

These scripts fine-tune NVIDIA's Parakeet TDT 0.6B v2, the app's English model, on English talks and meetings, on an ordinary 4-core, 16 GB machine with no GPU. They then export the result in the sherpa-onnx int8 format the app reads. They are not part of the app and nothing in it imports them.

## Data

| Use | Data | Licence |
| --- | --- | --- |
| Training, videos | [People's Speech](https://huggingface.co/datasets/MLCommons/peoples_speech) `clean`, train split: 4,670 clips of 1–20 s, each from a different recording | CC BY 4.0 |
| Training, meetings | [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) headset mix and far-field array, 30 + 8 training meetings, cut at pauses into 1–20 s clips from the NXT word annotations | CC BY 4.0 |
| Choosing | People's Speech validation (412 clips, 35 recordings), AMI dev meetings (400 clips), LibriSpeech dev (160 clips) | CC BY 4.0 |
| Final check only | People's Speech test (437 clips, 26 recordings), AMI eval meetings (400 clips), TED-LIUM 3 long-form test (11 whole talks), the 92 held-out clear recordings | TED-LIUM is CC BY-NC-ND: scored, never trained on |

No recording is in more than one split. NVIDIA's list of Parakeet's training data includes AMI, but not People's Speech or TED-LIUM.

People's Speech transcripts are lowercase, have no punctuation, and often leave out stammers and repeated words. `restyle.py` reads every clip with the app's Parakeet. It keeps the human words, takes capitals, punctuation and number style from Parakeet where the two agree, and records how far they disagree. Fillers (um, uh) are dropped from the targets, as the scorer drops them.

## Recipe

1. `ps_extract.py` and `ami_chunks.py` cut the clips. `restyle.py` writes the training targets.
2. `finetune.py CONFIG.json` trains the top 4 (runs 1–4, 6), 8 (run 5) or 12 (run 7) of the encoder's 24 layers plus the decoder and joiner: 110 M, 211 M or 311 M of 618 M parameters, about 10, 13 or 14 GB of memory. NeMo's TDT loss needs CUDA, and its plain-PyTorch version is far too slow, so `tdt_fast.py` is a Numba version. `check_tdt.py` checks it against NeMo's: loss 11.486036 against 11.486037, largest gradient difference 6e-8.
3. `export.py OUT step-N.pt` writes the encoder, decoder and joiner in sherpa-onnx's format, compressed to int8. The untrained model exported this way reads like the shipped sherpa-onnx files: 14.73% against 15.00% words wrong on the 412 video practice clips, a difference within chance.
4. `heldout.py A B ROWS.jsonl` reads clips with two model folders the way the app does, and gives a paired bootstrap over recordings.

The runs, all with AdamW, batches of at most 60 s of audio, and video clips drawn 70% of the time:

| Run | Data and settings | Outcome |
| --- | --- | --- |
| 1 | 6.3 h video (human text up to 30% different from Parakeet's), 2.9 h meetings, lr 1e-5 | **Worse** after 100 steps (videos 11.56% to 11.87%, meetings 10.40% to 11.13%): it learned to drop words. Stopped. |
| 2 | Video clips limited to 15% disagreement and at most one word Parakeet heard that the human text lacks; batch norm statistics held fixed | Better at every check; stopped at step 250 to add data |
| 3 | From run 2's step 250, with all 4,670 video clips prepared (3,213 pass the filters, 12.7 h), lr 6e-6, 300 steps | Best at step 300 |
| 4 | From run 3's step 300, with 3,736 more video clips from 4 more People's Speech shards (5,640 pass, 22.3 h), lr 4e-6 | Best at step 100 (650 steps in all) |
| 5 | From run 4's step 100, training the top 8 layers (211 M parameters), same data, lr 4e-6 | Meetings better (9.36% to 8.99% at step 200, 95% range −0.97 to −0.06), videos unchanged. The machine restarted at step 140; resumed from step 100 with the same schedule |
| 6 | From run 4's step 100, top 4 layers, with 6 more People's Speech shards (6,826 more clips pass, 27.4 h), lr 4e-6 | **No better**: videos 10.99% to 11.08–11.13% at steps 100–300, meetings within chance. More clips of the same kind no longer help |
| Averages | Weights of run 4 step 100 averaged with run 6 step 300, or with run 5 step 200 | No better than either run |
| 7 | From run 5's step 200, training the top 12 layers (311 M parameters), batches of at most 40 s, lr 2.67e-6, 200 steps | **Worse** on videos: 11.06% to 11.17–11.20% (95% range +0.02 to +0.25); meetings unchanged |

**Chosen: run 5, step 200** (850 steps in all). On the practice sets it is level with run 4 on videos, better on meetings, and 2.78% against 2.85% on the 8 practice TED talks (95% range −0.20 to +0.04).

Two mistakes from run 1 are worth knowing:

- **Loose references teach the model to drop words.** Against Parakeet, the People's Speech transcripts lack a word Parakeet heard more often (1,550 words) than the reverse (1,254). Training on them taught the model to leave words out.
- **Batch normalisation drifts.** In training mode, the batch norm statistics of all 24 layers move with every small batch, even in the frozen layers. `bn_eval` keeps them fixed.

## Results

Chosen on the practice sets: the trainer's own check (NeMo's reader), then the 8 practice TED talks through the whole app.

| Practice set | Before | Run 3 | Run 4 | **Run 5** | Run 5 against run 4 (95% range) |
| --- | --- | --- | --- | --- | --- |
| Video clips | 11.56% | 11.06% | 10.99% | 11.06% | +0.07 (−0.09 to +0.23) |
| Meeting clips | 10.40% | 9.44% | 9.36% | 8.99% | −0.37 (−0.97 to −0.06) |
| Audiobooks | 2.26% | 2.02% | 1.96% | 1.96% | 0 |
| 8 TED talks, whole app | 3.33% | 2.93% | 2.85% | **2.78%** | −0.07 (−0.20 to +0.04) |

Then the int8 export, read the way the app reads it, on data it never saw. Each set was used once per model:

| Held-out set | Shipped Parakeet | Run 3 | Run 4 | **Run 5** | Run 5 against shipped (95% range) | Run 5 against run 4 |
| --- | --- | --- | --- | --- | --- | --- |
| **11 TED talks, whole app** | 3.39% | 3.12% | 3.06% | **3.00%** | −0.40 (−0.65 to −0.11) | −0.06 (−0.13 to −0.01) |
| 400 AMI eval meeting clips | 10.37% | 10.06% | 9.95% | 9.94% | −0.43 (−0.71 to −0.15) | −0.01 (−0.14 to +0.07) |
| 437 People's Speech test clips | 18.68% | 17.94% | 17.84% | 18.21% | −0.47 (−1.70 to +0.59) | +0.37 (−0.01 to +0.78) |
| 92 clear recordings, whole app | 2.6% | 2.4% | 2.5% | 2.4% | −0.1 (−0.6 to +0.1) | 0.0 (−0.1 to +0.1); speaker labels unchanged |

Against the shipped model, run 4 drops fewer words on the held-out talks (413 to 291) and adds a few more (133 to 165); run 5 drops fewer again (276). Run 5 is better than run 4 on 7 of the 11 talks. On People's Speech it adds more words than run 4 (450 to 488) and drops fewer (476 to 462); those references leave out repeated words, so some of the added words are likely right. Run 5's gain on the meeting practice set did not carry over to the AMI eval meetings. The People's Speech scores are high for both because its references are cleaned up: they leave out stammers and repeats that the model writes.

## Setup

nemo_toolkit 3.1.0 with torch 2.9.1 (CPU); NeMo fails under torch 2.16. `PARAKEET_NEMO` is the path of `parakeet-tdt-0.6b-v2.nemo` from Hugging Face, and `TRANSCRIPT_MODELS` is the app's model folder. `check_tdt.py` also needs the two `.cuda()` calls removed from NeMo's `losses/rnnt_pytorch.py`, which `finetune.py` does not use.

The trained weights stay CC BY 4.0, derived from NVIDIA's model and trained on CC BY 4.0 data. Credit NVIDIA, MLCommons and the AMI project when publishing them.
