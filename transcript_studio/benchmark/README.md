# Accuracy benchmark

130 test recordings built from real speech with exact reference transcripts, used to find and fix Transcript Studio's errors. No recordings are stored here; the scripts rebuild them from two public datasets.

## Build the set

Download into one folder, for example `benchmark/data/`:

* [LibriSpeech](https://www.openslr.org/12) `test-clean.tar.gz` and `test-other.tar.gz` (read English speech, CC BY 4.0), unpacked so that `data/LibriSpeech/test-clean/` exists.
* [ESC-50](https://github.com/karolpiczak/ESC-50) (environmental sounds, CC BY-NC 3.0), unpacked so that `data/esc50/ESC-50-master/` exists.

```sh
python transcript_studio/benchmark/gen.py transcript_studio/benchmark/data transcript_studio/benchmark/set
```

The generator is seeded, so the same downloads give the same set. Each recording comes with a JSON reference holding who speaks when, what they say, and which sounds play when.

| Split | Recordings | Audio | Use |
| --- | --- | --- | --- |
| dev | 38 | 33 min | Practice set: errors were studied and settings tuned here |
| test | 92 | 81 min | Held out: different speakers and different ESC-50 folds, used only to confirm |

The recordings cover one, two and three to four speakers; rain, wind, engine, vacuum cleaner, train and other background noise at 15, 10 and 5 dB below the speech; laughter, applause, coughs, sneezes, a knock, a dog, a crying baby, alarms and sirens between lines, plus sounds that should not be tagged (a rooster, typing, water drops); harder voices and recording conditions (LibriSpeech test-other); speakers talking over each other; one speaker 12 to 18 dB quieter than the other; recordings of 2½ to 4 minutes; and recordings with no speech at all (only sounds, only noise, or silence). Files are written as MP4 and WebM video, MP3, M4A and WAV.

## Real meetings (AMI)

`ami.py` builds a second set from the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (CC BY 4.0): real, unscripted meetings of four people, with human word-level transcripts. Download `ami_public_manual_1.6.2.zip` from the [annotations page](https://groups.inf.ed.ac.uk/ami/download/) and the meetings' `Mix-Headset.wav` files (all headset microphones mixed, like a video call) or `Array1-01.wav` files (one microphone on the table, like a phone in the room), then:

```sh
python transcript_studio/benchmark/ami.py ami/annotations ami/audio ami/set            # headset mix
python transcript_studio/benchmark/ami.py ami/annotations ami/audio ami/set-far Array1-01
```

It cuts minutes 5 to 15 of each meeting, and minutes 15 to 25 of meetings at least 25 minutes long: 32 practice recordings from the 18 meetings of AMI's development set and 30 held-out recordings from the 16 meetings of its evaluation set (different people and rooms). The first 8 practice recordings are the ones settings were tuned on. References keep repeated words and false starts as said ("the the", "a lot two two two million two no more four million"); Whisper usually tidies those up, so word error rates on meetings count style differences as well as mishearings. Fillers such as "um" and "uh" are removed from both sides before scoring. Letters AMI writes one by one (T_V_, D_V_D_s) are joined into TV and DVDs, as people and Whisper write them; before this change every "TV" counted as two errors. Laughs and coughs nobody talks over are the target sounds.

## Run and score

```sh
python transcript_studio/benchmark/run.py transcript_studio/benchmark/set dev runs/dev turbo 2
python transcript_studio/benchmark/score.py transcript_studio/benchmark/set dev runs/dev --details
```

To tell whether a change really helps, compare two runs on the same recordings with a paired bootstrap:

```sh
python transcript_studio/benchmark/compare.py transcript_studio/benchmark/set test runs/before runs/after
```

A gain whose 95% range stays on one side of zero is unlikely to be chance.

`score.py` needs `jiwer` and `whisper-normalizer` (`pip install jiwer whisper-normalizer`). It reports, per category:

* **WER**: word error rate after Whisper's English text normalizer, with substitutions (S), deletions (D) and insertions (I).
* **DER**: share of speech time given to the wrong speaker, missed, or marked as speech when nobody speaks (0.1 s grid, no forgiveness collar).
* **Speakers right**: recordings where the number of speakers found is the number there are.
* **Events found** and **false events**: target sounds tagged within their span, and tags where no such sound plays.
* **Words over sounds**: speech text written where only a sound plays.

## Limits of this benchmark

* It is English read speech mixed into composed scenes. Real conversations have more crosstalk, hesitations and reverberation, so expect higher error rates on them.
* References are LibriSpeech's book text, including old spellings such as "thro'" and "mdlle", so some counted errors are spelling differences rather than mishearings.
* It does not test the Claude agent.
