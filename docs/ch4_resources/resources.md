# Useful Resources

## Annotation tools

Annotating alignments by hand is hard. In practice, annotators run an alignment algorithm first and then *check and correct* the result with a tool.

**Symbolic**

* [Parangonada](https://sildater.github.io/parangonada/) (Silvan Peter): visualize, compare and correct note alignments.
* [Fermata](https://thefruitguy.github.io/fermata-web/) (Nagl et al.): a web tool for symbolic music.

**Audio**

* [Sonic Visualiser](https://www.sonicvisualiser.org/): annotate recordings with time-point layers.
* [Performance Precision](https://github.com/yucongj/CAAMP) (Yucong Jiang): based on Sonic Visualiser, with a panel that shows the score and an automatic audio-to-score alignment to correct.

## Automatic alignment frameworks

**Offline**

* [Sync Toolbox](https://github.com/groupmm/synctoolbox): audio.
* [Parangonar](https://github.com/sildater/parangonar): symbolic.
* [Symbolic music alignment tool](https://midialignment.github.io/demo.html) (Eita Nakamura): symbolic, with an online demo.

**Online**

* [Matchmaker](https://github.com/pymatchmaker/matchmaker): score following for symbolic (MIDI) and audio performances.
* [Matchmaker Benchmark](https://github.com/pymatchmaker/matchmaker_benchmark): an open [leaderboard](https://pymatchmaker.github.io/matchmaker_benchmark/) for score following.

## Datasets for alignment

| Dataset | Reference | Instrument | Modalities | Annotation granularity | Duration |
|---|---|---|---|---|---|
| **Piano** | | | | | |
| [(n)ASAP](https://github.com/CPJKU/asap-dataset) | Peter et al., 2023 | Piano | audio + MIDI | note-level | ca. 100 hours |
| [Batik plays Mozart](https://github.com/huispaty/batik_plays_mozart/tree/main) | Hu and Widmer, 2023 | Piano | MIDI | note-level | ca. 4 hours |
| [Vienna 4x22](http://dx.doi.org/10.21939/4X22) | Goebl, 1999 | Piano | audio + MIDI | note-level | ca. 3 hours |
| [MEC variation](https://github.com/pymatchmaker/mec2026_alignment_workshop) | Cancino-Chacón et al., 2026 | Piano | audio + MIDI | note-level | a few minutes (Mozart, *Ah, vous dirai-je, Maman*, K. 265) |
| **Other instruments** | | | | | |
| [Schubert Winterreise](https://zenodo.org/records/5139893) | Weiß et al., 2021 | Piano + voice | audio | bar-level | ca. 9 hours (2 manually annotated) |
| [Wagner Ring Dataset](https://zenodo.org/record/7672157) | Weiß et al., 2021 | Orchestra + voice | audio | bar-level | ca. 220 hours (15 manually annotated) |
| [URMP](http://www.ece.rochester.edu/projects/air/projects/URMP.html) | Li et al., 2018 | String quartet | audio + video | bar-level | ca. 1 hour |
| [ChoraleBricks](https://doi.org/10.5281/zenodo.15081741) | Balke et al., 2025 | Wind instruments | audio | bar-level | 2 hours, up to 52 hours (mixes) |
| [JKU-ABPU Zauberflöte](https://zenodo.org/records/7504097) | Brazier and Widmer, 2020 | Orchestra + voice | audio | bar-level | 9 hours (3 manually annotated) |
