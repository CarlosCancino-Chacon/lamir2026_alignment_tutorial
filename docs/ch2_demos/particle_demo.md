# Online Music Alignment with a Particle Filter

A particle filter tracks a performance with many guesses (particles) of the score position and tempo. For every note, each particle moves ahead by its tempo, is weighted by how well it explains the note, and the set is resampled when only a few particles carry the weight (Korzeniowski, Krebs, Arzt and Widmer, ICMC 2013). The demo follows the implementation in [Matchmaker](https://github.com/pymatchmaker/matchmaker).

```{raw} html
<iframe class="demo-frame" src="../demos/particle_demo.html" title="Online Music Alignment with a Particle Filter" style="width:100%;height:900px;border:0;" loading="lazy"></iframe>
<p><a href="../demos/particle_demo.html" target="_blank">Open the demo in its own page</a></p>
```
