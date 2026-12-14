# Online Music Alignment with On-Line Time Warping (Arzt)

On-line time warping (OLTW) follows a performance while it is being played. For every incoming frame it computes one new column of the DTW cost matrix, only in a window around the current position, and moves forward to the cell with the lowest cost divided by path length (Dixon, DAFx 2005; Arzt, Widmer and Dixon, ECAI 2008). The demo follows the implementation in [Matchmaker](https://github.com/pymatchmaker/matchmaker).

```{raw} html
<iframe class="demo-frame" src="../demos/oltw_demo.html" title="Online Music Alignment with On-Line Time Warping (Arzt)" style="width:100%;height:900px;border:0;" loading="lazy"></iframe>
<p><a href="../demos/oltw_demo.html" target="_blank">Open the demo in its own page</a></p>
```
