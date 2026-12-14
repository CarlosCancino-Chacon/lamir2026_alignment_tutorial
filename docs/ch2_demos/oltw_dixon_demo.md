# Online Music Alignment with On-Line Time Warping (Dixon)

Dixon's on-line time warping (Dixon, DAFx 2005) follows a performance while it is being played. It grows the DTW cost matrix in rows and columns of width c: the cheapest cell, normalized by path length, decides whether the performance, the score or both advance, and MaxRunCount limits how often only one of them may advance in a row. The demo follows the implementation in [Matchmaker](https://github.com/pymatchmaker/matchmaker).

```{raw} html
<iframe class="demo-frame" src="../demos/oltw_dixon_demo.html" title="Online Music Alignment with On-Line Time Warping (Dixon)" style="width:100%;height:900px;border:0;" loading="lazy"></iframe>
<p><a href="../demos/oltw_dixon_demo.html" target="_blank">Open the demo in its own page</a></p>
```
