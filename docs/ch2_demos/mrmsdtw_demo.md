# Memory-Restricted Multiscale DTW

DTW needs a cost matrix with one cell for every pair of frames, which is too large for long recordings. Memory-restricted multiscale DTW (MrMsDTW) (Prätzlich, Driedger and Müller, ICASSP 2016) first aligns coarse versions of the features and then only computes small rectangles around that path at finer resolutions. The demo follows the implementation in the [Sync Toolbox](https://github.com/groupmm/synctoolbox).

```{raw} html
<iframe class="demo-frame" src="../demos/mrmsdtw_demo.html" title="Memory-Restricted Multiscale DTW" style="width:100%;height:900px;border:0;" loading="lazy"></iframe>
<p><a href="../demos/mrmsdtw_demo.html" target="_blank">Open the demo in its own page</a></p>
```
