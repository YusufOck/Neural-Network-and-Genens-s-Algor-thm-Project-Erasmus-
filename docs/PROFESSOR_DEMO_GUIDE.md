# Report-led demonstration guide

Start with the [final PDF](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf)
and the [English examiner guide](EXAMINER_GUIDE.md). The current report has 21 figures and
14 numbered data tables.

1. Define 26-leaf prediction and the derived eight-parent result.
2. Show the fixed known-family-grouped split and its verification report.
3. Compare the three baselines using the same test images.
4. Read the learning curves, confusion matrices, image examples and Grad-CAM.
5. Explain the GA/random search design and paired comparison.
6. Launch the report model from the repository root:

```powershell
py -3.10 NNGA_Demo/demo.py --model original
```

Select images from `NNGA_Demo/bank/` and navigate with the arrow keys. This uses the original
last-block checkpoint evaluated in the report. The app's additional Robust profile and
historical experiments remain outside the submitted report scope. See the
[English app guide](../NNGA_Demo/README.md) for all controls and model filenames.
