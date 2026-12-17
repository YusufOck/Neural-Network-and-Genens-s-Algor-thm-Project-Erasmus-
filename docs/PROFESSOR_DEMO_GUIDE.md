# Professor demonstration guide

Use the [English examiner guide](EXAMINER_GUIDE.md) as the current navigation index.
Open the [final PDF](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf)
or [editable report](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx).

Suggested order:

1. Define 26-leaf prediction and derived eight-parent evaluation.
2. Show the known-family-grouped fixed split and its verification report.
3. Compare frozen-head, SmallCNN and last-block baselines on the same test images.
4. Read the learning curves, class confusion, error examples and Grad-CAM.
5. Explain the equal-budget GA/random comparison and its one-image difference.
6. Show corruption failures and matched robustness recovery, including residual errors.
7. Launch the [offline demo](../NNGA_Demo/README.md); select test images from its bank.

The examiner guide links each step to source code, notebook, JSON/CSV results and images.
No new training is required for the meeting. The demo defaults to Robust ResNet18; the model
dropdown also offers Original ResNet18 on the same images, with matching full-test metrics.
Current-selection metrics are not a full-test
estimate. A separate slide deck is not required for the report-led presentation.
