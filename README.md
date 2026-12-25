<div align="center">

<img src="art/banner.svg" alt="Three models look at a brain scan. The simplest one sees the most." width="100%">

### I expected the famous model to win. *It didn't.*

Glioma, meningioma, pituitary tumour, or nothing at all?<br>
Three models, four possible answers, and 394 scans none of them had seen.

![Python](https://img.shields.io/badge/Python-TensorFlow%20%2B%20scikit--learn-28434c)
![Test scans](https://img.shields.io/badge/test%20scans-394-7df0e0)
![License: MIT](https://img.shields.io/badge/license-MIT-a9d3dc)

</div>

<br>

<img src="art/slice-1.svg" alt="The verdict: 394 scans none of them had seen" width="100%">

<img src="art/verdict.svg" alt="Confusion matrices for the three models. MLP 72.8 percent right, EfficientNetB0 65.0 percent, custom CNN 42.4 percent." width="100%">

| Model | Right | Accuracy |
|---|---|---|
| **MLPClassifier** | 287 of 394 | **72.8%** |
| **EfficientNetB0** | 256 of 394 | **65.0%** |
| **Custom CNN** | 167 of 394 | **42.4%** |

<sub>Calculated from Figures 4, 5 and 7 of the <a href="brain-tumour-report.pdf">project report</a>.</sub>

**What the picture shows.** All three struggle most with glioma, and often call it "no tumour". That is the most dangerous mistake on the board, and overall accuracy hides it.

**Why the famous one lost.** EfficientNetB0 learned its training scans almost perfectly while its validation accuracy stayed low. It memorised instead of learning. Bigger is not the same as better.

<br>

<img src="art/slice-2.svg" alt="The contestants: one question, three brains" width="100%">

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#1d3a42", "primaryTextColor": "#f2fbfc", "primaryBorderColor": "#7df0e0", "lineColor": "#5bb9ae"}}}%%
flowchart LR
    M([MRI scan]) --> P([48 x 48 pixels, scaled])
    P --> A([MLP: one hidden layer]) --> V([Glioma, meningioma, pituitary or none])
    P --> B([EfficientNetB0: pretrained on ImageNet]) --> V
    P --> C([Custom CNN: three convolution layers]) --> V
```

<details>
<summary><b>What I would try next</b></summary>
<br>

- Larger images: 48 x 48 throws away most of a scan
- Class weights or more examples, so glioma stops losing
- Early stopping and augmentation against overfitting
- Recall for each tumour type, reported next to accuracy
- Grad-CAM, to see where each model is looking

</details>

<br>

<img src="art/slice-3.svg" alt="Run the scan: Colab, a GPU and patience" width="100%">

```sh
git clone https://github.com/pandarichundru/Brain-Tumor-.git
cd Brain-Tumor-
pip install -r requirements.txt
```

Run `brain_tumor_2382005.py` in Google Colab. It reads the [Brain Tumor Classification (MRI)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri) images from Google Drive:

```text
MyDrive/Brain Tumor Classification/
  Training/   glioma_tumor  meningioma_tumor  no_tumor  pituitary_tumor
  Testing/    glioma_tumor  meningioma_tumor  no_tumor  pituitary_tumor
```

To run it locally, remove the `drive.mount` lines and change the two `load_images` paths.

> [!WARNING]
> This is a student project. Do not use it for diagnosis.

## With thanks

To my supervisor, Mr. Azhar Mahmood, and to the people who share their datasets on Kaggle. The full story is in the [report](brain-tumour-report.pdf). Code under the [MIT license](LICENSE).

<div align="center"><br>

*A model that is sure is not the same as a model that is right.*

**[Back to my station](https://github.com/pandarichundru)**

</div>
