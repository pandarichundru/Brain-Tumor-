# Brain Tumor Classification using Deep Learning

## 📌 Project Overview
This project focuses on developing a deep learning-based system to classify brain MRI images into four categories:
- **Glioma Tumor**
- **Meningioma Tumor**
- **Pituitary Tumor**
- **No Tumor**

Leveraging **Convolutional Neural Networks (CNNs)** and **Transfer Learning (EfficientNetB0)**, the project compares how well three models tell these categories apart.

---

## 📂 Dataset
- **Source:** [Kaggle - Brain Tumor Classification (MRI)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri)
- **Categories:**
  - `glioma_tumor`
  - `meningioma_tumor`
  - `pituitary_tumor`
  - `no_tumor`
- **Preprocessing:**
  - Image resizing to `48x48`
  - Normalization
  - Label encoding

---

## 🧠 Models Implemented
1. **Multilayer Perceptron (MLPClassifier)** - Scikit-learn baseline model.
2. **EfficientNetB0** - Transfer learning using Keras' pretrained model.
3. **Custom CNN** - Built from scratch using TensorFlow/Keras.

Each model is evaluated on:
- Accuracy
- Confusion Matrix
- Loss & Accuracy Curves

---

## 🛠️ Tech Stack
- **Language:** Python
- **Libraries:**
  - `TensorFlow`, `Keras`
  - `OpenCV`, `Matplotlib`, `NumPy`, `Pandas`
  - `Scikit-learn`
- **Platform:** Google Colab (with GPU support)

---

## 🚀 How to Run

### Setup:
```bash
git clone https://github.com/pandarichundru/Brain-Tumor-.git
cd Brain-Tumor-
```

### Dependencies:
```bash
pip install -r requirements.txt
```

### Train & Evaluate:
Run `brain_tumor_2382005.py` in Google Colab. It reads the images from Google Drive at `MyDrive/Brain Tumor Classification/`, with class folders under `Training` and `Testing`. To run it locally, remove the `drive.mount` lines and change the two `load_images` paths.

The full write-up is in [the project report](brain-tumour-report.pdf).

> This is a student research project. Do not use it for diagnosis.

---

## 📊 Results Summary

| Model         | Accuracy (Test Set) |
|---------------|---------------------|
| MLPClassifier | 72.8% (287/394)     |
| EfficientNetB0| 65.0% (256/394)     |
| CNN (Custom)  | 42.4% (167/394)     |

These figures are calculated from the confusion matrices in the [project report](brain-tumour-report.pdf) (Figures 4, 5 and 7). The MLP baseline scored highest. EfficientNetB0 overfitted: training accuracy approached 100% while validation accuracy stayed low.

---

## 🎯 Project Goals
- Improve diagnostic accuracy in neuro-oncology.
- Reduce manual interpretation burden on radiologists.
- Deliver a scalable and adaptable ML model for clinical settings.

---

## 🔮 Future Enhancements
- Add support for multimodal input (genomic + clinical).
- Implement explainable AI (Grad-CAM, SHAP).
- Deploy via a Flask web app or Streamlit for real-time inference.

---

## 🤝 Acknowledgements
- Supervisor: *Mr. Azhar Mahmood*
- Dataset: [Kaggle Contributors](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri)

---

## 📃 License
This project is licensed under the [MIT License](LICENSE).
