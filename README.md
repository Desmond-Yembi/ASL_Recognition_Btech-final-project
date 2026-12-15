# ASL Recognition: LSTM vs GRU on MediaPipe Landmarks

![Python](https://img.shields.io/badge/Python-3.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19-orange)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.14-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

**Comparative Evaluation of LSTM and GRU Architectures for Multimodal American Sign Language Recognition Using MediaPipe Landmark Features**

Final year project in Data Science, [Your University], [Year]. Supervisor: [Supervisor Name].

![Demo](assets/demo.gif)
*[Add a short demo GIF or link to a demo video here.]*

---

## Overview

This project recognises American Sign Language (ASL) using hand, face, and body landmarks from MediaPipe instead of raw images. It trains two separate models and compares two recurrent architectures, LSTM and GRU, on each task.

| Task | Input | Classes | Sequence |
|---|---|---|---|
| Finger spelling | Hand landmarks (126 values per frame) | 26 letters (A to Z) | 15 frames |
| Signs | Holistic landmarks (1,662 values per frame) | 5 signs | 30 frames |

**Signs:** hello, thank you, I love you, father, mother.

**Main research question:** To what extent do LSTM and GRU differ in classification accuracy and convergence behaviour when applied to multimodal MediaPipe landmark features for ASL recognition, across static finger spelling and dynamic signs?

## Key Results

> Replace every `[X]` with the numbers from your notebooks.

| Model | Task | Test accuracy | Macro F1 | Parameters | Epochs to converge |
|---|---|---|---|---|---|
| LSTM | Alphabet | 95.20% |  0.94 | 275 | 216,922 |
| GRU | Alphabet | 99.86% | 1.00 | 247 |  |
| LSTM | Signs | 97% | 0.97 | 4,600,337 | 116 |
| GRU | Signs | 95% | 0.95 | 449,925 | 70 |

**Main finding:** ["LSTM scored higher than with video data while GRU scored higher with image data, GRU converge with fewer epochs than LSTM"]

---

## Why Two Models?

Finger spelling and dynamic signs need different information.

- **Finger spelling** is a hand shape at one moment in time. Face and body landmarks add noise, so the alphabet model uses hand landmarks only.
- **Signs** use movement over time, arm position, and the face. The signs model uses all MediaPipe Holistic landmarks across 30 frames.

The models are trained separately so each one can have its own input shape and tuning.

## Pipeline

```
Image or webcam frame
        |
        v
MediaPipe landmark extraction
   |                       |
   v                       v
Hand landmarks         Holistic landmarks
(126 values)           (1,662 values)
   |                       |
   v                       v
Alphabet model         Signs model
LSTM / GRU             LSTM / GRU
(15 frames)            (30 frames)
   |                       |
   v                       v
 Letter A-Z            One of 5 signs
```

## Data

**Alphabet.** Images from a public Kaggle ASL finger spelling dataset. For each letter, 1,000 images were selected from sorted positions 1,500 to 2,499 of the 3,000 available. `[Confirm: add "plus self-recorded sequences" only if you used them for the final alphabet model.]` Images where MediaPipe found no hand were removed.

**Signs.** 500 Self-recorded webcam sequences, 30 sequences of 30 frames for each of the 5 signs.

Only landmark coordinates are stored. No video of people is kept in this repository.

> The Kaggle images are not included here. Download them from `[Kaggle dataset link]` and check the dataset licence.

### Features

| Group | Landmarks | Values per frame |
|---|---|---|
| Left hand | 21 x 3 (x, y, z) | 63 |
| Right hand | 21 x 3 (x, y, z) | 63 |
| Pose | 33 x 4 (x, y, z, visibility) | 132 |
| Face | 468 x 3 (x, y, z) | 1,404 |

- Alphabet model: left hand + right hand = **126**
- Signs model: pose + face + left hand + right hand = **1,662**
- A hand that is not detected is filled with zeros so the shape stays fixed.

## Preprocessing

1. **Validation.** Sequences made only of zero frames are found and removed or re-recorded.
2. **Labels.** `LabelEncoder`, then one-hot encoding.
3. **Split.** 80% train and 20% test, stratified, `random_state=42`. A further 20% of the training set is used for validation during training.
4. **Scaling.** `StandardScaler` is fitted on the **training set only**, then applied to validation and test data. This avoids data leakage.
5. **Augmentation.** Gaussian noise (mean 0, std 0.005) adds 2 noisy copies of each training sequence, so training data is tripled. Validation and test data are never augmented.

## Models

LSTM and GRU use the same layout. Only the recurrent layer type changes, so the comparison is fair.

| Layer | Setting |
|---|---|
| LSTM or GRU | 64 units, `return_sequences=True`, `recurrent_dropout=0.2` |
| BatchNorm + Dropout | 0.3 |
| LSTM or GRU | 128 units, `return_sequences=True`, `recurrent_dropout=0.2` |
| BatchNorm + Dropout | 0.3 |
| LSTM or GRU | 64 units, `return_sequences=False`, `recurrent_dropout=0.2` |
| BatchNorm + Dropout | 0.3 |
| Dense (ReLU) + BatchNorm + Dropout | 128 units, dropout 0.2 |
| Dense (ReLU) | 64 units |
| Dense (softmax) | 26 (alphabet) or 5 (signs) |

**Training:** Adam (learning rate 0.0005), categorical cross-entropy, batch size 32, up to 1,000 epochs. `EarlyStopping` on validation loss with best weights restored, `ReduceLROnPlateau` (factor 0.5), and balanced class weights.

## Results

> Add your figures to `assets/` and link them here.

### Alphabet

| LSTM | GRU |
|---|---|
| ![LSTM alphabet confusion matrix](assets/alphabet_lstm_cm.png) | ![GRU alphabet confusion matrix](assets/alphabet_gru_cm.png) |

- Letters with the lowest F1: `[for example, list them]`
- Most common confusions: `[for example, A/E/S, M/N/T, I/J, U/V]`

### Signs

| LSTM | GRU |
|---|---|
| ![LSTM signs confusion matrix](assets/signs_lstm_cm.png) | ![GRU signs confusion matrix](assets/signs_gru_cm.png) |

- Father vs mother: `[Did the model separate them? These signs use the same handshape and differ in where the hand touches the face.]`

---

## Repository Structure

```
.
├── notebooks/
│   ├── 01_alphabet_model.ipynb
│   └── 02_signs_model_lstm.ipynb
|   └── 03_signs_model_lstm.ipynb
├── scripts/
│   ├── extract_kaggle_images.py
├── app/
│   └── sign_app.py
├── models/            # trained models, scalers, label encoders
├── assets/            # figures and demo
├── requirements.txt
└── README.md
```

## Getting Started

**Requirements:** Python 3.12 and a webcam (for data collection and the demo app).

```bash
git clone https://github.com/Desmond-Yembi/[repo-name].git
cd [repo-name]
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

`requirements.txt`:

```
tensorflow==2.19.0
mediapipe==0.10.14
numpy==1.26.4
opencv-python
scikit-learn
matplotlib
seaborn
streamlit
pyttsx3
```

### Reproduce the experiments

1. Download the Kaggle dataset into `data/kaggle_dataset/` (one folder per letter).
2. Select 1,000 images per letter: `python scripts/extract_kaggle_images.py`
3. Run `notebooks/01_hand_landmark_extraction.ipynb` to create the landmark files.
4. Run `notebooks/02_alphabet_model.ipynb` to train and evaluate the alphabet LSTM and GRU.
5. Record sign data with `python scripts/collect_signs.py`, then run `notebooks/03_signs_model.ipynb`.

The random seed is fixed (42), so splits are the same on every run.

### Demo app (optional)

```bash
streamlit run app/sign_app.py
```

The app has three pages: Home, Finger Spelling, and Signs. It shows live predictions and can read them aloud. The app was built as a demo and is **not part of the evaluated results**. `[Live demo: add link here when deployed.]`

---

## Limitations

- The signs data comes from **one signer**, with 5 signs and 30 sequences each. Results may not hold for other people, speeds, or camera setups.
- Only 5 signs are covered, which is a very small part of ASL.
- Test accuracy is measured on held-out sequences from the same collection. Live accuracy can be lower.
- The system recognises single signs. It does not model ASL grammar or full sentences.
- Some letters look very similar as hand shapes (for example M, N, and T), and J and Z involve movement. These are harder to separate.

## Future Work

- More signs and more signers
- Transformer-based sequence models
- Continuous signing instead of isolated signs
- A language model to turn sign sequences into English sentences
- A mobile or browser version

## References

- Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8).
- Cho, K. et al. (2014). Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation. *EMNLP*.
- Lugaresi, C. et al. (2019). MediaPipe: A Framework for Building Perception Pipelines. arXiv:1906.08172.
- Yang, S., Yu, X. and Zhou, Y. (2020). LSTM and GRU Neural Network Performance Comparison Study. *IWECAI*.
- Stephen, S. (2022). *Hand Chat: British Sign Language Recognition System*. MSc dissertation, Solent University.

## Author

**Desmond Yembi**, Data Science
Portfolio: https://desmondyembi-portfolio.lovable.app
GitHub: https://github.com/Desmond-Yembi

## Licence

Released under the MIT Licence. See `LICENSE`. The Kaggle dataset has its own licence; check it before reuse.
