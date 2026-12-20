# RealityLens – Multimodal Deepfake Detection for images, video and audio

A Flask web app that checks images, videos and audio for signs of AI manipulation.
It shows a verdict, a confidence score, keeps a scan history (SQLite) and exports PDF reports.

**Tech:** Python, TensorFlow/Keras, OpenCV, Librosa, Flask, SQLite, ReportLab

## How it works
- **Image:** MobileNetV2 (ImageNet, frozen) + a small classification head. Faces are cropped with OpenCV first.
- **Video:** every 10th frame is sampled, faces are cropped, each frame goes through the image model, and a majority vote gives the verdict.
- **Audio:** MFCC features (mean and standard deviation) from 4-second clips go into a dense neural network.

## Current results (work in progress)
| Test set | Result |
|---|---|
| Photos / StyleGAN faces (3,000 images) | 78.5% accuracy |
| Video frames, model trained on StyleGAN images only | 48.8% accuracy (about chance) |
| Audio | not trained yet |

The image model learned StyleGAN artifacts. On video fakes it performs at about chance level, so the next step is training on face-swap video frames. A deepfake detector trained on one kind of fake does not automatically work on others.

## Setup
```bash
git clone https://github.com/<your-username>/reality-lens.git
cd reality-lens
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```
Python 3.10–3.12 is the safest choice for TensorFlow.

## Run
```bash
python app.py
```
Open http://127.0.0.1:5000

## Training your own models
Datasets are not included (size and licences).
1. **Image:** download "140K Real and Fake Faces" (Kaggle), then
   `python prepare_image_data.py <path to the folder containing real/ and fake/>`
2. **Video frames (optional):** put videos in `raw/real` and `raw/fake`, then run an `extract_frames*.py` script.
3. Train: `python train_image.py`, then `python train_audio.py` (audio data goes in `data/audio/real` and `data/audio/fake`).
4. Compare per-type accuracy: `python evaluate_split.py`

## Limitations
- Results are probability estimates, not proof.
- Detectors trained on one dataset or one generator often fail on others.
- Accuracy numbers above are on test sets from the same sources as the training data.

## Datasets and credits
- 140K Real and Fake Faces (Kaggle)
- FaceForensics++ / DeepFakeDetection: use under the dataset's Terms of Use; cite Rössler et al., ICCV 2019
- MobileNetV2 (Sandler et al., 2018)

## License
MIT (code only). Datasets keep their own licences.
