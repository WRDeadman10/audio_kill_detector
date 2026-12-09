# Audio Kill Detector

Detects kill events in Valorant gameplay clips from the audio track alone. The project lives in [`kill_detector/`](kill_detector/); see its README for the full command reference.

## How it works

1. `audio_extractor.py` uses FFmpeg to convert the video to mono 22.05 kHz WAV.
2. `onset_detector.py` finds candidate sound events with `librosa.onset.onset_detect`.
3. `feature_extractor.py` turns a half-second window around each onset into a fixed-size feature vector.
4. `predict.py` scores each candidate with a trained model, then filters by confidence and minimum gap between events.
5. `train_model.py` trains a `RandomForestClassifier`; `train_cnn.py` and `predict_cnn.py` hold a CNN variant.

The labelled training clips are in `kill_detector/dataset/samples` (kill and non-kill).

## Requirements

- Python 3.10+
- FFmpeg on your `PATH`
- Python packages in `kill_detector/requirements.txt` (librosa, scikit-learn and others)

## Usage

```bash
cd kill_detector
pip install -r requirements.txt
python src/train_model.py                              # train from labelled samples
python main.py --input ./data/raw --output ./output    # batch run
```

## Status and limits

- Early-stage experiment (April 2026).
- `kill_detector/main.py` currently returns **placeholder results**; the working inference code is `src/predict.py`. Wire the CLI to it before relying on batch output.
- Tests for onset detection, feature extraction and post-processing are in `kill_detector/tests/`.
- The repo also holds AI-assistant task-tracking files (`bridge_progress/`, token logs) from its development.
