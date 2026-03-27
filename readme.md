# VisionScope Studio

VisionScope Studio is a Streamlit-based object-detection app that combines YOLO object detection with contour-based shape detection. It supports single-image uploads, webcam capture, live camera streaming, batch image processing, and downloadable results.

## Features

- YOLO-powered object detection with adjustable confidence and max detections
- Shape detection alongside object detection
- Single-image upload and webcam capture
- Live camera streaming with on-frame detection
- Batch image processing with downloadable outputs
- Annotated image export and summary downloads

## Project Structure

```text
.
|-- app.py
|-- requirements.txt
|-- src/
|-- images/
|-- models/
`-- output/
```

## Requirements

- Python 3.11 or newer recommended
- A YOLO model weight file such as `yolo11n.pt`

The app looks for the model at `models/yolo11n.pt`. Model weights are intentionally ignored by Git so large binaries do not get pushed to GitHub by accident.

## Local Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Place your YOLO weights in:

```text
models/yolo11n.pt
```

## Run The App

```bash
streamlit run app.py
```

The app will create the `output/` directory automatically when needed.

## GitHub Push Setup

After creating an empty GitHub repository, connect this local repo and push:

```bash
git remote add origin https://github.com/<your-username>/<your-repo>.git
git add .
git commit -m "Initial commit"
git push -u origin main
```

If you already added a remote before, use:

```bash
git remote set-url origin https://github.com/<your-username>/<your-repo>.git
```
