# YogaAI — Real-Time Yoga Pose Estimation

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose-green)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-blue)
![JavaScript](https://img.shields.io/badge/JavaScript-ES6-yellow)
![Vercel](https://img.shields.io/badge/Vercel-Deployed-black)

An AI-powered computer vision application that detects and classifies yoga
poses in real time using body landmarks and a trained deep learning model.

YogaAI supports both desktop Python inference and browser-based pose
classification on desktop and mobile devices.

## Live Demo

**[Launch YogaAI](https://yoga-pose-estimation-web.vercel.app/)**

No application installation is required for the web version.
Open the website, allow camera access and start pose detection.

## Features

- Real-time webcam-based yoga pose detection
- 33-point human body landmark tracking
- Deep learning-based classification across 10 pose classes
- Live prediction confidence
- Skeleton visualization
- Body visibility checks
- Start and stop camera controls
- Visual yoga pose gallery for beginners
- AI-generated yoga reference images
- Responsive desktop and mobile interface
- Client-side browser inference
- Cloud deployment using Vercel

## Technologies Used

| Technology | Purpose |
| --- | --- |
| Python | Model development and training |
| TensorFlow / Keras | Deep learning classification |
| MediaPipe | Human pose landmark extraction |
| OpenCV | Desktop camera and image processing |
| NumPy | Numerical data processing |
| HTML5 | Web application structure |
| CSS3 | Responsive user interface |
| JavaScript | Browser inference and camera controls |
| Git / GitHub | Version control |
| Vercel | Web deployment |

## Supported Yoga Poses

| Pose | Reference |
| --- | --- |
| Bow Pose | <img src="web/pose-guides/bow.png" width="180"> |
| Dancer Pose | <img src="web/pose-guides/dancer.png" width="180"> |
| Dolphin Plank | <img src="web/pose-guides/dolphin-plank.png" width="180"> |
| Goddess Pose | <img src="web/pose-guides/goddess.png" width="180"> |
| Half Moon Pose | <img src="web/pose-guides/half-moon.png" width="180"> |
| Downward-Facing Dog* | <img src="web/pose-guides/mountain.png" width="180"> |
| Tree Pose | <img src="web/pose-guides/tree.png" width="180"> |
| Warrior I | <img src="web/pose-guides/warrior-1.png" width="180"> |
| Warrior II | <img src="web/pose-guides/warrior-2.png" width="180"> |
| Warrior III | <img src="web/pose-guides/warrior-3.png" width="180"> |

*Downward-Facing Dog uses the original model label "Mountain Pose".
Dolphin Plank recognition requires further validation.

## System Architecture

```mermaid
flowchart TD
    A[Camera Input] --> B[MediaPipe Pose Detection]
    B --> C[33 Body Landmarks]
    C --> D[66 Relative X and Y Features]
    D --> E[Trained Neural Network]
    E --> F[Yoga Pose Classification]
    F --> G[Pose Name and Confidence]
```

## Model Architecture

| Layer | Configuration |
| --- | --- |
| Input | 66 features |
| Dense Layer 1 | 128 neurons, Tanh |
| Dense Layer 2 | 64 neurons, Tanh |
| Output Layer | 10 neurons, Softmax |

The model uses the relative X and Y coordinates of 33 body landmarks
to classify yoga poses.

## Project Structure

```text
yoga-pose-estimation/
├── data_collection.py
├── data_training.py
├── inference.py
├── export_web_model.py
├── labels2.npy
├── model2.h5
├── requirements.txt
├── README.md
├── .gitignore
└── web/
    ├── index.html
    ├── app.js
    ├── model.json
    └── pose-guides/
        └── 10 yoga reference images
```

## Installation

### Clone the repository

```bash
git clone https://github.com/ahmmdsinan/yoga-pose-estimation.git
cd yoga-pose-estimation
```

### Create a virtual environment (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the desktop application

```bash
python inference.py
```

### Run the web application locally

```bash
python -m http.server 8080 --directory web --bind 127.0.0.1
```

Open http://127.0.0.1:8080 in your browser.

### Export the trained model for browser inference

```bash
python export_web_model.py
```

## Limitations

- Predictions depend on camera angle, lighting and body visibility.
- Prediction confidence does not measure posture correctness.
- Independent model accuracy has not yet been established.
- Some pose classes require further validation.
- Private training datasets are not included in this repository.
- Reference images are AI-generated educational illustrations.

YogaAI is an educational computer vision project and is not a
substitute for professional yoga instruction.

## Future Improvements

- Expand the training dataset
- Evaluate accuracy using independent test data
- Improve recognition of partially visible poses
- Correct inconsistent model labels
- Add posture correction and feedback
- Add guided yoga sessions
- Optimize mobile inference performance

## Internship Details

- **Developer:** Ahamed Sinan A
- **Organization:** RISS Technology, Kozhikode
- **Duration:** One month (June 10 – July 10)
- **Domain:** Artificial Intelligence and Machine Learning

## Author

**Ahamed Sinan A**

[GitHub Profile](https://github.com/ahmmdsinan) |
[Live Project](https://yoga-pose-estimation-web.vercel.app/)

---

Developed as an AI and Machine Learning internship project.