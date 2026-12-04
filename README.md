

# YogaAI — Real-Time Yoga Pose Estimation



An AI-powered computer vision application that detects

and classifies yoga poses in real time using a webcam,

MediaPipe, OpenCV, and Deep Learning.



## Internship Details



\- Developer: Sinan

\- Organization: RISS Technology, Kozhikode

\- Duration: One month (June 10 – July 10)

\- Domain: Artificial Intelligence and Machine Learning



## Features



\- Real-time webcam pose detection

\- Human body landmark visualization

\- Classification of 10 yoga poses

\- Live prediction confidence score

\- Low-confidence prediction handling

\- Custom dataset collection and model training



## Technologies Used



\- Python 3.10

\- TensorFlow

\- Keras

\- MediaPipe

\- OpenCV

\- NumPy



## Supported Yoga Poses



| No. | Pose |

|---|---|

| 1 | Bow Pose |

| 2 | Dancer Pose |

| 3 | Dolphin Plank |

| 4 | Goddess Pose |

| 5 | Half Moon Pose |

| 6 | Mountain Pose |

| 7 | Tree Pose |

| 8 | Warrior I |

| 9 | Warrior II |

| 10 | Warrior III |



## How It Works



1\. OpenCV captures live webcam video.

2\. MediaPipe detects 33 human body landmarks.

3\. The X and Y coordinates are calculated relative

&#x20;  to the nose landmark.

4\. The resulting 66 features are passed into

&#x20;  a trained neural network.

5\. The model predicts a yoga pose and confidence score.

6\. The result and pose skeleton are displayed on screen.



## Model Architecture



| Layer | Configuration |

|---|---|

| Input | 66 features |

| Hidden Layer 1 | 128 neurons, Tanh |

| Hidden Layer 2 | 64 neurons, Tanh |

| Output | 10 neurons, Softmax |

| Optimizer | RMSprop |

| Training Epochs | 80 |



## Installation



Python 3.10 is recommended.



Create a virtual environment:



```powershell

python -m venv .venv

```



Activate the environment on Windows:



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



Install the required dependencies:



```powershell

python -m pip install -r requirements.txt

```



## Run the Application



```powershell

python inference.py

```



Make sure your full body is visible to the webcam.



Press ESC to exit the application.



## Project Structure



```text

yoga-main/

├── data\_collection.py

├── data\_training.py

├── inference.py

├── model2.h5

├── labels2.npy

├── requirements.txt

├── README.md

└── .gitignore

```



## Model Training



The training script supports pose landmark datasets

stored as NumPy files in the datasets directory.



```powershell

python data\_training.py

```



The newly trained model is saved separately in

temp/retrained to protect the existing model.



Training datasets are not included by default.



## Limitations



\- Prediction quality depends on lighting,

&#x20; camera angle, and body visibility.

\- Only the trained pose classes are supported.

\- Prediction confidence is not the same as accuracy.

\- Independent real-world accuracy has not been measured.

\- This project is an educational demonstration,

&#x20; not a medical or professional yoga assessment tool.



## Future Enhancements



\- Web-based user interface

\- Browser webcam integration

\- Improved model evaluation

\- Pose feedback

\- Online deployment



## Author



Sinan



AI and Machine Learning Internship Project

at RISS Technology, Kozhikode.




