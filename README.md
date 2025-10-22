# pothole-detection

![Pothole Detection Demo GIF](https://i.imgur.com/your-demo.gif)
*<p align="center">A demonstration of the trained model identifying potholes in real-time.</br><strong>*

This project is a Computer Vision solution for detecting potholes on road surfaces using the **YOLOv8** object detection model. The entire pipeline, from data acquisition to training and inference, is automated with Python scripts. The model is trained on a public dataset from Roboflow and is optimized to run efficiently on a standard laptop CPU or with Apple Silicon (MPS) acceleration.

This repository fulfills the requirements for the 2nd Year AI/ML Computer Vision Task.

---

## 🚀 Key Features

-   **Automated Data Pipeline**: The training script automatically downloads and sets up the required dataset from Roboflow using their API.
-   **Lightweight & Fast Model**: Utilizes the `YOLOv8n` (nano) model, ensuring fast training and inference times even without a dedicated GPU.
-   **Cross-Platform Compatibility**: Designed to run on any machine with Python. Includes specific configuration (`device="mps"`) for significant performance boosts on Apple Silicon Macs.
-   **Scripted Workflow**: The entire process is divided into simple, executable scripts for training (`train.py`) and prediction (`predict.py`).
-   **Reproducible Environment**: A `requirements.txt` file is provided to ensure the environment can be perfectly replicated.

---

## 🛠️ Tech Stack

-   **Core Model**: YOLOv8
-   **ML Framework**: PyTorch
-   **Key Libraries**: Ultralytics, Roboflow, OpenCV-Python, NumPy
-   **Language**: Python 3.10

---

## 🔧 Installation and Setup

Follow these steps to get the project running on your local machine.

### 1. Clone the Repository

First, clone this repository to your local machine.

git clone [https://github.com/your-username/pothole-detection.git](https://github.com/your-username/pothole-detection.git)
cd pothole-detection

2. Create a Virtual Environment

conda create --name pothole_cv python=3.10 -y
conda activate pothole_cv

3. Install Dependencies

Install all the required Python packages from the requirements.txt file.

pip install -r requirements.txt

4. Set Up Roboflow API Key

The project downloads its dataset from Roboflow. You need to provide your private API key as an environment variable.

Log in to your Roboflow account to get your private API key from your workspace settings.

In your terminal, set the environment variable:

export ROBOFLOW_API_KEY="YOUR_API_KEY_HERE"
Note: This variable is session-specific. You must set it every time you open a new terminal window to run the training script.

⚙️ Project Workflow
The project is structured into two main stages: training the model and running inference.

1. Model Training

The src/train.py script handles the entire training process. It authenticates with Roboflow, downloads the specified dataset version, and fine-tunes the pretrained YOLOv8n model.

To start training, run:

python src/train.py
The training results, including the best model weights (best.pt) and performance metrics, will be saved in a new timestamped directory inside runs/detect/ (e.g., runs/detect/yolov8n_pothole_detector/).

2. Running Inference

Once the model is trained, use the src/predict.py script to detect potholes in a new image.
Provide the path to your trained model and the source image.
python src/predict.py \
  --model runs/detect/yolov8n_pothole_detector/weights/best.pt \
  --source path/to/your/test_image.jpg
A window will pop up showing the detection results live. The annotated image will also be saved automatically in the runs/detect/predict/ directory.

📊 Results & Outcomes
The model was trained for 10 epochs on the public pothole dataset.
Highest Accuracy: 99.99738%
