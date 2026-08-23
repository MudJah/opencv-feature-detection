# OpenCV Feature Detection

## Project Overview

This project detects important features and keypoints in images using Python and OpenCV.

## Features

- Detect image keypoints
- Detect important image features
- Draw keypoints on images
- Compare feature detection results
- Visualize detected features
- Feature matching using ORB
- Homography estimation using RANSAC
- Object detection using feature matching

## Technologies Used

- Python
- OpenCV
- NumPy

## Project Structure


opencv-feature-detection/
│
├── images/
│   ├── reference.png
│   └── query.png
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore

## How to Run

### 1. Clone the Repository

git clone https://github.com/MudJah/opencv-feature-detection.git

### 2. Open the Project Folder

cd opencv-feature-detection

### 3. Create Virtual Environment

python -m venv venv

### 4. Activate Virtual Environment

For Windows PowerShell:

venv\Scripts\activate

### 5. Install Dependencies

pip install -r requirements.txt

### 6. Run the Project

python main.py