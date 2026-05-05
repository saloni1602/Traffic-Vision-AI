![Python](https://img.shields.io/badge/Python-3.10-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)


🚀 AI system that detects, tracks, analyzes traffic, and identifies violations from real-world video data.

🚦 Traffic Vision AI

An end-to-end AI-powered traffic monitoring system that performs **vehicle detection, tracking, traffic analytics, and violation detection** using modern computer vision techniques.

🚀 What it does:
- Detects vehicles
- Tracks them with IDs
- Computes traffic analytics
- Detects violations

🎥 Demo

![Vehicle Detection](demo/screenshot1.png)
![Violation Detection](demo/screenshot2.png)



🎯 Overview

Traffic Vision AI processes real-world traffic videos and extracts actionable insights such as:

* 🚗 Vehicle detection using YOLOv8
* 🔁 Multi-object tracking using DeepSORT
* 📊 Traffic analytics (density, queue length, speed)
* 🚨 Violation detection (red light, rash driving)
* 🎥 Annotated output video generation



🔥 Key Features

* Real-time vehicle detection
* Persistent ID tracking across frames
* Traffic density estimation
* Queue length detection
* Speed estimation using pixel-to-meter mapping
* Rule-based violation detection
* Structured outputs (CSV + JSON logs)



🧠 System Architecture


Video Input 
   ↓
YOLOv8 Detection 
   ↓
DeepSORT Tracking 
   ↓
Traffic Analytics Engine 
   ↓
Violation Detection 
   ↓
Visualization & Output




🛠 Tech Stack

* Python 3.10
* OpenCV
* YOLOv8 (Ultralytics)
* DeepSORT
* NumPy, Pandas
* Loguru


📂 Project Structure


Traffic-Vision-AI/
│
├── main.py
├── requirements.txt
├── configs/
├── src/
│   ├── detection/
│   ├── tracking/
│   ├── analytics/
│   ├── violation/
│   ├── pipeline/
│
├── utils/
├── demo/
├── outputs/




▶️ How to Run

bash
# Create virtual environment
py -3.10 -m venv venv

# Activate environment
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the pipeline
python main.py




📊 Output

* 🎥 Annotated traffic video
* 📈 CSV file with traffic metrics
* 🚨 JSON file with detected violations

📈 Results

- Processed: 209 frames
- Average FPS: ~1.3 (CPU)
- Detected violations: 24
- Supports real-world traffic footage


💡 Future Improvements

* Streamlit dashboard for live analytics
* Real-time webcam integration
* Multi-lane detection
* ML-based traffic signal detection



👩‍💻 Author

Saloni Kumari
CSE @ IIIT Manipur

🧠 Skills Demonstrated

- Computer Vision (YOLOv8)
- Multi-object tracking (DeepSORT)
- Real-time video processing
- System design & modular architecture
- Data analytics (traffic metrics)

⭐ Why This Project Stands Out

* End-to-end AI pipeline
* Real-world application
* Modular and scalable architecture
* Production-level logging and outputs


