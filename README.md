# AI-Based E-Waste Detection and Sorting System

## Project Overview

This project presents an AI-powered electronic waste detection and sorting system using a trained YOLOv8 object detection model.

The system identifies electronic devices from uploaded images, detects their locations using bounding boxes, and assigns them to predefined sorting categories. A Streamlit application provides an interactive interface for single-image detection and conveyor-belt sorting simulation.

## Key Features

- **YOLOv8 Object Detection:** Identifies electronic devices using a trained model.
- **Bounding Box Visualization:** Displays detected objects, class labels, and confidence scores.
- **Automated Sorting Logic:** Maps detected device classes into application-level sorting categories.
- **Single Image Detection:** Processes individual uploaded images.
- **Conveyor Belt Simulation:** Processes multiple images as consecutive conveyor frames.
- **Detection Reports:** Generates downloadable CSV reports.
- **Interactive Controls:** Allows users to adjust confidence thresholds, IoU thresholds, and inference image sizes.

## Sorting Categories

The application maps detected devices into the following categories:

- Small Electronics
- Computer Peripherals
- Display Devices
- Kitchen Appliances
- Large Appliances
- Office Electronics
- Other Electronic Devices

## System Workflow

1. Upload an electronic-device image.
2. The trained YOLOv8 model processes the image.
3. Objects are detected with bounding boxes and confidence scores.
4. The application identifies the corresponding device classes.
5. Sorting logic maps devices into predefined categories.
6. Virtual sorting bins display the category distribution.
7. Detection results can be downloaded as CSV reports.

## Technologies Used

- Python
- YOLOv8
- Ultralytics
- PyTorch
- Streamlit
- Pandas
- Pillow
- OpenCV

## Project Structure

```text
E-Waste-Detection-and-Sorting/
│
├── app.py
├── ewaste_yolov8_best.pt
├── requirements.txt
├── README.md
│
└── images/
```

## Installation and Execution

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/E-Waste-Detection-and-Sorting.git
```

Navigate to the project directory:

```bash
cd E-Waste-Detection-and-Sorting
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Application Screenshots

### E-Waste Detection Interface
![E-Waste Detection](images/ewaste.webp)

### E-Waste Detection Results
![Detection Results](images/ewaste_detection.png)

## Application Modules

### 1. Single Image Detection

Upload an image to detect electronic devices, view bounding boxes, inspect confidence scores, and obtain sorting recommendations.

### 2. Conveyor Simulation

Upload multiple images to simulate consecutive frames captured by a conveyor-belt camera. The application processes each frame and generates an overall sorting report.

### 3. Model Information

Displays the model's learned classes and information about the detection system.

## Limitations

- The conveyor belt is simulated using uploaded images rather than a live physical conveyor.
- Sorting decisions are based on predefined category mappings.
- The application does not physically sort objects.
- Device classification does not establish material composition, recyclability, or hazardous-material content.

## Disclaimer

This project is developed for academic and educational purposes as a prototype for AI-assisted electronic waste detection and sorting.
