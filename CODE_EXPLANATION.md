# Gait Recognition System - Code Explanation

This document provides a technical breakdown of the Gait Recognition System codebase located in this directory.

## 1. System Overview
The system is a Flask-based web application and REST API that performs Gait Recognition. It uses computer vision models to extracting human silhouettes from video, processes them into feature vectors, and matches them against a registered database.

## 2. File Structure & Responsibilities

### `main.py` (Application Entry Point)
*   **Framework**: Uses `Flask` for the web server and `Flask-RESTX` for the API.
*   **Blueprint**: Defines a `web` blueprint for the HTML frontend (`/`, `/upload`, `/recognition`).
*   **API Definition**: Defines a `gait` namespace with endpoints:
    *   `POST /api/gait/register`: Registers a new user with a video.
    *   `POST /api/gait/recognize`: Identifies a person from an uploaded video.
    *   `GET /api/gait/stream`: Streams video with real-time detection overlay.

### `database.py` (Data Persistence)
*   **Database**: SQLite (`db/user_data.db`).
*   **Schema**:
    *   `person`: Stores user metadata (name, age, gender, etc.).
    *   `video`: Stores video file metadata and MD5 hashes to prevent duplicates.
*   **Key Functions**:
    *   `person_register()`: Creates a new person entry.
    *   `create_video_data()`: Logs video file information.
    *   `get_pid_from_name()`: Lookups.
    *   `delete_person()`: Cleanup function.

### `util/register.py` (Core Logic)
*   **Orchestrator**: Connects the web layer to the AI models.
*   **`register(person_name, vid_file)`**:
    1.  **Validation**: specific checks on file type and MD5 hash.
    2.  **Extraction**: Calls `person_ext_rvm` (Robust Video Matting) to generate silhouettes.
    3.  **Processing**: Calls `imgs_to_pickle` to format data for the model.
*   **`run_opengait()`**:
    *   Executes `opengait_main()` to perform the vector comparison.
    *   Returns similarity scores (distance metrics convert to percentages).
*   **`get_video_frame()`**:
    *   Generator function that reads the video and applies `yolov5_detect_person` for real-time visualization.

### `util/pretreatment.py` (Image Processing)
*   **`imgs_to_pickle`**: Converts raw silhouette images into serialized Numpy arrays (`.pkl`) for the Deep Learning model.
*   **`cut_img`**: 
    *   **Cropping**: Analyzes pixel density to crop empty space around the silhouette.
    *   **Centering**: Centers the person in the frame based on pixel mass.
    *   **Resizing**: Standardizes image to 64x64 pixels.
*   **`is_people`**: Uses a secondary classification model to discard frames that do not contain a clear human shape (noise filtering).

### `config.py` (Configuration)
*   Defines paths for `WORK_PATH`, `UPLOAD_FOLDER`.
*   Sets hardware flags like `CUDA_VISIBLE_DEVICES`.
*   Configures thresholds (`ext_frame_size_threshold`).

## 3. Data Processing Pipeline

1.  **Input**: Video file (MP4, AVI, etc.).
2.  **Preprocessing**:
    *   **YOLOv5**: Detects if a person is present.
    *   **RVM**: Removes background to create a binary mask (Silhouette).
    *   **Normalization**: Image is cropped to the bounding box and resized to 64x64.
3.  **Feature Extraction** (OpenGait):
    *   The sequence of silhouettes is fed into the OpenGait model.
    *   The model produces a feature vector representing the gait pattern.
4.  **Registration/Recognition**:
    *   **Registration**: Vector is saved to `model/gait/datasets`.
    *   **Recognition**: Vector is compared (Euclidean distance) against all saved vectors in the database.

## 4. Dependencies
Major libraries used include:
*   **Flask / Flask-RESTX**: Web Serving.
*   **OpenCV (`cv2`)**: Image manipulation.
*   **PyTorch**: AI Model inference.
*   **NumPy**: Matrix operations for image data.
*   **Pillow**: Image processing helper.
