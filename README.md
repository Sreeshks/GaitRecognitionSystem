# Gait Recognition System

A comprehensive gait recognition system that identifies individuals based on their unique walking patterns (gait) from video footage. This system uses deep learning and computer vision techniques to extract, process, and match gait features for person identification.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [How Gait Recognition Works](#how-gait-recognition-works)
- [Algorithms and Technologies](#algorithms-and-technologies)
- [System Architecture](#system-architecture)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Project Structure](#project-structure)
- [Dependencies](#dependencies)
- [Workflow](#workflow)
- [Technical Details](#technical-details)

## Overview

Gait recognition is a biometric identification method that analyzes human walking patterns. Unlike other biometric systems (fingerprints, face recognition), gait recognition can work at a distance and doesn't require subject cooperation. This system processes video input to extract gait features and match them against a registered database.

### Key Advantages

- **Non-intrusive**: Works from a distance without physical contact
- **Hard to disguise**: Gait patterns are difficult to fake
- **Works in low resolution**: Effective even with lower quality video
- **Privacy-friendly**: Uses silhouette-based approach, not facial features

## Features

- **Person Registration**: Register individuals with their gait videos
- **Gait Recognition**: Identify persons from video footage
- **Web Interface**: User-friendly web UI for registration and recognition
- **RESTful API**: Complete API with Swagger documentation
- **Real-time Processing**: Video frame streaming and analysis
- **Similarity Scoring**: Detailed similarity metrics for recognition results
- **Database Management**: SQLite database for storing person and video metadata

## How Gait Recognition Works

### 1. **Video Input Processing**
   - Accepts video files in formats: MP4, AVI, WMV, FLV, MOV
   - Extracts frames from the video for analysis

### 2. **Person Detection & Extraction**
   - **YOLOv5**: Detects and localizes persons in video frames
   - **RVM (Robust Video Matting)**: Extracts person silhouettes from background
   - Creates binary silhouette images (white person, black background)

### 3. **Silhouette Preprocessing**
   - **Image Cropping**: Automatically crops silhouettes to focus on the person
   - **Size Normalization**: Resizes images to standard dimensions (64x64 pixels)
   - **Quality Filtering**: 
     - Removes frames with insufficient pixel data
     - Verifies extracted regions contain actual people using classification
     - Filters out invalid or corrupted frames

### 4. **Feature Extraction**
   - **OpenGait Model**: Deep learning model that extracts gait features
   - Processes sequences of silhouette frames
   - Generates feature vectors representing unique gait characteristics
   - Features capture temporal patterns, body shape, and walking dynamics

### 5. **Similarity Matching**
   - Compares probe (unknown) gait features with registered (known) gait features
   - Calculates distance metrics between feature vectors
   - Computes similarity scores (0-100%)
   - Returns ranked list of matches

### 6. **Recognition Decision**
   - Threshold-based identification (default: 50% similarity)
   - Returns the most likely match with confidence score

## Algorithms and Technologies

### Core Algorithms

#### 1. **OpenGait**
- **Purpose**: Main gait recognition deep learning framework
- **Type**: Deep neural network for sequence-based gait feature extraction
- **Input**: Sequences of preprocessed silhouette images
- **Output**: Gait feature vectors for matching
- **Technology**: PyTorch-based implementation

#### 2. **RVM (Robust Video Matting)**
- **Purpose**: Person extraction and background removal
- **Type**: Deep learning-based video matting algorithm
- **Function**: 
  - Segments person from background in video frames
  - Generates high-quality binary silhouettes
  - Handles complex backgrounds and lighting conditions
- **Advantage**: More robust than traditional background subtraction methods

#### 3. **YOLOv5 (You Only Look Once version 5)**
- **Purpose**: Real-time person detection
- **Type**: Object detection deep learning model
- **Function**: 
  - Detects and localizes persons in video frames
  - Provides bounding boxes for person regions
  - Used for real-time video streaming with labels
- **Advantage**: Fast and accurate person detection

#### 4. **Silhouette Processing Algorithm**
- **Purpose**: Preprocess and normalize silhouette images
- **Steps**:
  1. **Pixel Threshold Filtering**: Removes frames with insufficient white pixels (< 10,000)
  2. **Vertical Cropping**: Finds top and bottom boundaries based on pixel density
  3. **Horizontal Centering**: Calculates median x-axis to center the person
  4. **Size Normalization**: Resizes to standard dimensions maintaining aspect ratio
  5. **Quality Validation**: Uses classification model to verify person presence

#### 5. **Classification Model**
- **Purpose**: Validates that extracted silhouettes contain actual people
- **Type**: Image classification neural network
- **Function**: Filters out false positives (non-person objects)
- **Threshold**: Requires >50% confidence for "people" class

### Supporting Technologies

- **Flask**: Web framework for API and web interface
- **Flask-RESTX**: RESTful API with automatic Swagger documentation
- **OpenCV**: Computer vision operations (video processing, image manipulation)
- **PyTorch**: Deep learning framework
- **SQLite**: Database for storing person and video metadata
- **NumPy**: Numerical computations
- **PIL/Pillow**: Image processing

## System Architecture

```
┌─────────────────┐
│   Video Input   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Person Detect  │ (YOLOv5)
│  & Extraction   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  RVM Processing │ (Background Removal)
│  Silhouette Gen │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Preprocessing  │ (Cropping, Normalization)
│  & Validation   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Feature Extract │ (OpenGait)
│  & Encoding     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Similarity Match│ (Distance Calculation)
│  & Ranking      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Recognition    │ (Result with Confidence)
│     Result      │
└─────────────────┘
```

## Installation

### Prerequisites

- Python 3.6 or higher
- CUDA-capable GPU (recommended) or CPU
- pip package manager

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd GaitRecognitionSystem
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: For PyTorch installation with CUDA support, visit [PyTorch Installation Guide](https://pytorch.org/get-started/locally/) and install the appropriate version for your system.

### Step 3: Database Setup

The SQLite database (`db/user_data.db`) will be created automatically on first run. Ensure the `db/` directory exists.

### Step 4: Directory Structure

Ensure the following directories exist (created automatically):
- `data/upload/` - For uploaded videos
- `data/upload/tmp/` - Temporary video storage
- `static/tmp/` - Temporary static files
- `model/gait/datasets/real-pkl-64/` - Processed gait datasets

## Configuration

Edit `config.py` to customize system settings:

```python
conf = {
    "WORK_PATH": os.path.dirname(__file__),
    "CUDA_VISIBLE_DEVICES": "0",  # GPU device ID or "cpu"
    "ALLOWED_EXTENSIONS": {'mp4', 'avi', 'wmv', 'flv', 'mov'},
    "PRE_METHOD": "rvm",  # Person extraction method: "rvm" or "traditional"
    "ext_frame_size_threshold": 800,  # Frame size threshold for extraction
    "cut_img_pixel_threshold": 800,   # Pixel threshold for image cropping
}
```

### Key Configuration Parameters

- **CUDA_VISIBLE_DEVICES**: Set to "0" for GPU 0, "cpu" for CPU-only mode
- **PRE_METHOD**: Choose between "rvm" (recommended) or "traditional" methods
- **ext_frame_size_threshold**: Minimum frame size for person extraction
- **cut_img_pixel_threshold**: Minimum pixel density for valid silhouettes

## Usage

### Starting the Server

```bash
python main.py
```

The server will start on `http://0.0.0.0:5001`

### Web Interface

1. **Registration**:
   - Navigate to `http://localhost:5001`
   - Enter person name
   - Upload a video file
   - System processes and registers the gait pattern

2. **Recognition**:
   - Upload a video file (without name)
   - System processes and matches against registered persons
   - View similarity results and recognition confidence

### API Usage

#### Swagger Documentation

Access API documentation at: `http://localhost:5001/swagger`

#### Register a Person

```bash
curl -X POST "http://localhost:5001/api/gait/register" \
  -F "video=@person_video.mp4" \
  -F "name=John Doe"
```

#### Recognize a Person

```bash
curl -X POST "http://localhost:5001/api/gait/recognize" \
  -F "video=@unknown_video.mp4"
```

#### Response Format

```json
{
  "success": true,
  "data": {
    "similarity_results": {
      "John Doe-abc123": {
        "name": "John Doe",
        "distance": 0.234,
        "similarity": 87.65
      }
    }
  }
}
```

## API Documentation

### Endpoints

#### `POST /api/gait/register`
Register a new person with their gait video.

**Parameters**:
- `video` (file, required): Video file for registration
- `name` (string, required): Person's name

**Response**: Registration status and person details

#### `POST /api/gait/recognize`
Recognize a person from gait video.

**Parameters**:
- `video` (file, required): Video file for recognition

**Response**: Similarity results with confidence scores

#### `GET /api/gait/stream`
Stream video feed with real-time person detection and labeling.

**Response**: Server-Sent Events (SSE) stream with video frames

## Project Structure

```
GaitRecognitionSystem/
├── main.py                 # Flask application and API endpoints
├── config.py               # Configuration settings
├── database.py             # Database operations (SQLite)
├── requirements.txt        # Python dependencies
│
├── util/                   # Utility modules
│   ├── general.py         # General utilities (file operations, MD5)
│   ├── register.py        # Registration and recognition logic
│   └── pretreatment.py    # Image preprocessing and validation
│
├── model/                  # Model implementations
│   ├── person_ext/        # Person extraction models
│   │   └── rvm/          # RVM implementation
│   ├── person_det/        # Person detection models
│   │   └── yolov5/       # YOLOv5 implementation
│   ├── person_cls/        # Person classification models
│   └── gait/             # Gait recognition models
│       └── main.py       # OpenGait main implementation
│
├── templates/              # HTML templates
│   ├── home.html          # Main web interface
│   ├── video.html         # Video results display
│   └── includes/          # Template components
│
├── static/                 # Static files
│   ├── js/               # JavaScript files
│   ├── img/              # Images
│   └── tmp/              # Temporary files
│
├── data/                   # Data storage
│   └── upload/           # Uploaded videos
│
├── db/                     # Database
│   └── user_data.db      # SQLite database
│
└── videos/                 # Sample videos
    ├── registration/      # Registration videos
    └── recognition/       # Recognition test videos
```

## Dependencies

Key dependencies (see `requirements.txt` for complete list):

- **Flask** (>=2.0.2): Web framework
- **Flask-RESTX** (>=1.1.0): RESTful API framework
- **PyTorch** (>=1.10.0): Deep learning framework
- **OpenCV** (>=4.1.1): Computer vision library
- **NumPy** (>=1.18.5): Numerical computing
- **Pillow** (>=7.1.2): Image processing
- **Flask-CORS** (==5.0.0): Cross-origin resource sharing

## Workflow

### Registration Workflow

1. **Video Upload**: User uploads video with person name
2. **MD5 Check**: System checks if video already exists
3. **Person Registration**: Creates/updates person record in database
4. **Video Processing**:
   - Saves video to person's folder
   - Extracts frames using RVM
   - Generates silhouettes
5. **Preprocessing**:
   - Crops and normalizes silhouettes
   - Validates person presence
   - Filters invalid frames
6. **Feature Encoding**:
   - Converts silhouettes to pickle format
   - Stores in datasets folder
7. **Completion**: Registration successful

### Recognition Workflow

1. **Video Upload**: User uploads probe video (no name)
2. **Processing**: Same preprocessing as registration
3. **Feature Extraction**: OpenGait extracts gait features
4. **Database Query**: Retrieves all registered gait features
5. **Similarity Calculation**: 
   - Computes distance between probe and registered features
   - Calculates similarity scores
6. **Ranking**: Sorts results by similarity
7. **Result Display**: Returns top matches with confidence scores

## Technical Details

### Silhouette Processing Details

1. **Pixel Density Check**: 
   - Minimum 10,000 white pixels required
   - Ensures sufficient person data

2. **Vertical Cropping**:
   - Sums pixels along horizontal axis
   - Finds first and last rows exceeding threshold (800 pixels)
   - Crops to person height

3. **Horizontal Centering**:
   - Calculates cumulative sum along vertical axis
   - Finds median point (50% of total pixels)
   - Centers 64-pixel width around median

4. **Resizing**:
   - Maintains aspect ratio
   - Resizes to 64 pixels height
   - Width adjusted proportionally

### Feature Matching

- **Distance Metric**: Euclidean or cosine distance between feature vectors
- **Similarity Score**: Normalized distance converted to percentage
- **Threshold**: 50% similarity for positive identification
- **Ranking**: Results sorted by similarity (highest first)

### Performance Considerations

- **GPU Acceleration**: CUDA support for faster processing
- **Frame Sampling**: Processes every 3rd frame (configurable)
- **Batch Processing**: Handles multiple frames efficiently
- **Caching**: Stores processed features to avoid reprocessing

### Database Schema

**person table**:
- `pid`: Person ID (primary key)
- `pname`: Person name
- `gender`, `age`, `email`, `phone`, `address`: Optional metadata
- `timetag`: Registration timestamp

**video table**:
- `vid`: Video ID (primary key)
- `pid`: Person ID (foreign key)
- `vmd5`: Video MD5 hash
- `vname`: Video filename
- `vpath`: Video file path
- `timetag`: Upload timestamp

## Limitations and Considerations

1. **Video Quality**: Works best with clear, well-lit videos
2. **Viewing Angle**: Side-view videos provide best results
3. **Clothing**: Loose clothing may affect silhouette quality
4. **Background**: Complex backgrounds handled by RVM, but simple backgrounds preferred
5. **Minimum Frames**: Requires at least 5 valid frames for recognition
6. **Processing Time**: Initial processing may take time depending on video length and hardware

## Future Enhancements

- Support for multiple viewing angles
- Real-time video stream processing
- Enhanced accuracy with ensemble methods
- Mobile app integration
- Cloud deployment support
- Advanced analytics and reporting

## License

[Specify your license here]

## Contributors

[Add contributors here]

## Acknowledgments

- OpenGait framework for gait recognition
- RVM (Robust Video Matting) for person extraction
- YOLOv5 for person detection
- All open-source libraries and frameworks used

---

**Note**: This system requires trained models (OpenGait, RVM, YOLOv5) to be present in the `model/` directory. Ensure these models are properly configured before use.

