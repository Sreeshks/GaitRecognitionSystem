# Gait Recognition System - Detailed Code Breakdown

This document provides a comprehensive, line-by-line explanation of the codebase, including the source code snippets for context.

---

## 📂 Root Directory

### 📄 `main.py`
This is the application's entry point, running the Flask web server and the REST API.

#### **Lines 1-10: Imports**
Sets up the environment and imports necessary Flask and data handling libraries.
```python
import os
import sys
from config import conf
from base64 import b64encode
import json
import io
from PIL import Image
import numpy as np
from flask_restx import Api, Resource, fields
from flask_cors import CORS
```

#### **Lines 12-16: Configuration**
Loads the configuration and restricts the application to specific GPU devices.
```python
print(f"{conf=}")
WORK_PATH = conf['WORK_PATH']
sys.path.append(WORK_PATH)
os.environ["CUDA_VISIBLE_DEVICES"] = conf["CUDA_VISIBLE_DEVICES"]
```

#### **Lines 24-33: App Initialization**
Initializes Flask, enables CORS for cross-origin requests, and sets up the Swagger API documentation.
```python
app = Flask(__name__)
web = Blueprint('web', __name__)
CORS(app)

# Initialize API with prefix to avoid conflicts
api = Api(app, version='1.0', 
          title='Gait Recognition API',
          description='API documentation for Gait Recognition System',
          prefix='/api',  # Add prefix
          doc='/swagger')    # Keep swagger UI path
```

#### **Lines 41-56: API Parsers & Models**
Defines what the API expects (Video File + Name) and what it returns (JSON structure).
```python
register_parser = api.parser()
register_parser.add_argument('video', location='files',
                         type='FileStorage', required=True,
                         help='Video file for gait registration')
register_parser.add_argument('name', location='form', type=str, required=False,
                         help='Person name for registration')

register_response = api.model('RegisterResponse', {
    'success': fields.Boolean(description='Operation success status'),
    'message': fields.String(description='Response message'),
    # ... nested fields ...
})
```

#### **Lines 94-102: Recognition Route Logic**
Handling the web form for recognition. It processes the file as a "probe" (unknown user).
```python
@web.route('/recognition', methods=['GET', 'POST'])
def gait_recognition():
    try:
        if request.method == 'POST':
            tag = False
            person_name = ""
            vid_file = request.files['recFile']
            if vid_file and allowed_file(vid_file.filename):
                tag, message = register(person_name, vid_file)
```

#### **Lines 151-178: API Register Class**
The REST API endpoint for registering a user. It validates inputs and calls the core `register` function.
```python
@ns.route('/register')  
class GaitRegister(Resource):
    @ns.expect(register_parser)
    def post(self):
        # ... validation checks ...
        if not allowed_file(vid_file.filename):
            return {'success': False, 'message': 'Invalid video format'}, 400

        # Process registration
        tag, message = register(person_name, vid_file)
```

---

### 📄 `database.py`
Handles all interactions with the SQLite database (`db/user_data.db`).

#### **Lines 17-24: Database Connection**
Connects to the SQLite file and returns the connection objects.
```python
def get_db():
    """
    Get database connection and cursor
    """
    try:
        db = sqlite3.connect(DATABASE)
        cur = db.cursor()
        return db, cur
    except Exception as error:
        print(error)
```

#### **Lines 41-54: Person Registration Logic**
Checks if a person exists; if not, creates a new entry and generates their folder structure.
```python
def person_register(person_name, vid, vmd5, vname):
    if person_name == "":
        pid = "probe"
        create_person_folder(pid)
        return True, pid

    # Check if person exists
    if pid := get_pid_from_name(person_name):
        tag = False
        print(f"\t {person_name} exists, {pid=}.")
    else:  # Person not registered
        tag = True
        pid = create_person_data(person_name)
        create_person_folder(pid)
```

---

### 📄 `config.py`
Central configuration file.

#### **Lines 3-14: Configuration Dictionary**
Defines system constants like paths, hardware flags, and processing thresholds.
```python
conf = {
    "WORK_PATH": os.path.dirname(__file__),
    "CUDA_VISIBLE_DEVICES": "0",  # "0,1" "cpu"
    "ALLOWED_EXTENSIONS": {'mp4', 'avi', 'wmv', 'flv', 'mov'},
    "PRE_METHOD": "rvm",  # "traditional"
    "ext_frame_size_threshold": 800,
    "cut_img_pixel_threshold": 800,
}
```

---

## 📂 `util/` Directory

### 📄 `util/register.py`
The "Brain" of the operation. Orchestrates flow between Web, DB, and AI.

#### **Lines 38-51: `register` Function - Setup**
Cleans temp folders, saves the uploaded video, and calculates MD5 hash.
```python
def register(person_name, vid_file):
    del_file(TMP_FOLDER)
    # ... cleanup ...
    
    filename = secure_filename(vid_file.filename)
    video_tmp_path = os.path.sep.join([TMP_FOLDER, filename])
    vid_file.stream.seek(0)
    vid_file.save(video_tmp_path)
    vid, vmd5 = md5_file(video_tmp_path)
```

#### **Lines 76-81: `register` Function - Processing**
Calls the RVM model to extract silhouettes, then converts them to pickle format for the Gait Model.
```python
            if pre_method == "rvm":
                person_ext_rvm(vid, video_save_path, person_folder, frame_size_threshold)
                t3 = time_sync()

                save_cut_img = True if pid == "probe" else False
                frame_nums = imgs_to_pickle(vid, person_folder, save_cut_img, pixel_threshold)
```

#### **Lines 120-137: `run_opengait`**
Executes the deep learning recognition and prints/streams results.
```python
def run_opengait():
    print()
    t1 = time_sync()
    print("Recognition Start.")
    
    res = opengait_main()
    
    for i in res:
        for j in list(res[i]):
            vid = j.split("-")[-1]
            pname = get_pname_from_vid(vid)
            print("\t {0:12}\t{1:8}\t{2:5.3f}\t{3:6.3f}%".format(pname, vid, res[i][j]["dist"], res[i][j]["similarity"] * 100))
```

#### **Lines 150-166: `get_video_frame`**
Generates video frames with bounding boxes for the live feed.
```python
def get_video_frame():
    # ... load video ...
    while video.isOpened():
        ret, frame = video.read()
        if not ret:
            break

        if not label and person_label:
            label = person_label.pop(0)

        frame = yolov5_detect_person(frame, label)
```

---

### 📄 `util/pretreatment.py`
Preprocessing logic: Cropping, centering, and validating silhouettes.

#### **Lines 22-30: `is_people`**
Uses MobileNet to check if the silhouette is actually a human.
```python
def is_people(img):
    if opt.is_people:
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        class_name, probability = classfication.detect_image(img)
        if class_name == 'people' and probability > 0.5:
            return True
        else:
            return False
    return True
```

#### **Lines 102-113: `cut_img` - Cropping**
Removes empty space from the top and bottom of the image.
```python
def cut_img(img, img_size, frame_name, pixel_threshold=0):
    # Check if image has enough data
    if img is None or img.sum() <= 10000:
        return None

    # Get the top and bottom point
    y = img.sum(axis=1)
    y_top = (y > pixel_threshold).argmax(axis=0)
    y_btm = (y > pixel_threshold).cumsum(axis=0).argmax(axis=0)
    img = img[y_top:y_btm + 1, :]
```

#### **Lines 120-128: `cut_img` - Centering**
Calculates the horizontal center of mass to recenter the person.
```python
    # Get the median of x axis and regard it as the x center of the person.
    sum_point = img.sum()
    sum_column = img.sum(axis=0).cumsum()
    x_center = -1
    for i in range(sum_column.size):
        if sum_column[i] > sum_point / 2:
            x_center = i
            break
```

---

## 📂 `model/` Directory

### 📄 `model/person_det/yolov5/detect_person.py`
Uses YOLOv5 to detect people in frames.

#### **Lines 9-15: Model Loading**
Loads the custom YOLOv5 model and sets filters for "Person" class (Class 0).
```python
model = custom("model/person_det/yolov5/yolov5s.pt")  # Load Custom yolov5 Model

# Set Model Settings
model.conf = 0.80  # confidence threshold (0-1)
model.classes = [0]  # filter by person class
```

#### **Lines 18-30: Detection Logic**
Runs inference and renders bounding boxes.
```python
def yolov5_detect_person(img, label):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = model(img_rgb, size=640)

    # labels : True -> YOLOv5 original label; '' -> no label ; str -> str label
    img_bgr = cv2.cvtColor(results.render(labels=label)[0], cv2.COLOR_RGB2BGR)

    return img_bgr
```

### 📄 `model/person_ext/rvm/person_ext.py`
Uses Robust Video Matting (RVM) to extract binary silhouettes.

#### **Lines 22-24: Load RVM Model**
Loads the MobileNetV3-based matting network.
```python
	# load mobilenetv3 model
	model = MattingNetwork('mobilenetv3').eval().to(device)
	model_path = os.path.sep.join([os.path.dirname(__file__), "work", "checkpoint", "rvm_mobilenetv3.pth"])
	model.load_state_dict(torch.load(model_path))
```

#### **Lines 41-53: Convert Video**
Runs the video conversion process to output a PNG sequence.
```python
	# output png_sequence
	convert_video(
		model,
		input_source=input_path,
		input_resize=input_resize,
		output_type='png_sequence',
		output_background='default',
        # ... output paths ...
		output_composition=image_path,
		output_alpha=silhouette_path,
	)
```
