# Gait Recognition System - Detailed Code Walkthrough

This document provides a **line-by-line** and **block-by-block** explanation of the core files in the Gait Recognition System.

---

## 1. `main.py` (The Entry Point)

This file sets up the web server and the API endpoints.

**Lines 1-10: Imports**
*   `os`, `sys`: Used for file system paths and system environments.
*   `config`, `base64`, `json`, `io`, `PIL`, `numpy`: Standard libraries for data handling and image processing.
*   `flask_restx`: Used to create the Swagger API documentation and REST endpoints.
*   `flask_cors`: Enables Cross-Origin Resource Sharing (allows frontend to call API from a different port).

**Lines 12-16: Configuration Setup**
*   Loads `WORK_PATH` from the `conf` dictionary.
*   Sets `os.environ["CUDA_VISIBLE_DEVICES"]` to tell PyTorch which GPU to use (defined in `config.py`).

**Lines 19-21: Internal Imports**
*   Imports core logic functions like `register`, `run_opengait` from the `util` package.
*   `Flask`, `current_app`, etc., are imported for the web framework.

**Lines 24-37: App Initialization**
*   `app = Flask(__name__)`: Creates the Flask application instance.
*   `web = Blueprint(...)`: Creates a blueprint for standard web pages (HTML), separating them from the API logic.
*   `CORS(app)`: Allows external domains/ports to access this server.
*   `Api(...)`: Initializes the Swagger API system at `/api`, performing documentation at `/swagger`.
*   `app.secret_key`: Necessary for session management and `flash` messages.

**Lines 41-56: Request Arguments (Parsers)**
*   `register_parser`: Defines arguments for the **Register** API. It expects a file (`video`) and a string (`name`).
*   `register_response`: Defines the JSON structure returned on success (success boolean, message, data object).

**Lines 70-89: Web Route `/upload`**
*   Handles the form submission from the web UI (`home.html`).
*   Inside `upload_file()`:
    *   `secure_filename(...)`: Sanitizes the input name.
    *   `request.files['regFile']`: Gets the uploaded video.
    *   `register(person_name, vid_file)`: Calls the utility function to process the video.
    *   `flash(...)`: Shows a success/error message on the UI.

**Lines 94-127: Web Route `/recognition`**
*   Handles the recognition form submission.
*   Calls `register("", vid_file)` (empty name means it's a probe/unknown person).
*   If successful, it creates paths for temporary images (`cut_img`) and renders `video.html` to show the results.

**Lines 134-138: `/get_similarity`**
*   This generic route returns a Server-Sent Event (SSE) stream by calling `run_opengait()`. This performs the actual comparison and streams the results back to the browser in real-time.

**Lines 151-195: API Resource `GaitRegister`**
*   `@ns.route('/register')`: Defines the API URL.
*   `post(self)`: The method receiving the POST request.
*   **Checks**: Validates if `video` and `name` are present.
*   **Action**: Calls `register(...)`.
*   **Return**: JSON response with success status and filename.

**Lines 196-266: API Resource `GaitRecognize`**
*   `@ns.route('/recognize')`: API endpoint for identification.
*   **Action**: Calls `register("", vid_file)` to process the unknown video.
*   **Logic (Lines 226-240)**:
    *   Encodes result images to **Base64** so they can be securely transmitted in the JSON response logic.
    *   Calls `run_opengait()` and parses the generator output to build a clean JSON list of matches (`cleaned_results`).
    *   Returns the name of the person and the similarity percentage.

---

## 2. `database.py` (Data Management)

Handles all SQLite interactions.

**Lines 17-27: `get_db()`**
*   Connects to `db/user_data.db`. Returns the database connection object and cursor.

**Lines 41-58: `person_register(person_name, vid, vmd5, vname)`**
*   **Logic**:
    *   If `person_name` is empty, it treats the user as "probe" (unknown user for recognition).
    *   `get_pid_from_name(...)`: Checks if this person already exists in the DB.
    *   If exists: Returns existing ID (`pid`).
    *   If new: Calls `create_person_data` to insert a new record and `create_person_folder` to make the directory structure.
    *   Finally calls `create_video_data` to link the video file to this person.

**Lines 80-91: `create_person_folder(pid)`**
*   Creates the physical folder structure for a user:
    *   `/data/upload/{pid}/video`: User's raw videos.
    *   `/data/upload/{pid}/image`: Extracted frames.
    *   `/data/upload/{pid}/silhouette`: Binary black/white masks.
    *   `/data/upload/{pid}/pkl`: Feature vectors.

**Lines 149-163: `create_video_data(...)`**
*   Executes `INSERT INTO video ...` to store the video hash (MD5), path, and associated Person ID (`pid`).

---

## 3. `util/register.py` (The Core Logic)

Connects the inputs to the AI models.

**Lines 38-117: `register(person_name, vid_file)`**
1.  **Cleanup**: Deletes temporary folders (`tmp`) to ensure a clean state.
2.  **Save/Hash**:
    *   Saves the uploaded file to a tmp path.
    *   `md5_file(...)`: Calculates MD5 hash of the video.
    *   `md5_exists(...)`: Checks DB to see if this exact video was already processed (avoids re-processing).
3.  **Processing (Lines 76-85)**:
    *   `person_register(...)`: Gets/Creates the Person ID.
    *   **Phase 1 - Extraction**: Calls `person_ext_rvm(...)`. This runs the Robust Video Matting AI to remove the background.
    *   **Phase 2 - Formatting**: Calls `imgs_to_pickle(...)` to convert the images into the `.pkl` format required by the OpenGait model.

**Lines 120-147: `run_opengait()`**
*   This is a generator function (used for streaming).
*   Calls `opengait_main()`. This is the Deep Learning inference engine that compares the new `.pkl` features against all `.pkl` files in the database.
*   **Loop**: Iterates through results.
*   `person_label.append(...)`: If a match > 50% is found, it adds the label to a global list (used for video tagging).

**Lines 150-177: `get_video_frame()`**
*   Reads the uploaded video frame-by-frame using `cv2.VideoCapture`.
*   **Detection**: Calls `yolov5_detect_person(frame, label)`. This draws a bounding box around the person and puts their name (if recognized) on the box.
*   **Yield**: Returns the frame as a JPEG byte stream for the browser `<img>` tag to display.

---

## 4. `util/pretreatment.py` (Image Algorithms)

Handles the math of cutting and normalizing images.

**Lines 22-30: `is_people(img)`**
*   Uses a classification model (`classfication.detect_image`).
*   Checks if the object in the silhouette is actually a person (probability > 0.5). If it's just noise or a tree, it returns False.

**Lines 33-99: `imgs_to_pickle(...)`**
*   Iterates through all silhouette images generated by RVM.
*   For each image:
    1.  Reads it in grayscale.
    2.  Calls `cut_img(...)` to normalize it.
    3.  Calls `is_people(...)` to validate it.
    4.  Resizes it to fit `opt.img_size` (64px).
    5.  Adds to a list.
*   **Pickle**: Saves the final list of valid frames as a `.pkl` file.

**Lines 102-142: `cut_img(img, ...)`**
*   **Line 105**: Checks pixel sum. If < 10,000 pixels are white, the image is "empty" and discarded.
*   **Lines 110-113 (Vertical Cut)**: Finds the top-most and bottom-most row with data to crop height.
*   **Lines 121-127 (Centering)**: Calculates the center of mass (median of the pixel sum) to find the person's horizontal center.
*   **Lines 133-141**: Crops a box of fixed width around that center point. This ensures the person is always in the middle of the frame, which is crucial for Gait Recognition correctness.
