from flask import Flask, request, render_template, jsonify, session, redirect, url_for, flash
import os
import csv
import json
import pickle
import pandas as pd
from datetime import datetime
from time import time, sleep
from functools import wraps
import threading

from map import getMap
from gen_model import genModel

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET', 'dev_secret_key')
UPLOAD_FOLDER = "uploads"
DATASET_FILENAME = "wifi_dataset.csv"
MODEL_PATH = "model/wifi_dataset.pkl"

MEASUREMENTS_CSV_PATH = "wifi_measurements.csv"
DATASET_CSV_PATH = os.path.join(UPLOAD_FOLDER, DATASET_FILENAME)
MEASUREMENTS_HEADER = ["Room label", "Latitude", "Longitude", "Altitude", "BSSID", "RSSI", "Direction", "HeadingDeg", "Timestamp", "DeviceId"]
DATASET_HEADER = ["Room label", "Latitude", "Longitude", "Altitude", "BSSID", "RSSI", "Direction"]

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# In-memory latest sample and synchronization
LATEST_SAMPLE = None
LATEST_TS = 0.0
_latest_lock = threading.Lock()

def set_latest_sample(sample: dict):
    global LATEST_SAMPLE, LATEST_TS
    with _latest_lock:
        LATEST_SAMPLE = sample
        LATEST_TS = time()
    # also persist to disk for inspection
    try:
        with open(os.path.join(UPLOAD_FOLDER, 'last_input.json'), 'w', encoding='utf-8') as f:
            json.dump(sample, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def get_latest_sample():
    with _latest_lock:
        return LATEST_SAMPLE, LATEST_TS


# Training status tracking for background jobs
TRAIN_STATUS = {
    'state': 'idle',   # idle | queued | running | completed | failed
    'progress': 0,
    'message': '',
    'algorithm': None,
    'started_at': None,
    'finished_at': None,
    'error': None
}
_train_lock = threading.Lock()


def _update_train_status(**kwargs):
    with _train_lock:
        TRAIN_STATUS.update(kwargs)


def start_training_in_background(dataset_path, algorithm='knn', algo_params=None):
    """Start training in a background thread and update TRAIN_STATUS via callbacks."""
    if algo_params is None:
        algo_params = {}

    def progress_callback(percent, msg):
        _update_train_status(progress=int(percent), message=msg)

    def worker():
        try:
            _update_train_status(state='running', progress=1, message='Starting training', algorithm=algorithm, started_at=datetime.utcnow().isoformat())
            # call genModel with progress callback
            genModel(dataset_path, algorithm=algorithm, algo_params=algo_params, progress_callback=progress_callback)
            _update_train_status(state='completed', progress=100, message='Training completed', finished_at=datetime.utcnow().isoformat())
        except Exception as e:
            _update_train_status(state='failed', progress=0, message='Training failed', error=str(e), finished_at=datetime.utcnow().isoformat())

    # If already running, return False
    with _train_lock:
        if TRAIN_STATUS.get('state') in ('running', 'queued'):
            return False
        TRAIN_STATUS.update({'state': 'queued', 'progress': 0, 'message': 'Queued', 'algorithm': algorithm, 'error': None, 'started_at': None, 'finished_at': None})

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return True

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api', methods=['GET'])
def api_docs():
    """Serve API documentation page"""
    return render_template('api.html')


@app.route('/accessibility', methods=['GET'])
def accessibility():
    """Serve accessibility guide for blind users"""
    return render_template('accessibility.html')


def role_required(role):
    """Decorator to require a specific role in session (simple default credentials flow)."""
    def decorator(f):
        @wraps(f)
        def wrapped(*args, **kwargs):
            if 'role' not in session:
                # redirect to login and preserve next path
                return redirect(url_for('login', next=request.path, role=role))
            if session.get('role') != role:
                flash('Unauthorized: insufficient privileges', 'danger')
                return redirect(url_for('index'))
            return f(*args, **kwargs)
        return wrapped
    return decorator


@app.route('/login', methods=['GET', 'POST'])
def login():
    """Simple login page for admin/user using default credentials."""
    # default role suggestion from query param
    target_role = request.args.get('role', 'user')
    next_url = request.args.get('next') or url_for('index')

    # default credentials (change in env/secure storage for production)
    default_creds = {
        'admin': 'adminpass',
        'user': 'userpass'
    }

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        role = request.form.get('role', target_role)

        # accept login when username matches role and password matches default
        if username == role and default_creds.get(role) == password:
            session['role'] = role
            session['username'] = username
            flash(f'Logged in as {role}', 'success')
            # redirect users to sensible default pages
            if role == 'admin':
                return redirect(url_for('genmodel'))
            else:
                return redirect(url_for('navigate'))
        else:
            flash('Invalid credentials (use defaults shown on the page)', 'danger')

    return render_template('login.html', role=target_role, default_creds=default_creds)


@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out', 'info')
    return redirect(url_for('index'))


def generate_audio_description(directions):
    """Generate an audio-friendly description of directions."""
    if not directions:
        return "No directions available."
    
    description = "Navigation directions: "
    for i, step in enumerate(directions, 1):
        description += f"Step {i}: {step}. "
    return description


@app.route('/audio-directions', methods=['POST'])
def audio_directions():
    """Generate audio description and return as MP3 or text for TTS."""
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Invalid JSON"}), 400
    
    directions = payload.get("directions", [])
    if not directions:
        return jsonify({"error": "No directions provided"}), 400
    
    # Generate description
    audio_text = generate_audio_description(directions)
    
    # Return text that will be spoken via browser TTS
    return jsonify({
        "status": "ok",
        "audio_text": audio_text,
        "directions_count": len(directions)
    }), 200

@app.route('/upload', methods=['GET', 'POST'])
@role_required('admin')
def upload():
    if request.method == 'POST':
        file = request.files.get('file')
        if file:
            filepath = os.path.join(UPLOAD_FOLDER, DATASET_FILENAME)
            file.save(filepath)
    return render_template('upload.html')


@app.route('/genmodel', methods=['GET', 'POST'])
@role_required('admin')
def genmodel():
    message = None
    error = None
    dataset_path = os.path.join(UPLOAD_FOLDER, DATASET_FILENAME)
    
    if request.method == 'POST':
        # Generate model when form is submitted (start background job)
        chosen_algo = request.form.get('algorithm', 'knn')
        # collect optional algorithm params from form (simple key:value pairs)
        algo_params = {}
        for key in request.form:
            if key.startswith('algo_'):
                algo_params[key.replace('algo_', '')] = request.form.get(key)

        if not os.path.exists(dataset_path):
            error = f"Dataset file not found at {dataset_path}. Please upload a CSV file first."
        else:
            started = start_training_in_background(dataset_path, algorithm=chosen_algo, algo_params=algo_params)
            if started:
                message = f"Training started in background using algorithm: {chosen_algo}. Check status below."
            else:
                error = "A training job is already running. Please wait until it completes."
    
    # Check if dataset exists and model exists
    dataset_exists = os.path.exists(dataset_path)
    model_exists = os.path.exists(MODEL_PATH)
    
    return render_template('genmodel.html', 
                          message=message, 
                          error=error, 
                          dataset_exists=dataset_exists, 
                          model_exists=model_exists,
                          dataset_filename=DATASET_FILENAME)

@app.route('/navigate', methods=['GET', 'POST'])
@role_required('user')
def navigate():
    prediction = None
    destinations = []
    map_image = None
    directions = []

    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        return "Model not generated yet. Please upload dataset and generate the model first."

    # Load model and encoders
    with open(MODEL_PATH, 'rb') as f:
        loaded = pickle.load(f)
    # backward compatible: older pickles had 5 items, new ones have 6 with metadata
    if isinstance(loaded, tuple) and len(loaded) == 6:
        model, bssid_encoder, direction_encoder, room_encoder, room_positions, metadata = loaded
    else:
        model, bssid_encoder, direction_encoder, room_encoder, room_positions = loaded

    destinations = sorted(room_encoder.classes_.tolist())

    if request.method == 'POST':
        input_json = request.form.get('json_input')
        destination = request.form.get('destination')

        if input_json:
            try:
                input_data = json.loads(input_json)
                input_df = pd.DataFrame([input_data])

                bssid = input_df['BSSID'].iloc[0]
                direction = input_df['Direction'].iloc[0]

                if bssid not in bssid_encoder.classes_:
                    prediction = "Unknown BSSID: cannot predict"
                elif direction not in direction_encoder.classes_:
                    prediction = "Unknown Direction: cannot predict"
                else:
                    input_df['BSSID_encoded'] = bssid_encoder.transform([bssid])
                    input_df['Direction_encoded'] = direction_encoder.transform([direction])
                    features = ['RSSI', 'BSSID_encoded', 'Latitude', 'Longitude', 'Altitude', 'Direction_encoded']

                    prediction_encoded = model.predict(input_df[features])[0]
                    prediction = room_encoder.inverse_transform([prediction_encoded])[0]

                if destination and prediction not in ["Unknown BSSID: cannot predict", "Unknown Direction: cannot predict"]:
                    # Call getMap with enhanced visualization parameters
                    result = getMap(prediction, destination,
                                   halo_color_default='cyan',
                                   main_color_default='lime',
                                   halo_width=8,
                                   main_width=4,
                                   show_arrows=True,
                                   arrow_scale=1.5,
                                   arrows_per_segment=3,
                                   show_step_markers=True)
                    map_image = result.get("map_image")
                    highres_map = result.get("highres_map")
                    directions = result.get("directions", [])
            
                    

            except Exception as e:
                prediction = f"Error processing input: {str(e)}"

    return render_template('navigate.html', prediction=prediction, destinations=destinations, map_image=map_image, highres_map=highres_map if 'highres_map' in locals() else None, directions=directions)


@app.route('/full-navigate', methods=['GET'])
@role_required('user')
def full_navigate():
    # Load model to get room list
    if not os.path.exists(MODEL_PATH):
        return "Model not generated yet. Please upload dataset and generate the model first."
    with open(MODEL_PATH, 'rb') as f:
        loaded = pickle.load(f)
    if isinstance(loaded, tuple) and len(loaded) == 6:
        model, bssid_encoder, direction_encoder, room_encoder, room_positions, metadata = loaded
    else:
        model, bssid_encoder, direction_encoder, room_encoder, room_positions = loaded

    rooms = sorted(room_encoder.classes_.tolist())
    # compute simple hotspot positions as percentages based on lat/lon bounding box
    # room_positions expected as dict: {room: {'Latitude':..., 'Longitude':..., 'Altitude':...}, ...}
    hotspots = {}
    try:
        coords = []
        room_coords = {}
        for r, v in room_positions.items():
            # support either dict or sequence
            if isinstance(v, dict):
                lat = float(v.get('Latitude', v.get('lat', 0)))
                lon = float(v.get('Longitude', v.get('lon', 0)))
                alt = float(v.get('Altitude', v.get('alt', 0)))
            else:
                # assume sequence [lat, lon, alt]
                lat = float(v[0])
                lon = float(v[1])
                alt = float(v[2]) if len(v) > 2 else 0.0
            coords.append((r, lat, lon))
            room_coords[r] = {'Latitude': lat, 'Longitude': lon, 'Altitude': alt}

        if coords:
            lats = [c[1] for c in coords]
            lons = [c[2] for c in coords]
            min_lat, max_lat = min(lats), max(lats)
            min_lon, max_lon = min(lons), max(lons)
            lat_span = max_lat - min_lat if max_lat != min_lat else 1e-6
            lon_span = max_lon - min_lon if max_lon != min_lon else 1e-6

            for r, lat, lon in coords:
                x_pct = (lat - min_lat) / lat_span
                y_pct = (lon - min_lon) / lon_span
                # CSS top needs inverted y because image origin is top-left
                top_pct = (1.0 - y_pct) * 100.0
                left_pct = x_pct * 100.0
                hotspots[r] = {'left_pct': round(left_pct, 2), 'top_pct': round(top_pct, 2)}
    except Exception:
        hotspots = {}

    return render_template('full_navigate.html', rooms=rooms, hotspots=hotspots, room_coords=room_coords)


@app.route('/training-status', methods=['GET'])
@role_required('admin')
def training_status():
    with _train_lock:
        return jsonify(TRAIN_STATUS), 200


def append_row(row, csv_path=MEASUREMENTS_CSV_PATH, header=MEASUREMENTS_HEADER):
    """Append a dict row to a CSV file, creating it with header if needed."""
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not exists:
            writer.writeheader()
        writer.writerow(row)

        # If the row contains the core wifi fields, update latest sample for clients
        sample_keys = {"BSSID", "RSSI", "Latitude", "Longitude", "Altitude", "Direction"}
        if sample_keys.issubset(set(row.keys())):
            # normalize sample to expected format
            sample = {k: row[k] for k in ["RSSI", "BSSID", "Latitude", "Longitude", "Altitude", "Direction"]}
            set_latest_sample(sample)


def append_dataset_row(row):
    """Append a record to the dataset CSV using the dataset header."""
    append_row(row, csv_path=DATASET_CSV_PATH, header=DATASET_HEADER)


# Live navigation state (stores active navigation sessions)
LIVE_NAVIGATION = {}
_nav_lock = threading.Lock()


def get_live_navigation(session_id):
    """Retrieve live navigation state for a session."""
    with _nav_lock:
        return LIVE_NAVIGATION.get(session_id, {})


def update_live_navigation(session_id, **kwargs):
    """Update live navigation state for a session."""
    with _nav_lock:
        if session_id not in LIVE_NAVIGATION:
            LIVE_NAVIGATION[session_id] = {'path': [], 'destination': None, 'current_location': None, 'start_time': datetime.utcnow().isoformat()}
        LIVE_NAVIGATION[session_id].update(kwargs)
        LIVE_NAVIGATION[session_id]['last_update'] = datetime.utcnow().isoformat()


@app.route('/live-navigate', methods=['POST'])
@role_required('user')
def live_navigate():
    """Start a live navigation session.
    
    Expected JSON:
    {
        "start_location": "Room21",
        "destination": "Room45"
    }
    """
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Invalid JSON"}), 400

    start_location = payload.get('start_location')
    destination = payload.get('destination')

    if not start_location or not destination:
        return jsonify({"error": "Missing start_location or destination"}), 400

    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        return jsonify({"error": "Model not generated yet"}), 400

    # Load model
    with open(MODEL_PATH, 'rb') as f:
        loaded = pickle.load(f)
    if isinstance(loaded, tuple) and len(loaded) == 6:
        model, bssid_encoder, direction_encoder, room_encoder, room_positions, metadata = loaded
    else:
        model, bssid_encoder, direction_encoder, room_encoder, room_positions = loaded

    # Compute path
    result = getMap(start_location, destination,
                   halo_color_default='cyan',
                   main_color_default='lime',
                   halo_width=8,
                   main_width=4,
                   show_arrows=True,
                   arrow_scale=1.5,
                   arrows_per_segment=3,
                   show_step_markers=True)

    # Generate session ID and store navigation state
    session_id = f"nav_{int(time())}"
    update_live_navigation(session_id, 
                          path=result.get('directions', []),
                          destination=destination,
                          current_location=start_location,
                          map_image=result.get('map_image'),
                          highres_map=result.get('highres_map'),
                          breadcrumb=[start_location])

    return jsonify({
        "status": "ok",
        "session_id": session_id,
        "path": result.get('directions', []),
        "map_image": result.get('map_image'),
        "highres_map": result.get('highres_map'),
        "building_type": result.get('building_type'),
        "floors": result.get('floors')
    }), 200


@app.route('/live-location-update', methods=['POST'])
@role_required('user')
def live_location_update():
    """Update current location during live navigation.
    
    Expected JSON:
    {
        "session_id": "nav_xxxxx",
        "input_data": {
            "BSSID": "AP_MAIN",
            "RSSI": -32,
            "Latitude": 17.4451,
            "Longitude": 78.348,
            "Altitude": 6,
            "Direction": "East"
        }
    }
    """
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Invalid JSON"}), 400

    session_id = payload.get('session_id')
    input_data = payload.get('input_data', {})

    if not session_id or not input_data:
        return jsonify({"error": "Missing session_id or input_data"}), 400

    nav_state = get_live_navigation(session_id)
    if not nav_state:
        return jsonify({"error": "Invalid session_id"}), 400

    # Load model to predict current location
    if not os.path.exists(MODEL_PATH):
        return jsonify({"error": "Model not available"}), 400

    with open(MODEL_PATH, 'rb') as f:
        loaded = pickle.load(f)
    if isinstance(loaded, tuple) and len(loaded) == 6:
        model, bssid_encoder, direction_encoder, room_encoder, room_positions, metadata = loaded
    else:
        model, bssid_encoder, direction_encoder, room_encoder, room_positions = loaded

    try:
        input_df = pd.DataFrame([input_data])
        bssid = input_df['BSSID'].iloc[0]
        direction = input_df['Direction'].iloc[0]

        if bssid not in bssid_encoder.classes_ or direction not in direction_encoder.classes_:
            return jsonify({"error": "Unknown BSSID or Direction"}), 400

        input_df['BSSID_encoded'] = bssid_encoder.transform([bssid])
        input_df['Direction_encoded'] = direction_encoder.transform([direction])
        features = ['RSSI', 'BSSID_encoded', 'Latitude', 'Longitude', 'Altitude', 'Direction_encoded']

        prediction_encoded = model.predict(input_df[features])[0]
        predicted_location = room_encoder.inverse_transform([prediction_encoded])[0]

        # Update navigation state
        breadcrumb = nav_state.get('breadcrumb', [])
        if predicted_location not in breadcrumb:
            breadcrumb.append(predicted_location)
        
        update_live_navigation(session_id,
                              current_location=predicted_location,
                              breadcrumb=breadcrumb,
                              last_prediction=input_data)

        # Determine next step (simple: find next waypoint in path)
        path = nav_state.get('path', [])
        next_step = None
        current_idx = -1
        for i, step_desc in enumerate(path):
            # Try to extract room name from step description
            for part in step_desc.split():
                if part.startswith('Room') or part.startswith('Corridor') or part.startswith('Lift'):
                    if part == predicted_location:
                        current_idx = i
                    break
        
        if current_idx >= 0 and current_idx < len(path) - 1:
            next_step = path[current_idx + 1]

        return jsonify({
            "status": "ok",
            "predicted_location": predicted_location,
            "breadcrumb": breadcrumb,
            "next_step": next_step,
            "distance_to_destination": len(breadcrumb) - 1
        }), 200

    except Exception as e:
        return jsonify({"error": f"Prediction error: {str(e)}"}), 400


@app.route('/live-navigation-state/<session_id>', methods=['GET'])
@role_required('user')
def live_navigation_state(session_id):
    """Retrieve current live navigation state."""
    nav_state = get_live_navigation(session_id)
    if not nav_state:
        return jsonify({"error": "Invalid session_id"}), 404

    return jsonify({
        "status": "ok",
        "session_id": session_id,
        "current_location": nav_state.get('current_location'),
        "destination": nav_state.get('destination'),
        "path": nav_state.get('path', []),
        "breadcrumb": nav_state.get('breadcrumb', []),
        "map_image": nav_state.get('map_image'),
        "highres_map": nav_state.get('highres_map'),
        "last_update": nav_state.get('last_update')
    }), 200

    sample, ts = get_latest_sample()
    if sample is None:
        return jsonify({}), 204
    return jsonify({"sample": sample, "ts": ts}), 200


# Server-Sent Events stream for pushing updates when latest sample changes
@app.route('/stream')
def stream():
    def event_stream(last_ts=0.0):
        current_ts = last_ts
        while True:
            sample, ts = get_latest_sample()
            if sample is not None and ts > current_ts:
                payload = json.dumps(sample, ensure_ascii=False)
                yield f"data: {payload}\n\n"
                current_ts = ts
            sleep(1)

    return app.response_class(event_stream(), mimetype='text/event-stream')

@app.post("/collect")
def collect():
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Invalid JSON"}), 400

    row = {
        "Room label": payload.get("room_label", ""),
        "Latitude": payload.get("latitude"),
        "Longitude": payload.get("longitude"),
        "Altitude": payload.get("altitude", 0),
        "BSSID": payload.get("bssid", ""),
        "RSSI": payload.get("rssi", ""),
        "Direction": payload.get("direction", ""),
        "HeadingDeg": payload.get("heading_deg", ""),
        "Timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "DeviceId": payload.get("device_id", "")
    }
    append_row(row)
    return jsonify({"status": "ok", "saved": row}), 200


@app.post("/add-wifi-record")
def add_wifi_record():
    """
    POST endpoint to receive JSON input with wifi dataset fields and append to wifi_dataset.csv
    Expected JSON fields: room_label, latitude, longitude, altitude, bssid, rssi, direction
    """
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Invalid JSON"}), 400

    # Validate required fields
    required_fields = ["room_label", "latitude", "longitude", "altitude", "bssid", "rssi", "direction"]
    missing_fields = [field for field in required_fields if field not in payload or payload[field] is None]
    
    if missing_fields:
        return jsonify({"error": f"Missing required fields: {', '.join(missing_fields)}"}), 400

    dataset_row = {
        "Room label": payload.get("room_label"),
        "Latitude": payload.get("latitude"),
        "Longitude": payload.get("longitude"),
        "Altitude": payload.get("altitude"),
        "BSSID": payload.get("bssid"),
        "RSSI": payload.get("rssi"),
        "Direction": payload.get("direction")
    }
    
    try:
        append_dataset_row(dataset_row)
        return jsonify({"status": "ok", "message": "Record added to wifi_dataset.csv", "saved": dataset_row}), 201
    except Exception as e:
        return jsonify({"error": f"Failed to save record: {str(e)}"}), 500


if __name__ == '__main__':
    app.run(debug=True)
