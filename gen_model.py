import os
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

MODEL_PATH = 'model/wifi_dataset.pkl'
os.makedirs('model', exist_ok=True)

# mapping of available algorithms to module paths
ALGORITHM_MODULES = {
    'knn': 'model_algorithms.knn',
    'random_forest': 'model_algorithms.random_forest',
    'svc': 'model_algorithms.svc'
}


def genModel(filepath, algorithm='knn', algo_params=None, progress_callback=None):
    """Generate and save a model using the chosen algorithm.

    - filepath: CSV dataset path
    - algorithm: one of keys in ALGORITHM_MODULES
    - algo_params: dict of extra params forwarded to the trainer
    """
    if algo_params is None:
        algo_params = {}

    if algorithm not in ALGORITHM_MODULES:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    # Load dataset
    if progress_callback:
        progress_callback(5, 'Loading dataset')
    df = pd.read_csv(filepath)

    if progress_callback:
        progress_callback(15, 'Encoding categorical fields')

    # Encode categorical features
    bssid_encoder = LabelEncoder()
    direction_encoder = LabelEncoder()
    room_encoder = LabelEncoder()

    df['BSSID_encoded'] = bssid_encoder.fit_transform(df['BSSID'])
    df['Direction_encoded'] = direction_encoder.fit_transform(df['Direction'])
    df['Room_encoded'] = room_encoder.fit_transform(df['Room label'])

    # Features and target
    X = df[['RSSI', 'BSSID_encoded', 'Latitude', 'Longitude', 'Altitude', 'Direction_encoded']]
    y = df['Room_encoded']

    # Train/test split
    if progress_callback:
        progress_callback(30, 'Splitting dataset')
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Dynamically import the selected algorithm trainer and call its train() function
    if progress_callback:
        progress_callback(45, f'Initializing training ({algorithm})')
    mod_path = ALGORITHM_MODULES[algorithm]
    module = __import__(mod_path, fromlist=['train'])
    trainer = getattr(module, 'train')
    model = trainer(X_train, y_train, **(algo_params or {}))

    if progress_callback:
        progress_callback(80, 'Training complete, preparing to save model')

    # Save room coordinates for map generation
    room_positions = df.groupby('Room label')[['Latitude', 'Longitude', 'Altitude']].mean().to_dict('index')

    # Save model and encoders along with room positions and metadata
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump((model, bssid_encoder, direction_encoder, room_encoder, room_positions, {'algorithm': algorithm, 'algo_params': algo_params}), f)

    if progress_callback:
        progress_callback(100, 'Model saved')


