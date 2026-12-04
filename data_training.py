
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Sequential

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets"
OUTPUT_DIR = BASE_DIR / "temp" / "retrained"

np.random.seed(42)
tf.random.set_seed(42)


def main():

    X = []
    y = []
    labels = []

    # Load training datasets
    files = sorted(DATASET_DIR.glob("*.npy"))

    if len(files) < 2:
        raise ValueError("At least two pose datasets are required.")

    for index, file in enumerate(files):

        data = np.load(file, allow_pickle=False)

        if (
            data.ndim != 2
            or data.shape[1] != 66
            or len(data) < 2
            or not np.isfinite(data).all()
        ):
            raise ValueError(f"Invalid dataset: {file.name}")

        labels.append(file.stem)

        X.append(data)
        y.append(np.full(len(data), index))

        print(f"Loaded: {file.stem} - {len(data)} samples")

    X = np.concatenate(X).astype(np.float32)
    y = np.concatenate(y).astype(np.int32)

    # Shuffle training data
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]

    print("Total samples:", len(X))
    print("Total pose classes:", len(labels))
    print("Input features:", X.shape[1])

    # Build neural network
    model = Sequential([
        Input(shape=(66,)),
        Dense(128, activation="tanh"),
        Dense(64, activation="tanh"),
        Dense(len(labels), activation="softmax")
    ])

    model.compile(
        optimizer="rmsprop",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    # Train model
    model.fit(
        X,
        y,
        epochs=80,
        batch_size=32,
        validation_split=0.2
    )

    # Save separately to protect the existing model
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model.save(OUTPUT_DIR / "model2.h5")
    np.save(OUTPUT_DIR / "labels2.npy", np.array(labels))

    print("Model training completed successfully.")
    print("Saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
