
from pathlib import Path
import json
import numpy as np
from keras.models import load_model
from keras.layers import Dense, InputLayer

BASE_DIR = Path(__file__).resolve().parent

model = load_model(
    BASE_DIR / "model2.h5",
    compile=False
)

labels = np.load(
    BASE_DIR / "labels2.npy",
    allow_pickle=False
)

web_dir = BASE_DIR / "web"
web_dir.mkdir(exist_ok=True)

layers = []

for layer in model.layers:

    if isinstance(layer, InputLayer):
        continue

    if not isinstance(layer, Dense):
        raise ValueError(
            f"Unsupported layer: {layer.name}"
        )

    weights, biases = layer.get_weights()

    layers.append({
        "name": layer.name,
        "weights": weights.tolist(),
        "biases": biases.tolist(),
        "activation": layer.get_config()["activation"]
    })

model_data = {
    "input_size": int(model.input_shape[-1]),
    "labels": labels.tolist(),
    "layers": layers
}

output = web_dir / "model.json"

with open(output, "w", encoding="utf-8") as file:
    json.dump(model_data, file, allow_nan=False)

print("Web model exported successfully.")
print("Input features:", model_data["input_size"])
print("Pose classes:", len(labels))
print("Neural network layers:", len(layers))
print("Saved to:", output)
