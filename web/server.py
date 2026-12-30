from pathlib import Path
import sys

from flask import Flask, abort, jsonify, render_template, send_file
from flask_cors import CORS
import numpy as np

WEB_DIR = Path(__file__).resolve().parent
ROOT_DIR = WEB_DIR.parent
SRC_DIR = ROOT_DIR / "src"

for path in (str(ROOT_DIR), str(SRC_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

VEHICLE_DIR = ROOT_DIR / "examples" / "vehicle_cnn"
VEHICLE_TEST_DIR = VEHICLE_DIR / "assets" / "plane-ship-car" / "test"
ALLOWED_VEHICLE_CATEGORIES = frozenset({"airplanes", "ships", "cars"})

app = Flask(__name__, template_folder=str(WEB_DIR), static_folder=str(WEB_DIR / "static"))
CORS(app)

BASE = "/IA/"


def resolve_vehicle_image(category: str, filename: str, base_dir: Path = VEHICLE_TEST_DIR) -> Path:
    """Validate category and filename against path traversal and return resolved file path."""
    if category not in ALLOWED_VEHICLE_CATEGORIES:
        abort(400, description="Invalid vehicle category")
    if not filename or Path(filename).name != filename or filename in {".", ".."}:
        abort(400, description="Invalid filename")

    category_dir = (base_dir / category).resolve()
    candidate = (category_dir / filename).resolve()
    if not candidate.is_relative_to(category_dir):
        abort(400, description="Invalid path")
    if not candidate.is_file():
        abort(404, description="Image not found")
    return candidate


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/numberDetection/<method>", methods=["GET"])
def serve_number_detection_page(method):
    if method == "simple":
        return render_template("numberDetectionSimple.html")
    if method == "convolution":
        return render_template("numberDetectionConvolution.html")
    abort(404, description="Unknown detection method")


@app.route("/numberDetection/<method>/getData", methods=["GET"])
def get_number_detection_data(method):
    if method == "simple":
        import examples.mnist_mlp.numberDetectionTools as simple_tools

        data = simple_tools.getTestData()
        answer = simple_tools.getNetworkAnswer(np.append([], data["data"]))
        return jsonify({"data": data, "agentAnswer": answer.tolist()}), 200
    if method == "convolution":
        import examples.mnist_cnn.numberDetectionTools as conv_tools

        data = conv_tools.getTestData()
        answer = conv_tools.getNetworkAnswer(np.array([data["data"]]))
        return jsonify({
            "data": data,
            "agentAnswer": answer["answer"].tolist(),
            "convolution": answer["convolution"].tolist(),
        }), 200
    abort(404, description="Unknown detection method")


@app.route("/snake", methods=["GET"])
def serve_snake_page():
    return render_template("snake.html")


@app.route("/snake/getData", methods=["GET"])
def get_snake_data():
    import examples.snake.trainSnakeEvoTools as snake_tools

    data = snake_tools.getWholeGameData()
    return jsonify(data), 200


@app.route("/vehiculeDetection", methods=["GET"])
def serve_vehicle_page():
    return render_template("vehiculeDetection.html")


@app.route("/vehiculeDetection/img/<object>/<file>", methods=["GET"])
def get_vehicle_image(object, file):
    image_path = resolve_vehicle_image(object, file)
    return send_file(image_path, mimetype="image/jpeg")


@app.route("/vehiculeDetection/getRandomImage", methods=["GET"])
def get_random_vehicle_image():
    import examples.vehicle_cnn.planeShipCarDetection as vehicle_mod

    category, filename = vehicle_mod.getRandomImage(str(VEHICLE_DIR) + "/")
    return jsonify({"object": category, "file": filename})


@app.route("/vehiculeDetection/getNetworkResult/<object>/<file>", methods=["GET"])
def get_vehicle_network_result(object, file):
    import examples.vehicle_cnn.planeShipCarDetection as vehicle_mod

    image_path = resolve_vehicle_image(object, file)
    return jsonify(vehicle_mod.getNetWorkAnswer(str(image_path)).tolist())


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
