import io
from pathlib import Path
import sys
import time

from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory
from flask_cors import CORS
import numpy as np

WEB_DIR = Path(__file__).resolve().parent
DIST_DIR = WEB_DIR / "dist"
ROOT_DIR = WEB_DIR.parent
SRC_DIR = ROOT_DIR / "src"

for path in (str(ROOT_DIR), str(SRC_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

VEHICLE_DIR = ROOT_DIR / "examples" / "vehicle_cnn"
VEHICLE_TEST_DIR = VEHICLE_DIR / "assets" / "plane-ship-car" / "test"
VEHICLE_CLASSES = ("airplanes", "ships", "cars")
ALLOWED_VEHICLE_CATEGORIES = frozenset(VEHICLE_CLASSES)
MAX_IMAGE_DIMENSION = 8192

app = Flask(__name__, static_folder=str(WEB_DIR / "static"))
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB max upload
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
CORS(app)


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(413)
def handle_http_error(err):
    if request.method == "POST" or request.path.endswith(("/getData", "/predict", "/getRandomImage")):
        return jsonify({"error": err.name, "description": err.description}), err.code
    return err


def render_spa(root_prefix: str = "./") -> Response:
    """Serve the built Vue SPA index.html with subpath-safe relative asset links."""
    index_path = DIST_DIR / "index.html"
    if not index_path.is_file():
        abort(503, description="Frontend bundle not built. Run 'npm run build' in web/frontend.")

    html = index_path.read_text(encoding="utf-8")
    # Rewrite Vite relative ./assets/ to depth-aware root_prefix (./ or ../)
    html = html.replace('href="./assets/', f'href="{root_prefix}assets/')
    html = html.replace('src="./assets/', f'src="{root_prefix}assets/')
    boot_script = f'<script>window.__APP_ROOT__ = "{root_prefix}";</script>'
    html = html.replace("</head>", f"    {boot_script}\n</head>", 1)
    return Response(html, mimetype="text/html")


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


def validate_mnist_grid(payload) -> np.ndarray:
    """Validate a 28x28 grayscale pixel matrix in [0, 1] from JSON payload."""
    if not isinstance(payload, dict) or "pixels" not in payload:
        abort(400, description="Missing 'pixels' field")
    try:
        grid = np.asarray(payload["pixels"], dtype=np.float32)
    except (TypeError, ValueError):
        abort(400, description="Invalid pixel array")

    if grid.shape != (28, 28):
        abort(400, description="Pixel array must have shape 28x28")
    if not np.all(np.isfinite(grid)):
        abort(400, description="Pixel values must be finite numbers")

    grid = np.clip(grid, 0.0, 1.0)
    if float(grid.sum()) <= 0.0:
        abort(400, description="Canvas is empty")
    return grid


def preprocess_uploaded_vehicle_image(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes and convert to the (3, 64, 64) float array expected by Vehicle CNN."""
    if not raw_bytes:
        abort(400, description="Empty image upload")

    from PIL import Image, UnidentifiedImageError
    import scipy.ndimage

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            if width <= 0 or height <= 0 or width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                abort(400, description="Unsupported image dimensions")
            rgb = img.convert("RGB")
            matrix = np.array(rgb)
    except (UnidentifiedImageError, OSError):
        abort(400, description="Invalid or unsupported image file")

    resized = np.stack(
        [scipy.ndimage.zoom(matrix[:, :, c], (64 / matrix.shape[0], 64 / matrix.shape[1])) for c in range(3)],
        axis=-1,
    )
    return np.transpose(resized, (2, 0, 1)) / 255.0


@app.route("/assets/<path:filename>", methods=["GET"])
def serve_spa_assets(filename: str):
    assets_dir = DIST_DIR / "assets"
    if not assets_dir.is_dir():
        abort(404, description="Assets directory not found")
    return send_from_directory(assets_dir, filename)


@app.route("/", methods=["GET"])
def index():
    return render_spa("./")


@app.route("/numberDetection/<method>", methods=["GET"])
def serve_number_detection_page(method):
    if method in {"simple", "convolution", "compare"}:
        return render_spa("../")
    abort(404, description="Unknown detection method")


@app.route("/numberDetection/<method>/getData", methods=["GET"])
def get_number_detection_data(method):
    if method == "simple":
        import examples.mnist_mlp.numberDetectionTools as simple_tools

        data = simple_tools.getTestData()
        t0 = time.perf_counter()
        answer = simple_tools.getNetworkAnswer(np.append([], data["data"]))
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return jsonify({
            "data": data,
            "agentAnswer": answer.tolist(),
            "inferenceMs": elapsed_ms,
        }), 200
    if method == "convolution":
        import examples.mnist_cnn.numberDetectionTools as conv_tools

        data = conv_tools.getTestData()
        t0 = time.perf_counter()
        answer = conv_tools.getNetworkAnswer(np.array([data["data"]]))
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return jsonify({
            "data": data,
            "agentAnswer": answer["answer"].tolist(),
            "convolution": answer["convolution"].tolist(),
            "inferenceMs": elapsed_ms,
        }), 200
    if method == "compare":
        import examples.mnist_mlp.numberDetectionTools as simple_tools
        import examples.mnist_cnn.numberDetectionTools as conv_tools

        data = conv_tools.getTestData()
        grid = np.asarray(data["data"], dtype=np.float32)

        t0 = time.perf_counter()
        mlp_ans = simple_tools.getNetworkAnswer(grid.reshape(-1))
        mlp_ms = round((time.perf_counter() - t0) * 1000, 2)

        t1 = time.perf_counter()
        cnn_res = conv_tools.getNetworkAnswer(np.array([grid]))
        cnn_ms = round((time.perf_counter() - t1) * 1000, 2)

        return jsonify({
            "data": data,
            "mlp": {"agentAnswer": mlp_ans.tolist(), "inferenceMs": mlp_ms},
            "cnn": {
                "agentAnswer": cnn_res["answer"].tolist(),
                "convolution": cnn_res["convolution"].tolist(),
                "inferenceMs": cnn_ms,
            },
        }), 200
    abort(404, description="Unknown detection method")


@app.route("/numberDetection/<method>/predict", methods=["POST"])
def predict_number_detection(method):
    if method not in {"simple", "convolution", "compare"}:
        abort(404, description="Unknown detection method")

    grid = validate_mnist_grid(request.get_json(silent=True))

    if method == "simple":
        import examples.mnist_mlp.numberDetectionTools as simple_tools

        t0 = time.perf_counter()
        answer = simple_tools.getNetworkAnswer(grid.reshape(-1))
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return jsonify({
            "agentAnswer": answer.tolist(),
            "pixels": grid.tolist(),
            "inferenceMs": elapsed_ms,
        }), 200

    if method == "convolution":
        import examples.mnist_cnn.numberDetectionTools as conv_tools

        t0 = time.perf_counter()
        answer = conv_tools.getNetworkAnswer(np.array([grid]))
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return jsonify({
            "agentAnswer": answer["answer"].tolist(),
            "convolution": answer["convolution"].tolist(),
            "pixels": grid.tolist(),
            "inferenceMs": elapsed_ms,
        }), 200

    import examples.mnist_mlp.numberDetectionTools as simple_tools
    import examples.mnist_cnn.numberDetectionTools as conv_tools

    t0 = time.perf_counter()
    mlp_ans = simple_tools.getNetworkAnswer(grid.reshape(-1))
    mlp_ms = round((time.perf_counter() - t0) * 1000, 2)

    t1 = time.perf_counter()
    cnn_res = conv_tools.getNetworkAnswer(np.array([grid]))
    cnn_ms = round((time.perf_counter() - t1) * 1000, 2)

    return jsonify({
        "pixels": grid.tolist(),
        "mlp": {"agentAnswer": mlp_ans.tolist(), "inferenceMs": mlp_ms},
        "cnn": {
            "agentAnswer": cnn_res["answer"].tolist(),
            "convolution": cnn_res["convolution"].tolist(),
            "inferenceMs": cnn_ms,
        },
    }), 200


@app.route("/snake", methods=["GET"])
def serve_snake_page():
    return render_spa("./")


@app.route("/snake/getData", methods=["GET"])
def get_snake_data():
    import examples.snake.trainSnakeEvoTools as snake_tools

    data = snake_tools.getWholeGameData()
    return jsonify(data), 200


@app.route("/vehiculeDetection", methods=["GET"])
def serve_vehicle_page():
    return render_spa("./")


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
    t0 = time.perf_counter()
    scores = vehicle_mod.getNetWorkAnswer(str(image_path)).tolist()
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    # Keep list response for backwards compatibility if ?raw=1, or return scores directly?
    # Wait: existing tests assert len(r.get_json()) == 3! Keep returning the 3-element list directly
    # and expose timing via a clean response header X-Inference-Ms!
    resp = jsonify(scores)
    resp.headers["X-Inference-Ms"] = str(elapsed_ms)
    return resp


@app.route("/vehiculeDetection/predict", methods=["POST"])
def predict_uploaded_vehicle():
    if "image" not in request.files:
        abort(400, description="Missing 'image' file field")

    uploaded = request.files["image"]
    if not uploaded or not uploaded.filename:
        abort(400, description="No image selected")

    matrix = preprocess_uploaded_vehicle_image(uploaded.read())

    import examples.vehicle_cnn.planeShipCarDetection as vehicle_mod

    t0 = time.perf_counter()
    scores = vehicle_mod.getTrainedNetwork().forward(np.array([matrix]))[0].tolist()
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    best_idx = int(np.argmax(scores))
    return jsonify({
        "scores": scores,
        "classes": list(VEHICLE_CLASSES),
        "prediction": VEHICLE_CLASSES[best_idx],
        "inferenceMs": elapsed_ms,
    }), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
