import io
from pathlib import Path
import sys
import tempfile
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT_DIR / "web"
if str(WEB_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DIR))

from werkzeug.exceptions import BadRequest, NotFound
import server


class TestWebSecurity(unittest.TestCase):
    def setUp(self):
        server.app.testing = True
        self.client = server.app.test_client()

    def test_all_pages_render_and_unknown_detection_method_404(self):
        for route in (
            "/",
            "/numberDetection/simple",
            "/numberDetection/convolution",
            "/numberDetection/compare",
            "/vehiculeDetection",
            "/snake",
        ):
            res = self.client.get(route)
            self.assertEqual(res.status_code, 200, f"Route {route} failed")

        self.assertEqual(self.client.get("/numberDetection/unknown").status_code, 404)
        self.assertEqual(self.client.get("/numberDetection/unknown/getData").status_code, 404)

    def test_subpath_safe_relative_asset_links(self):
        root_html = self.client.get("/").get_data(as_text=True)
        self.assertIn('window.__APP_ROOT__ = "./"', root_html)
        self.assertIn('./assets/', root_html)

        nested_html = self.client.get("/numberDetection/simple").get_data(as_text=True)
        self.assertIn('window.__APP_ROOT__ = "../"', nested_html)
        self.assertIn('../assets/', nested_html)

    def test_mnist_predict_validation(self):
        # Unknown method -> 404
        res = self.client.post("/numberDetection/unknown/predict", json={"pixels": [[0] * 28] * 28})
        self.assertEqual(res.status_code, 404)

        # Missing payload -> 400 JSON
        res = self.client.post("/numberDetection/simple/predict", json={})
        self.assertEqual(res.status_code, 400)
        self.assertIn("description", res.get_json())

        # Wrong shape -> 400
        res = self.client.post("/numberDetection/simple/predict", json={"pixels": [[1.0, 0.0]]})
        self.assertEqual(res.status_code, 400)

        # Blank canvas -> 400
        res = self.client.post("/numberDetection/simple/predict", json={"pixels": [[0.0] * 28 for _ in range(28)]})
        self.assertEqual(res.status_code, 400)

        # Non-finite values -> 400
        bad = [[0.0] * 28 for _ in range(28)]
        bad[0][0] = "not-a-number"
        res = self.client.post("/numberDetection/convolution/predict", json={"pixels": bad})
        self.assertEqual(res.status_code, 400)

    def test_vehicle_predict_validation(self):
        # Missing file field -> 400
        res = self.client.post("/vehiculeDetection/predict", data={})
        self.assertEqual(res.status_code, 400)
        self.assertIn("description", res.get_json())

        # Empty file -> 400
        res = self.client.post(
            "/vehiculeDetection/predict",
            data={"image": (io.BytesIO(b""), "empty.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 400)

        # Corrupt image bytes (only when Pillow is installed)
        try:
            import PIL  # noqa: F401
        except ImportError:
            return

        res = self.client.post(
            "/vehiculeDetection/predict",
            data={"image": (io.BytesIO(b"not-an-image"), "fake.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 400)

    def test_vehicle_route_blocks_invalid_category_and_traversal(self):
        self.assertEqual(self.client.get("/vehiculeDetection/img/invalid/test.jpg").status_code, 400)
        self.assertEqual(self.client.get("/vehiculeDetection/img/cars/..").status_code, 400)
        self.assertIn(
            self.client.get("/vehiculeDetection/img/cars/..%2Fclasse.py").status_code,
            (400, 404),
        )
        self.assertEqual(
            self.client.get("/vehiculeDetection/getNetworkResult/invalid/test.jpg").status_code, 400
        )

    def test_resolve_vehicle_image_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cars_dir = base / "cars"
            cars_dir.mkdir()
            valid_img = cars_dir / "sample.jpg"
            valid_img.write_bytes(b"\xff\xd8\xff\xd9")

            # Valid file resolves cleanly
            resolved = server.resolve_vehicle_image("cars", "sample.jpg", base_dir=base)
            self.assertEqual(resolved, valid_img.resolve())

            # Missing file in valid category -> 404
            with self.assertRaises(NotFound):
                server.resolve_vehicle_image("cars", "missing.jpg", base_dir=base)

            # Invalid category -> 400
            with self.assertRaises(BadRequest):
                server.resolve_vehicle_image("secrets", "sample.jpg", base_dir=base)

            # Traversal attempts -> 400
            for bad_name in ("../sample.jpg", "sub/sample.jpg", "..", ".", ""):
                with self.assertRaises(BadRequest):
                    server.resolve_vehicle_image("cars", bad_name, base_dir=base)


if __name__ == "__main__":
    unittest.main()
