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

    def test_index_and_unknown_detection_method(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/numberDetection/unknown").status_code, 404)
        self.assertEqual(self.client.get("/numberDetection/unknown/getData").status_code, 404)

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
