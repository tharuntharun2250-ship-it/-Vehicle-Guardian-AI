"""Model responses are mocked; no network or API credits are used."""
import hashlib
import os
import tempfile
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

temp = tempfile.TemporaryDirectory()
os.environ["DATA_DIR"] = temp.name
os.environ["SECURE_COOKIES"] = "false"
import app

class VehicleTests(unittest.TestCase):
    def setUp(self):
        self.c = TestClient(app.app)
        self.credentials = {"name":"Test User","email":os.urandom(5).hex()+"@example.com","password":"test-password-123"}

    def register(self):
        r=self.c.post("/api/register",json=self.credentials)
        self.assertEqual(r.status_code,200)
        self.assertIn("HttpOnly",r.headers["set-cookie"])

    def scan(self, predictions, **details):
        return self.c.post("/api/predict",files={"file":("truck.jpg",app.IMAGES[0].read_bytes(),"image/jpeg")},data=details)

    def test_dataset_and_home(self):
        self.assertEqual(self.c.get("/").status_code,200)
        status=self.c.get("/api/status").json()
        self.assertEqual(status["dataset_count"],153)
        self.assertEqual(status["inference_mode"],"local")
        self.assertTrue(status["configured"])
        self.assertNotIn("api_key",status)
        self.assertTrue(all(hashlib.sha256((app.ROOT/"dataset/images"/p["file"]).read_bytes()).hexdigest()==p["sha256"] for p in app.MANIFEST))
        self.assertEqual(sum(len(p["original_paths"]) for p in app.MANIFEST),305)

    def test_auth_and_isolation(self):
        self.register()
        self.assertEqual(self.c.get("/api/history").status_code,200)
        self.c.post("/api/logout")
        self.assertEqual(self.c.get("/api/history").status_code,401)
        self.assertEqual(self.c.post("/api/login",json=self.credentials).status_code,200)

    def test_high_confidence_overload_and_metadata(self):
        self.register()
        with patch("app.infer",return_value={"predictions":[{"class":"overloaded_vehicle","confidence":.89,"x":50,"y":40,"width":20,"height":25}]}):
            r=self.scan([],vehicle="TEST-001",vehicle_type="Truck",highway="NH 44",latitude="12.1",longitude="78.1")
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["status"],"Potential overload")
        self.assertEqual(r.json()["highway"],"NH 44")
        self.assertIn("Potential overload",self.c.get("/api/export").text)
        other=TestClient(app.app)
        other.post("/api/register",json={"name":"Other User","email":"other"+self.credentials["email"],"password":"test-password-123"})
        self.assertEqual(other.get("/api/history").json()["scans"],[])
        self.assertEqual(other.delete("/api/history/"+str(r.json()["id"])).status_code,404)
        self.assertEqual(self.c.delete("/api/history/"+str(r.json()["id"])).status_code,200)

    def test_uncertain_conflict_and_explicit_normal(self):
        self.register()
        for predictions,status in [
            ([], "Review required"),
            ([{"class":"truck","confidence":.92}],"Review required"),
            ([{"class":"overloaded","confidence":.3}],"Review required"),
            ([{"class":"normal_vehicle","confidence":.9}],"Normal appearance"),
            ([{"class":"normal_vehicle","confidence":.9},{"class":"overloaded_vehicle","confidence":.8}],"Review required")
        ]:
            with patch("app.infer",return_value={"predictions":predictions}):
                r=self.scan(predictions)
            self.assertEqual(r.status_code,200)
            self.assertEqual(r.json()["status"],status)

    def test_local_result_adapter(self):
        from types import SimpleNamespace
        class Tensor:
            def __init__(self, values): self.values=values
            def detach(self): return self
            def cpu(self): return self
            def tolist(self): return self.values
        result=SimpleNamespace(names={0:"normal_vehicle",1:"overloaded_vehicle"},boxes=SimpleNamespace(
            xywh=Tensor([[100,75,20,40],[90,80,20,30]]),conf=Tensor([0.88,0.33]),cls=Tensor([1,0])))
        model=SimpleNamespace(predict=lambda **kwargs:[result])
        with patch("app.load_local_model", return_value=model):
            actual = app.infer(app.prepare_image(app.IMAGES[0].read_bytes())[0])["predictions"]
        self.assertEqual(actual[0]["class"],"overloaded_vehicle")
        self.assertEqual(actual[0]["confidence"],.88)
        self.assertEqual(actual[0]["width"],20)
        self.assertEqual(app.assess(app.normalize({"predictions":actual}))[0],"Potential overload")

    def test_invalid_image_location_and_api_error(self):
        self.register()
        self.assertEqual(self.c.post("/api/predict",files={"file":("bad.jpg",b"not-image","image/jpeg")}).status_code,400)
        self.assertEqual(self.scan([],latitude="999",longitude="0").status_code,400)
        from fastapi import HTTPException
        with patch("app.infer",side_effect=HTTPException(502,"Unavailable")):
            r=self.scan([])
        self.assertEqual(r.status_code,502)
        self.assertEqual(self.c.get("/api/history").json()["scans"],[])

if __name__=="__main__":
    unittest.main()
