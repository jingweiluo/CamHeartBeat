import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1])))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_bcg import EXAMPLE, FakeSerial
from webapp import bcg, server


class Port:
    device = "COM7"
    description = "USB UART"


bcg.serial.Serial = FakeSerial
bcg.list_ports.comports = lambda: [Port()]
client = server.app.test_client()
ports = client.get("/api/bcg/ports").get_json()
assert ports["ports"][0]["device"] == "COM7", ports
assert client.post("/api/bcg/start", data='{"port":"COM7"}', content_type="text/plain").status_code == 415
assert client.post("/api/bcg/stop", content_type="text/plain").status_code == 415
assert client.post("/api/bcg/start", json={}).status_code == 400
response = client.post("/api/bcg/start", json={"port": "COM7"})
assert response.status_code == 200, response.get_data(as_text=True)
deadline = time.monotonic() + 2
while time.monotonic() < deadline:
    status = client.get("/api/status").get_json()
    if status["bcg"]["sample_count"]:
        break
    time.sleep(0.01)
assert not status["camera_on"]
assert status["bcg_on"] and status["bcg"]["hr"] == 80
assert status["bcg"]["respiration"] == 15.3
assert status["bcg"]["state"] == 0
assert len(status["bcg"]["waveform"]) == 25
assert client.post("/api/bcg/start", json={"port": "COM8"}).status_code == 400
device = server.engine.bcg._device
if hasattr(server, "configure_dtTest_video_fps"):
    server.configure_dtTest_video_fps = lambda fps: None
server.app.run = lambda **kwargs: None
server.run(port=5123)
assert device.closed and device.writes[-1] == b"TAOSE"
assert not client.get("/api/status").get_json()["bcg_on"]
assert client.post("/api/bcg/start", json={"port": "COM7"}).status_code == 200
assert client.post("/api/bcg/stop", json={}).status_code == 200
status = client.get("/api/status").get_json()
assert not status["bcg_on"]
