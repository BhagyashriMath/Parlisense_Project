"""Gradio/ZeroGPU movement demo. GPU inference is stateless; tracking stays in the parent."""
import spaces  # Initialize ZeroGPU before importing torch/ultralytics.
import gradio as gr
import os
import time
import threading
from collections import OrderedDict
from pathlib import Path
from ultralytics import YOLO
from movement_tracker import MovementTracker

MODEL_PATH = Path(__file__).parent / "models" / "yolo11n.pt"
model = YOLO(str(MODEL_PATH))
model.to("cuda" if os.environ.get("SPACES_ZERO_GPU") else "cpu")


@spaces.GPU(duration=10)
def detect(frame):
    result = model.predict(frame, classes=[0], conf=0.40, verbose=False)[0]
    return result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()


class StateTracker(MovementTracker):
    def _load_model(self):
        # Share the one model above; never load one model per member.
        self.model = None
        self.status = "ACTIVE_YOLO"


trackers = OrderedDict()
lock = threading.Lock()


def analyse(payload):
    if not isinstance(payload, dict):
        raise gr.Error("Supply a JSON object with frame_b64, session_id and member_id.")
    encoded = payload.get("frame_b64")
    if not isinstance(encoded, str) or not encoded or len(encoded) > 4_000_000:
        raise gr.Error("Supply a base64 JPEG/PNG frame smaller than 4 MB.")
    frame = MovementTracker._decode_b64(encoded)
    if frame is None:
        raise gr.Error("The camera image could not be decoded.")
    if frame.shape[0] * frame.shape[1] > 4_000_000:
        raise gr.Error("Use a camera frame below four megapixels.")
    session = str(payload.get("session_id", ""))
    member = str(payload.get("member_id", ""))
    seat = str(payload.get("seat_id", "S01"))
    if not session or not member:
        raise gr.Error("session_id and member_id are required to isolate tracking state.")
    boundary = {k: float(payload.get("boundary_" + k, default))
                for k, default in (("x1", 10), ("y1", 5), ("x2", 90), ("y2", 95))}
    if not (0 <= boundary["x1"] < boundary["x2"] <= 100
            and 0 <= boundary["y1"] < boundary["y2"] <= 100):
        raise gr.Error("Boundary coordinates must be ordered and between 0 and 100.")
    boxes, scores = detect(frame)
    height, width = frame.shape[:2]
    detections = []
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2 / width * 100, (y1 + y2) / 2 / height * 100
        nx1, ny1 = x1 / width * 100, y1 / height * 100
        nx2, ny2 = x2 / width * 100, y2 / height * 100
        detections.append({
            "cx": cx, "cy": cy, "nx1": nx1, "ny1": ny1,
            "nx2": nx2, "ny2": ny2, "conf": score,
            "inside": nx2 >= boundary["x1"] and nx1 <= boundary["x2"]
                      and ny2 >= boundary["y1"] and ny1 <= boundary["y2"],
        })
    key = (session, member, seat)
    with lock:
        now = time.monotonic()
        for old_key, (_, last_seen) in list(trackers.items()):
            if now - last_seen > 900:
                del trackers[old_key]
        tracker, _ = trackers.pop(key, (None, 0))
        if tracker is None:
            tracker = StateTracker()
        trackers[key] = (tracker, now)
        while len(trackers) > 128:
            trackers.popitem(last=False)
        if detections:
            return tracker._on_detections(detections, boundary, member, seat)
        return tracker._on_no_detection(member, seat, boundary)


with gr.Blocks() as demo:
    gr.Markdown("# ParliSense movement demo\nSubmit one camera frame at a time. "
                "Free GPU quotas and queues apply; this is not continuous monitoring.")
    payload = gr.JSON(label="Camera request")
    result = gr.JSON(label="Movement result")
    gr.Button("Analyse frame").click(analyse, payload, result,
                                    api_name="movement_frame", concurrency_limit=1)

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
