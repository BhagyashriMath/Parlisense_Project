---
title: ParliSense Movement Demo
emoji: 🏛️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.49.1
python_version: '3.10'
app_file: app.py
pinned: false
---

Movement detection demo using the project's YOLO11n weights and movement rules.
Select **ZeroGPU** hardware when creating the Space. Free account eligibility,
queues, and daily GPU limits apply. This is not an always-on monitoring service.

The `movement_frame` Gradio API accepts one JSON input:

```json
{"frame_b64":"data:image/jpeg;base64,...","session_id":"unique-session-id","member_id":"M001","seat_id":"S01","boundary_x1":10,"boundary_y1":5,"boundary_x2":90,"boundary_y2":95}
```

Use a unique session_id for each session. Tracking state is separated by session,
member and seat, expires after 15 minutes idle, and is lost on restart. Missing
person detection requires three successfully processed missing frames after a
person was visible; wall-clock detection delay depends on the queue.

This is a Gradio API, **not** the original FastAPI endpoint. Use the Space's
**Use via API** instructions for its exact client contract. Merely setting
ML_SERVICE_URL in Render will NOT connect the existing backend to this demo.
The backend adapter and rate limiting must be completed and tested against the
running Space before enabling it for the hosted frontend. Submit at most one
request at a time, and do not use the existing rapid camera loop unchanged.

No camera frames are intentionally written to disk by this application. Hosting
on a public Space exposes the source and demo endpoint. Do not upload secrets.

Build the upload folder from the main repository with:

```bash
python3 ml/huggingface/prepare.py
```

Upload the contents of `ml/huggingface/upload/` as the root of the Space.
The package is not yet tested on ZeroGPU; validate build, GPU inference, quota
errors, and member isolation before connecting a real session.
