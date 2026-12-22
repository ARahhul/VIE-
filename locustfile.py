"""Load test: many people uploading at once.

    SAMPLE_CLIP_PATH=ride.mp4 INCIDENT_TIME=1:23 locust -f locustfile.py --host http://localhost:8007

Every upload starts a real investigation, one after the other. Set
VIDEO_LLM_BACKEND=none for the engine first, or each one costs AI credits.
"""

import os
import time

from locust import HttpUser, between, task

SAMPLE_CLIP_PATH = os.environ.get("SAMPLE_CLIP_PATH", "demo_clip.mp4")  # scripts/demo.sh makes one
INCIDENT_TIME = os.environ.get("INCIDENT_TIME", "3")
LONGEST_WAIT_S = 600


class InvestigatorUser(HttpUser):
    wait_time = between(1, 3)

    @task
    def upload_and_follow(self):
        with open(SAMPLE_CLIP_PATH, "rb") as clip:
            files, data = {"video": ("clip.mp4", clip, "video/mp4")}, {"incident_time": INCIDENT_TIME}
            with self.client.post("/ingest", files=files, data=data, catch_response=True) as response:
                if response.status_code != 200:
                    response.failure(f"{response.status_code}: {response.text[:200]}")
                    return
                incident_id = response.json()["incident_id"]

        # The same question the website asks while it shows the steps.
        for _ in range(LONGEST_WAIT_S // 2):
            state = self.client.get(f"/incidents/{incident_id}", name="/incidents/[id]").json()
            if state["job"]["status"] in ("completed", "failed"):
                return
            time.sleep(2)
