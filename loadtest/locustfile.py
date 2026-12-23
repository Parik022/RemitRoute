"""Load test for the API.

    pip install locust
    locust -f loadtest/locustfile.py --host http://localhost:8000 --headless -u 50 -r 10 -t 1m
"""
import random

from locust import HttpUser, between, task

PAIRS = [("US", "MX"), ("US", "IN"), ("AE", "IN"), ("US", "PH"), ("GB", "IN"), ("US", "JP"), ("SG", "PH"),
         ("GB", "NG"), ("DE", "ES"), ("AU", "IN")]


class Sender(HttpUser):
    wait_time = between(0.1, 0.5)

    def _body(self):
        o, d = random.choice(PAIRS)
        return dict(origin=o, destination=d, amount=random.choice([100, 500, 2000, 8000]),
                    deadline_hours=random.choice([None, 3, 24]), explain=False)

    @task(5)
    def quote(self):
        self.client.post("/v1/quotes", json=self._body(), name="/v1/quotes")

    @task(1)
    def transfer(self):
        r = self.client.post("/v1/transfers", json=self._body(), name="/v1/transfers")
        if r.status_code == 201:
            self.client.get(f"/v1/transfers/{r.json()['id']}", name="/v1/transfers/{id}")
