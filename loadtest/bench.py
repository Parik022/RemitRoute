"""Closed-loop benchmark without extra tools: N concurrent clients for T seconds.

    python loadtest/bench.py --url http://localhost:8000 --clients 8 --seconds 30
"""
import argparse
import json
import random
import threading
import time

import httpx

PAIRS = [("US", "MX"), ("US", "IN"), ("AE", "IN"), ("US", "PH"), ("GB", "IN"), ("US", "JP"), ("SG", "PH"),
         ("GB", "NG"), ("DE", "ES"), ("AU", "IN")]


def worker(url, stop, lat, errors, seed):
    rnd = random.Random(seed)
    with httpx.Client(base_url=url, timeout=30) as c:
        while time.time() < stop:
            o, d = rnd.choice(PAIRS)
            body = dict(origin=o, destination=d, amount=rnd.choice([100, 500, 2000, 8000]),
                        deadline_hours=rnd.choice([None, 3, 24]), explain=False)
            t = time.perf_counter()
            r = c.post("/v1/quotes", json=body)
            lat.append((time.perf_counter() - t) * 1000)
            if r.status_code != 200:
                errors.append(r.status_code)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--clients", type=int, default=8)
    p.add_argument("--seconds", type=float, default=30)
    a = p.parse_args()
    lat, errors = [], []
    stop = time.time() + a.seconds
    ts = [threading.Thread(target=worker, args=(a.url, stop, lat, errors, i)) for i in range(a.clients)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    lat.sort()
    q = lambda f: lat[min(int(f * len(lat)), len(lat) - 1)]
    print(json.dumps(dict(clients=a.clients, seconds=a.seconds, requests=len(lat), errors=len(errors),
                          rps=round(len(lat) / a.seconds, 1), p50_ms=round(q(0.5), 1),
                          p95_ms=round(q(0.95), 1), p99_ms=round(q(0.99), 1))))


if __name__ == "__main__":
    main()
