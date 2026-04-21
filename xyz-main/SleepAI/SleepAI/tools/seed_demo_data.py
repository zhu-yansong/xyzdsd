from __future__ import annotations

import random

import requests

URL = "http://127.0.0.1:8000/train"


def random_record() -> dict:
    start = random.choice([22.5, 23.0, 23.5, 0.0, 0.5, 1.0])
    wake = random.choice([6.0, 6.5, 7.0, 7.5, 8.0])
    return {
        "sleep_start_hour": start,
        "wake_hour": wake,
        "screen_time_min": random.randint(20, 180),
        "caffeine_cups": random.randint(0, 4),
        "exercise_min": random.randint(0, 60),
        "noise_level": random.randint(1, 8),
        "light_level": random.randint(1, 8),
        "satisfaction": random.randint(3, 9),
    }


def main() -> None:
    records = [random_record() for _ in range(20)]
    response = requests.post(URL, json={"records": records}, timeout=15)
    print(response.status_code, response.json())


if __name__ == "__main__":
    main()
