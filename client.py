"""Send one patient to the running API: uv run python client.py"""

import httpx

patient = {
    "pregnancies": 6, "glucose": 148, "bloodpressure": 72, "skinthickness": 35,
    "insulin": None, "bmi": 33.6, "diabetespedigreefunction": 0.627, "age": 50,
}

response = httpx.post("http://127.0.0.1:8000/predict", json=patient)
print(response.status_code)
print(response.json())
