from locust import HttpUser, between, task


class PredictiveMaintenanceUser(HttpUser):
    wait_time = between(1, 3)

    @task(1)
    def health_check(self):
        self.client.get("/health")

    @task(3)
    def predict_normal(self):
        self.client.post(
            "/predict",
            json={
                "machine_type": "L",
                "air_temperature": 300,
                "process_temperature": 310,
                "rotational_speed": 1500,
                "torque": 40,
                "tool_wear": 20,
            },
        )

    @task(3)
    def predict_failure(self):
        self.client.post(
            "/predict",
            json={
                "machine_type": "L",
                "air_temperature": 300,
                "process_temperature": 310,
                "rotational_speed": 1250,
                "torque": 65,
                "tool_wear": 190,
            },
        )
