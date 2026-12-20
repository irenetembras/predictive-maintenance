# M6 — Monitoring

## 1. Objective

The objective of this module is to monitor the operational behavior of the Predictive Maintenance system and detect potential changes in the distribution of its input data.

Two monitoring levels have been implemented:

- Resource-level monitoring.
- Model-level monitoring through data drift detection.

## 2. Availability Monitoring

Better Stack (Better Uptime) was configured to monitor the publicly deployed application's `/health` endpoint.

The monitor uses HTTP GET requests, with a monitoring interval of 30 minutes and a timeout of 120 seconds.

The initial availability check was successful. The monitoring interval and timeout were selected considering the cold-start behavior of the Render free-tier service.

## 3. Load Testing

Locust was used to evaluate the REST API under different levels of concurrent traffic.

The workload included health checks and prediction requests representing normal operation and potential machine failures.

| Metric | 10 users | 50 users |
|---|---:|---:|
| Total requests | 260 | 406 |
| Failed requests | 0 | 0 |
| Average response time | 323 ms | 5,245 ms |
| P95 response time | 720 ms | 7,100 ms |
| Requests per second | 4.37 | 6.77 |

Both experiments completed without failed requests. However, the substantial increase in response time under higher concurrency indicates potential performance saturation.

These experiments were conducted locally and do not establish production service-level guarantees.

## 4. Prometheus

The FastAPI application was instrumented using the Prometheus Python client.

The following metrics are collected:

- HTTP request count.
- HTTP request duration.
- HTTP response status.
- Process CPU consumption.
- Resident memory consumption.
- Service availability.

Prometheus collects metrics every five seconds.

The `/metrics` endpoint is controlled through the `ENABLE_METRICS` environment variable and is disabled by default.

## 5. Grafana

A Grafana dashboard was provisioned automatically through configuration files.

The dashboard contains six panels:

1. API availability.
2. HTTP requests per second.
3. P95 prediction latency.
4. HTTP error rate.
5. Process CPU usage.
6. Resident memory.

During the monitoring experiment with Locust, the dashboard successfully displayed changes in request throughput, latency, CPU usage and memory consumption.

The API remained available and no HTTP errors were observed during the experiment.

Prometheus and Grafana are available through the optional Docker Compose monitoring profile.

```bash
docker compose --profile monitoring up -d --build
```

Local services:

- API: http://127.0.0.1:8000
- Prometheus: http://127.0.0.1:9090
- Grafana: http://127.0.0.1:3000

## 6. Model-Level Monitoring

Data drift detection was implemented using Alibi Detect and Deepchecks.

The training dataset, containing 7,000 observations, was used as the reference distribution. The validation dataset, containing 1,500 observations, was used to construct two experimental scenarios:

- Baseline: original validation data.
- Simulated drift: validation data with air temperature increased by 3 K and torque increased by 10 Nm.

The original datasets and trained model were not modified.

### 6.1. Alibi Detect

The TabularDrift detector applies Kolmogorov-Smirnov tests to numerical features and a Chi-square test to the categorical feature.

A significance level of 0.05 was selected with Bonferroni correction, resulting in a per-feature significance threshold of approximately 0.008333.

No drift was detected in the baseline scenario. In the simulated scenario, drift was detected exclusively in air temperature and torque.

### 6.2. Deepchecks

Deepchecks was used to calculate feature-level drift scores.

The selected experimental thresholds were 0.1 for numerical features and 0.2 for categorical features.

| Feature | Baseline score | Simulated drift score |
|---|---:|---:|
| Type | 0.0000 | 0.0000 |
| Air temperature | 0.0229 | 0.4994 |
| Process temperature | 0.0223 | 0.0223 |
| Rotational speed | 0.0211 | 0.0211 |
| Torque | 0.0259 | 0.3632 |
| Tool wear | 0.0192 | 0.0192 |

Both detectors identified the same two modified features without flagging the remaining features.

### 6.3. Reproducibility

Both drift detection tools use isolated, locked dependency environments to avoid compatibility conflicts with the main project environment.

```bash
uv run --locked --script scripts/detect_drift.py
uv run --locked --script scripts/deepchecks_drift.py
```

The resulting JSON reports are stored in `reports/drift/`.

## 7. Automated Testing and Validation

Three additional automated tests were implemented to verify:

- Metrics endpoint disabled.
- Metrics endpoint enabled.
- HTTP request counter updates.

All 51 automated project tests passed successfully after reproducing the DVC pipeline.

The model maintained its previous evaluation results:

| Metric | Test result |
|---|---:|
| Accuracy | 0.9800 |
| Balanced Accuracy | 0.7343 |
| Precision | 0.8889 |
| Recall | 0.4706 |
| F1-score | 0.6154 |

The DVC cache and remote storage were successfully synchronized.

## 8. Limitations and Future Improvements

- Prometheus and Grafana monitor the local containerized deployment.
- External availability monitoring is provided through Better Stack.
- Data drift experiments are performed offline using simulated distribution changes.
- Data drift detection does not necessarily imply degradation of predictive performance.
- Continuous production drift detection and automatic retraining have not been implemented.
- Additional load testing, alerting policies and performance optimization would be required for a production-scale deployment.

## 9. Conclusion

The monitoring module extends the Predictive Maintenance system with availability monitoring, load testing, operational metrics, visualization dashboards and reproducible data drift experiments.

The system successfully integrates resource-level and model-level monitoring while maintaining the reproducibility and automated validation established in the previous modules.