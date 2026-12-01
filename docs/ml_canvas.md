
# Machine Learning Canvas

## A11 - Predictive Maintenance for Industrial Machines

### 1. Value Proposition
Support industrial maintenance teams by identifying machine
failure risks and helping prevent unexpected downtime.

### 2. Prediction Task
Binary classification of machine sensor observations:
- 0: No failure.
- 1: Machine failure.

### 3. Decisions
Notify maintenance personnel when the predicted probability
of failure exceeds a predefined threshold.

### 4. Data Sources
AI4I 2020 Predictive Maintenance Dataset from the UCI
Machine Learning Repository.

### 5. Data Collection
Use the initial dataset of 10,000 observations.
Simulate incoming sensor data for monitoring purposes.

### 6. Features
- Product type.
- Air temperature.
- Process temperature.
- Rotational speed.
- Torque.
- Tool wear.

### 7. Building Models
Train a Random Forest classifier and compare its performance
with a baseline model. Use reproducible data splits and
track experiments.

### 8. Making Predictions
Provide on-demand predictions through a REST API and
an MCP server. Return the estimated failure probability
and predicted class.

### 9. Impact Simulation
Evaluate the model using held-out test data.
Use precision, recall, F1-score and a confusion matrix.
Pay particular attention to undetected machine failures.

### 10. Monitoring
Monitor service availability, response time, prediction
performance when labels are available, and data drift.

## Limitations
The dataset contains synthetic observations.
Real-world maintenance improvements cannot be demonstrated
without operational data.

Based on the Machine Learning Canvas by Louis Dorard,
version 1.1, CC BY-SA 4.0 (ownml.co).
