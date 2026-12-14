# Threat Intelligence-Based Cyber Attack Detection and Behavioral Analysis System

## Project Overview

This project is a cybersecurity system that combines Machine Learning, Threat Intelligence, and Behavioral Analysis to detect and analyze cyber attacks.

The system uses network traffic features to identify malicious activity and then enriches detected events with threat intelligence information. It also analyzes the behavior and progression of attacks to provide a better understanding of the attack.

## Main Components

- Machine Learning based attack detection
- Random Forest classification
- Threat Intelligence based IOC enrichment
- Behavioral analysis
- Attack behavior profiling
- Risk assessment
- MITRE ATT&CK based attack analysis
- Integrated detection pipeline
- Model evaluation and comparison
- Dashboard demonstration

## Project Structure

```text
Threat_Intelligence_Cyber_Attack_System/
│
├── 03_Dataset/
├── 05_Experiments_Results/
├── data/
│   └── models/
├── src/
│   ├── train_baseline.py
│   ├── train_behavioral.py
│   ├── integrated_detection_pipeline.py
│   ├── threat_intelligence_matcher.py
│   ├── ioc_enrichment.py
│   ├── behavioral_anomaly.py
│   ├── behavior_profile_matcher.py
│   ├── risk_assessment.py
│   └── dashboard.py
│
├── .gitignore
└── README.md
```

## Machine Learning Model

The project uses **Random Forest Classifier** as the primary machine learning model for cyber attack detection.

Random Forest combines multiple decision trees to make the final classification more reliable.

## System Workflow

```text
Network Traffic
      ↓
Feature Extraction
      ↓
Machine Learning Detection
      ↓
Attack Classification
      ↓
IOC / Threat Intelligence Enrichment
      ↓
Behavioral Analysis
      ↓
Attack Behavior Profiling
      ↓
Risk Assessment
      ↓
Final Detection Result
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest
- Machine Learning
- Threat Intelligence
- Cybersecurity
- MITRE ATT&CK
- Network Traffic Analysis

## Project Status

The project is under development as part of an MCA major project in Computer Networking and Cyber Security.