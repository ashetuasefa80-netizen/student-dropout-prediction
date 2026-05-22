# Machine Learning-Based Early Prediction of Student Dropout

**Madda Walabu University — College of Computing — Department of Computer Science**  
Authors: Mulisa Zenbaba (UGR/54247/16) & Ashetu Asefa (UGR/54176/16)  
Submitted to: Shume B. | 2026

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Introduction](#introduction)
3. [Statement of the Problem](#statement-of-the-problem)
4. [Objectives](#objectives)
5. [Scope](#scope)
6. [Methodology](#methodology)
7. [Dataset](#dataset)
8. [Implementation](#implementation)
9. [Evaluation](#evaluation)
10. [Expected Results / Significance](#expected-results--significance)
11. [Resources](#resources)
12. [Budget](#budget)
13. [Conclusion](#conclusion)
14. [References](#references)

---

## List of Figures

| Figure | Description |
|--------|-------------|
| Figure 3.1 | System Architecture of Student Dropout Prediction System |
| Figure 3.2 | Machine Learning Workflow |
| Figure 3.3 | Model Comparison Framework |
| Figure 4.1 | Confusion Matrix |

## List of Tables

| Table | Description |
|-------|-------------|
| Table 3.1 | Dataset Features Description |
| Table 3.2 | Evaluation Metrics |
| Table 3.3 | Tools and Technologies |
| Table 4.1 | Hardware Requirements |
| Table 4.2 | Software Requirements |
| Table 4.3 | Sample Prediction Output |
| Table 6.1 | Budget Breakdown |

---

## Executive Summary

This project presents a machine learning-based system for early prediction of student dropout
using Logistic Regression. Student dropout is a significant challenge affecting educational
institutions. The system analyzes student data such as attendance, academic performance, and
demographic characteristics to identify at-risk students early. Logistic Regression is used due to
its simplicity and interpretability. The results show that machine learning can effectively support
early intervention and improve student retention.

---

## Introduction

### a. Introduction to the Field

Student dropout prediction is an important application of Artificial Intelligence in the education
sector. With the growing availability of student data, machine learning techniques can be applied
to analyze patterns and predict which students are at risk of leaving their academic programs
before completion.

This project proposes a Machine Learning-Based Early Prediction of Student Dropout system
using Logistic Regression — a well-established, interpretable classification algorithm suited for
binary outcomes such as dropout vs. continue.

### b. Importance and Applications of AI in Education

Recent advancements in AI and Machine Learning have created new opportunities for solving
educational challenges through data-driven decision-making. AI-based educational systems
support intelligent tutoring, adaptive learning, performance analytics, and predictive early-warning
systems. One key application is predicting academic risks such as student failure and dropout,
enabling institutions to intervene earlier and improve retention rates.

---

## Statement of the Problem

### a. Problem Statement

Educational institutions often struggle to identify students who are at risk of dropping out before
it is too late. Traditional methods rely heavily on manual observation, periodic assessments, and
subjective judgment, which may not be timely or accurate. As a result, many students leave their
academic programs without receiving adequate support.

### b. Real-World Significance

This leads to reduced graduation rates, wasted institutional resources, and negative social and
economic consequences for students. There is therefore a need for an intelligent and automated
prediction system that can accurately identify at-risk students early by analyzing historical and
current student data using machine learning techniques.

---

## Objectives

### General Objective

To develop a machine learning-based system for early prediction of student dropout using
Logistic Regression.

### Specific Objectives (Measurable Outcomes)

| # | Objective | Measurable Outcome |
|---|-----------|-------------------|
| 1 | Collect and prepare student academic and demographic data | Clean dataset with ≥ 400 records |
| 2 | Preprocess and clean the dataset for ML modeling | Zero missing values, encoded features |
| 3 | Develop a Logistic Regression model for dropout prediction | Trained model saved as model.pkl |
| 4 | Evaluate model using standard classification metrics | Accuracy ≥ 80%, F1-Score reported |
| 5 | Provide early dropout risk predictions for intervention | Working prediction interface |

---

## Scope

### a. Project Scope

This study focuses on developing a machine learning model that predicts student dropout using
historical academic and demographic data. The project utilizes Logistic Regression as the primary
classification algorithm. Features considered include attendance rate, GPA, assignment scores,
previous failures, family income, gender, and department.

### b. Limitations and Constraints

- Limited to structured tabular data only
- Does not include psychological, emotional, or real-time behavioral monitoring data
- Does not include LMS/online learning engagement data
- Prediction accuracy depends on the quality and completeness of historical records
- The model is binary (dropout / no dropout) and does not predict time-to-dropout

---

## Methodology

### a. Techniques and Algorithms

The project follows a supervised machine learning approach using **Logistic Regression**:

```
P(Y=1) = 1 / (1 + e^-(b0 + b1x1 + b2x2 + ... + bnxn))

Where:
  P(Y=1)        = Probability that a student drops out
  b0            = Intercept (bias term)
  b1...bn       = Model coefficients (weights)
  x1...xn       = Input features (GPA, attendance, etc.)
```

### b. Overall Approach and Steps

```
Problem Definition
      ↓
Data Collection
      ↓
Preprocessing (Cleaning → Encoding → Scaling)
      ↓
Feature Selection
      ↓
Model Training  (80% data)
      ↓
Model Testing   (20% data)
      ↓
Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix)
      ↓
Deployment (Streamlit Web App)
```

**System Architecture:**

```
Student Dataset (Attendance, GPA, etc.)
        ↓
Data Preprocessing (Cleaning, Encoding, Scaling)
        ↓
Feature Selection (Important Features)
        ↓
Logistic Regression Model
        ↓
Model Evaluation (Accuracy, Precision, Recall, F1)
        ↓
Prediction Output (Dropout / Not)
```

---

## Dataset

### a. Dataset Specification

The dataset consists of historical student academic and demographic records. A synthetic dataset
of 500 records is generated for training and testing, simulating real institutional data.

**Table 3.1 — Dataset Features Description**

| Attribute         | Description                     | Type        |
|-------------------|---------------------------------|-------------|
| Attendance Rate   | Percentage of classes attended  | Numerical   |
| GPA               | Student academic performance    | Numerical   |
| Assignment Score  | Coursework/assignment marks     | Numerical   |
| Previous Failures | Number of failed subjects       | Numerical   |
| Family Income     | Socioeconomic indicator         | Categorical |
| Gender            | Student gender                  | Categorical |
| Department        | Program/field of study          | Categorical |
| Dropout Status    | Target variable (Yes=1 / No=0)  | Binary      |

Training/Testing split: **80% training / 20% testing**

### b. Data Characteristics and Sources

- Records: 500 student entries
- Target variable: `Dropout_Status` (binary: 1 = Dropout, 0 = Continue)
- Source: Synthetic data generated to reflect real institutional patterns
- Future extension: Real data from Madda Walabu University student records or UCI ML Repository

---

## Implementation

### a. System Architecture and Components

The system is composed of four main components:

1. **Data Layer** — CSV dataset loaded via Pandas
2. **Processing Layer** — Preprocessing pipeline (cleaning, encoding, scaling)
3. **Model Layer** — Logistic Regression (scikit-learn)
4. **Interface Layer** — Streamlit web application

### b. Tools, Languages, and Frameworks

**Table 3.3 — Tools and Technologies**

| Tool                    | Purpose                          |
|-------------------------|----------------------------------|
| Python                  | Main programming language        |
| Pandas                  | Data manipulation                |
| NumPy                   | Numerical computation            |
| Scikit-learn            | Logistic Regression model        |
| Matplotlib / Seaborn    | Data visualization               |
| Jupyter Notebook / VS Code | Development environment       |
| Streamlit               | Web interface development        |
| Joblib                  | Model serialization              |

**Project File Structure:**

```
├── generate_dataset.py   # Synthetic dataset generator
├── model.py              # Core ML pipeline
├── app.py                # Streamlit web interface
├── requirements.txt      # Python dependencies
└── outputs/              # Saved plots and reports
```

**Setup and Run:**

```bash
pip install -r requirements.txt
python generate_dataset.py   # generate dataset
python model.py              # train and evaluate model
streamlit run app.py         # launch web app
```

---

## Evaluation

### a. Performance Metrics

**Table 3.2 — Evaluation Metrics**

| Metric           | Formula                                      | Description                          |
|------------------|----------------------------------------------|--------------------------------------|
| Accuracy         | (TP+TN) / (TP+TN+FP+FN)                     | Overall prediction correctness       |
| Precision        | TP / (TP+FP)                                 | Correct positive predictions         |
| Recall           | TP / (TP+FN)                                 | Ability to detect actual dropouts    |
| F1-Score         | 2 × Precision × Recall / (Precision+Recall)  | Harmonic mean of precision and recall|
| Confusion Matrix | TP, TN, FP, FN breakdown                     | Detailed classification results      |

### b. Success Criteria and Benchmarks

| Metric    | Minimum Target | Good Performance |
|-----------|---------------|-----------------|
| Accuracy  | ≥ 75%         | ≥ 85%           |
| Precision | ≥ 70%         | ≥ 80%           |
| Recall    | ≥ 70%         | ≥ 80%           |
| F1-Score  | ≥ 70%         | ≥ 80%           |

The model comparison framework evaluates Logistic Regression against Decision Tree and
Random Forest using the same dataset and metrics to confirm the best model selection.

---

## Expected Results / Significance

### a. Expected Outcomes and Benefits

- The Logistic Regression model is expected to achieve **accuracy ≥ 80%** on the test set
- The system will correctly identify the majority of at-risk students before they drop out
- Academic advisors will receive an interpretable risk score per student
- Institutions can shift from reactive to **proactive intervention strategies**

Key benefits:
- Improving student retention rates through early intervention
- Assisting academic advisors in data-driven decision-making
- Reducing institutional dropout rates
- Supporting efficient educational resource management
- Contributing to the application of AI in education

### b. Contribution to the Broader Field

This project contributes to the field of Educational Data Mining (EDM) and Learning Analytics
by demonstrating that a simple, interpretable model like Logistic Regression can be effectively
deployed in resource-constrained educational environments. Unlike complex black-box models,
the interpretable coefficients of Logistic Regression allow institutions to understand exactly which
factors (low GPA, poor attendance, previous failures) drive dropout risk — making the system
actionable and trustworthy for educators.

---

## Resources

### a. Hardware and Software Resources

**Table 4.1 — Hardware Requirements**

| Component  | Specification              |
|------------|----------------------------|
| Processor  | Intel Core i5 or above     |
| RAM        | Minimum 8 GB               |
| Storage    | Minimum 256 GB             |
| Internet   | Required for libraries     |

**Table 4.2 — Software Requirements**

| Software                  | Purpose                        |
|---------------------------|--------------------------------|
| Python 3.9+               | Main programming language      |
| Jupyter Notebook / VS Code| Development environment        |
| Pandas, NumPy             | Data processing                |
| Scikit-learn              | Model development              |
| Matplotlib / Seaborn      | Visualization                  |
| Streamlit                 | Web interface                  |

### b. Collaborations and Support

- Supervision by Shume B., Madda Walabu University
- Dataset support from university academic records office (for real data extension)
- Open-source community libraries (scikit-learn, Streamlit)

---

## Budget

**Table 6.1 — Budget Breakdown**

| Category                  | Item                                      | Estimated Cost (ETB) |
|---------------------------|-------------------------------------------|----------------------|
| Hardware                  | Laptop / PC (if not available)            | 25,000               |
| Internet & Data           | Internet access for research & libraries  | 500                  |
| Software                  | All tools are open-source (free)          | 0                    |
| Printing & Documentation  | Report printing and binding               | 300                  |
| Miscellaneous             | Transport, stationery, unforeseen costs   | 200                  |
| **Total**                 |                                           | **26,000 ETB**       |

> Note: If a laptop is already available, the total reduces to approximately **1,000 ETB**.

---

## Conclusion

This proposal presents a Machine Learning-Based Early Prediction of Student Dropout system
using Logistic Regression. The project addresses a critical challenge in educational institutions —
the inability to identify at-risk students early enough to intervene effectively.

By leveraging historical academic and demographic data, the proposed system provides an
interpretable, accurate, and deployable solution that can assist academic advisors and
administrators in making data-driven decisions. The use of Logistic Regression ensures that
predictions are not only accurate but also explainable — a key requirement for adoption in
educational settings.

The system contributes to the growing application of AI and machine learning in education,
supporting improved student retention, reduced dropout rates, and more efficient use of
institutional resources. Future work will extend the system with real institutional data, additional
features, and more advanced models such as Random Forest and XGBoost.

---

## References

1. Mduma, N., Kalegele, K., & Machuve, D. (2019). A survey of machine learning approaches and techniques for student dropout prediction. *Data Science Journal*, 18(1), 1–14.
2. Dasi, H., & Kanakala, S. (2022). Student dropout prediction using machine learning. *International Journal of Advanced Computer Science and Applications*.
3. Ujkani, B., Minkovska, D., & Stoyanova, L. (2022). Application of Logistic Regression Technique for Predicting Student Dropout. *International Scientific Conference Electronics*.
4. Cho, J., et al. (2021). Predicting university student dropout using machine learning. *Journal of Educational Data Mining*.
5. Osemwegie, O., & Amadin, F. (2020). Comparative analysis of classifiers for student dropout prediction. *International Journal of Computer Applications*.
