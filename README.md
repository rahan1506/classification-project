# Hotel Booking Cancellation Prediction (`HotelPredict AI`)

![Python](https://img.shields.io/badge/Python-3.10%2B-FFB323?style=for-the-badge&logo=python&logoColor=080808)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-171717?style=for-the-badge&logo=scikit-learn&logoColor=FFB323)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-171717?style=for-the-badge&logo=streamlit&logoColor=FFB323)
![Git LFS](https://img.shields.io/badge/Git%20LFS-Model%20Tracked-171717?style=for-the-badge&logo=git&logoColor=FFB323)

An end-to-end Machine Learning classification project and interactive **Streamlit** web dashboard that predicts whether a hotel room reservation will be **canceled** or **honored** based on booking, stay, pricing, and guest history attributes.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset & Feature Engineering](#dataset--feature-engineering)
- [Model Pipeline & Evaluation](#model-pipeline--evaluation)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Author](#author)

---

## Overview

Hotel cancellations create significant revenue volatility and inventory planning challenges in the hospitality industry. This project builds a complete ML workflow—from exploratory data analysis, cleaning, and feature engineering in `classification project .ipynb` to an interactive prediction interface in `app.py` powered by the serialized scikit-learn pipeline (`hotel_cancellation_model.pkl`).

---

## Features

- **Interactive Prediction Dashboard**: Select hotel type, arrival date, lead time, stay duration, guest count, market segment, deposit type, ADR, special requests, and prior booking history to get instant cancellation risk predictions.
- **Automated Feature Engineering**: Dynamically derives `total_guests`, `total_nights`, `is_family`, `is_long_stay`, `total_previous_bookings`, `has_previous_booking`, `previous_cancellation_rate`, `has_agent`, `arrival_day_name`, and `arrival_season` from raw user inputs.
- **Probability & Risk Output**: Displays predicted class (`Likely to Cancel` vs. `Likely to Honor`), probability score, and a structured booking summary.
- **Model Details & Architecture View**: Documents the preprocessing pipeline, evaluation metrics, and technology stack directly inside the app.

---

## Dataset & Feature Engineering

- **Source File**: `hotel_bookings.csv`
- **Raw Dimensions**: `119,390` rows × `32` columns (`37.04%` overall cancellation rate)
- **Target Variable**: `is_canceled` (`1` = Canceled, `0` = Not Canceled)
- **Preprocessed Feature Groups (39 features)**:
  - **20 Continuous Features**: `lead_time`, `arrival_date_year`, `arrival_date_week_number`, `arrival_date_day_of_month`, `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `babies`, `previous_cancellations`, `previous_bookings_not_canceled`, `booking_changes`, `days_in_waiting_list`, `adr`, `required_car_parking_spaces`, `total_of_special_requests`, `total_guests`, `total_nights`, `total_previous_bookings`, `previous_cancellation_rate`
  - **13 Categorical Features**: `hotel`, `arrival_date_month`, `meal`, `country`, `market_segment`, `distribution_channel`, `reserved_room_type`, `assigned_room_type`, `deposit_type`, `agent`, `customer_type`, `arrival_day_name`, `arrival_season`
  - **6 Binary Features**: `is_repeated_guest`, `has_agent`, `has_company`, `is_family`, `is_long_stay`, `has_previous_booking`

---

## Model Pipeline & Evaluation

All models were wrapped in a unified scikit-learn `Pipeline` using `ColumnTransformer`:
- `StandardScaler` on continuous numerical features
- `OneHotEncoder(handle_unknown="ignore")` on categorical features
- Passthrough on binary features

### Model Comparison (from `classification project .ipynb`)

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.8862** | **0.7935** | 0.6928 | **0.7397** | **0.9370** | **0.8184** |
| Gradient Boosting | 0.8768 | 0.7571 | **0.6951** | 0.7248 | 0.9314 | 0.8003 |
| Decision Tree | 0.8421 | 0.6617 | 0.6613 | 0.6615 | 0.7811 | 0.5184 |
| Logistic Regression | 0.8479 | 0.7092 | 0.5902 | 0.6442 | 0.9043 | 0.7353 |
| KNN | 0.8273 | 0.6296 | 0.6311 | 0.6303 | 0.8583 | 0.6276 |

The tuned **Random Forest Classifier** pipeline is saved to `hotel_cancellation_model.pkl` via `joblib`.

---

## Project Structure

```text
classification-project/
├── app.py                           # Streamlit web dashboard
├── classification project .ipynb    # EDA, feature engineering, model training & evaluation
├── hotel_bookings.csv               # Hotel booking dataset
├── hotel_cancellation_model.pkl     # Trained Random Forest pipeline (tracked via Git LFS)
├── requirements.txt                 # Python dependencies
├── .gitattributes                   # Git LFS configuration for large files
├── .gitignore                       # Git ignore rules
└── README.md                        # Project documentation
```

---

## Getting Started

### 1. Clone the Repository (with Git LFS)

Because `hotel_cancellation_model.pkl` is stored using Git LFS, make sure Git LFS is installed before pulling:

```bash
git lfs install
git clone https://github.com/rahan1506/classification-project.git
cd classification-project
git lfs pull
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
```

Activate the environment:

- **Windows (PowerShell)**:
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux**:
  ```bash
  source .venv/bin/activate
  ```

Install required packages:

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit App

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`.

---

## Author

**RAHAN S**  
GitHub: [@rahan1506](https://github.com/rahan1506)
