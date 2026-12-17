<div align="center">

# HotelPredict AI — Hotel Booking Cancellation Prediction

**End-to-end Machine Learning web app using Random Forest Classification & Streamlit to predict hotel booking cancellations.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-FFB323?style=for-the-badge&logo=python&logoColor=080808)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline-171717?style=for-the-badge&logo=scikit-learn&logoColor=FFB323)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-171717?style=for-the-badge&logo=streamlit&logoColor=FFB323)](https://streamlit.io/)
[![Git LFS](https://img.shields.io/badge/Git%20LFS-Model%20Tracked-171717?style=for-the-badge&logo=git&logoColor=FFB323)](https://git-lfs.com/)

[Overview](#overview) • [Pipeline Architecture](#pipeline-architecture) • [Model Performance](#model-performance) • [Dataset & Features](#dataset--features) • [Getting Started](#getting-started)

</div>

---

## Overview

Unexpected hotel booking cancellations directly impact room inventory planning, dynamic pricing, and revenue forecasting. **HotelPredict AI** addresses this challenge through a complete Machine Learning classification workflow—combining exploratory data analysis, data cleaning, domain feature engineering, and model benchmarking in [`classification project .ipynb`](classification%20project%20.ipynb) with an interactive **Streamlit** dashboard in [`app.py`](app.py).

Given a reservation's stay details, lead time, pricing (`ADR`), deposit policy, and guest booking history, the application predicts in real time whether the booking is **Likely to Cancel** or **Likely to Honor**, along with its probability score.

### Key Highlights

| Metric / Capability | Details |
| :--- | :--- |
| **Dataset Scope** | `119,390` raw hotel reservations (`37.04%` cancellation rate) |
| **Model Architecture** | `ColumnTransformer` + `RandomForestClassifier` (`200` estimators) |
| **Best Performance** | **88.62%** Accuracy · **0.7397** F1 Score · **0.9370** ROC-AUC |
| **Feature Pipeline** | `39` preprocessed features (`20` continuous, `13` categorical, `6` binary) |
| **Cross-Platform UI** | Consistent dark Amber-Gold theme enforced via `.streamlit/config.toml` |

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Reservation Inputs<br/>(Streamlit Form)"] --> B["Feature Engineering<br/>(Nights, Guests, Season, Rates)"]
    B --> C["ColumnTransformer<br/>StandardScaler + OneHotEncoder"]
    C --> D["Random Forest Classifier<br/>(hotel_cancellation_model.pkl)"]
    D --> E["Prediction Outcome<br/>(Cancel / Honor + Probability)"]
```

1. **Preprocessing (`ColumnTransformer`)**:
   - **Continuous Features (`20`)**: Standardized with `StandardScaler`.
   - **Categorical Features (`13`)**: Encoded with `OneHotEncoder(handle_unknown="ignore")`.
   - **Binary Features (`6`)**: Passed through directly without scaling.
2. **Real-Time Feature Derivation (`app.py`)**:
   - Automatically computes `total_guests`, `total_nights`, `is_family`, `is_long_stay`, `total_previous_bookings`, `has_previous_booking`, `previous_cancellation_rate`, `has_agent`, `arrival_day_name`, `arrival_date_week_number`, and `arrival_season` from user selections.
3. **Cross-Version Model Compatibility**:
   - Includes a custom unpickling compatibility layer in `app.py` so `hotel_cancellation_model.pkl` loads cleanly across newer `scikit-learn` versions without retraining.

---

## Application Pages

- **Dashboard**: Two-column prediction workspace featuring a structured reservation input form, optional secondary room/history parameters, real-time classification outcome (`Likely to Cancel` vs. `Likely to Honor`), probability bar, and booking summary.
- **Model Details**: Editorial overview of the Random Forest pipeline, preprocessing steps, evaluation metrics, and technology stack.
- **Contact**: Developer profile and repository links.

---

## Model Performance

Five classification algorithms were trained and evaluated on the cleaned split (`28,898` training / `7,225` testing records) in [`classification project .ipynb`](classification%20project%20.ipynb):

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(Selected)* | **0.8862** | **0.7935** | 0.6928 | **0.7397** | **0.9370** | **0.8184** |
| Gradient Boosting | 0.8768 | 0.7571 | **0.6951** | 0.7248 | 0.9314 | 0.8003 |
| Decision Tree | 0.8421 | 0.6617 | 0.6613 | 0.6615 | 0.7811 | 0.5184 |
| Logistic Regression | 0.8479 | 0.7092 | 0.5902 | 0.6442 | 0.9043 | 0.7353 |
| K-Nearest Neighbors (KNN) | 0.8273 | 0.6296 | 0.6311 | 0.6303 | 0.8583 | 0.6276 |

---

## Dataset & Features

- **Source Dataset**: [`hotel_bookings.csv`](hotel_bookings.csv) (`119,390` rows × `32` columns)
- **Target Variable**: `is_canceled` (`1` = Canceled, `0` = Not Canceled)

<details>
<summary><strong>View all 39 model input features by group</strong></summary>

- **Continuous Numerical Features (`20`)**:  
  `lead_time`, `arrival_date_year`, `arrival_date_week_number`, `arrival_date_day_of_month`, `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `babies`, `previous_cancellations`, `previous_bookings_not_canceled`, `booking_changes`, `days_in_waiting_list`, `adr`, `required_car_parking_spaces`, `total_of_special_requests`, `total_guests`, `total_nights`, `total_previous_bookings`, `previous_cancellation_rate`
- **Categorical Features (`13`)**:  
  `hotel`, `arrival_date_month`, `meal`, `country`, `market_segment`, `distribution_channel`, `reserved_room_type`, `assigned_room_type`, `deposit_type`, `agent`, `customer_type`, `arrival_day_name`, `arrival_season`
- **Binary Features (`6`)**:  
  `is_repeated_guest`, `has_agent`, `has_company`, `is_family`, `is_long_stay`, `has_previous_booking`

</details>

---

## Project Structure

```text
classification-project/
├── .streamlit/
│   └── config.toml                  # Enforced dark theme across all devices
├── app.py                           # Streamlit web dashboard & model inference
├── classification project .ipynb    # EDA, feature engineering, training & evaluation
├── hotel_bookings.csv               # Hotel booking dataset
├── hotel_cancellation_model.pkl     # Serialized Random Forest pipeline (Git LFS)
├── requirements.txt                 # Project dependencies
├── .gitattributes                   # Git LFS tracking configuration
├── .gitignore                       # Git ignore rules
└── README.md                        # Project documentation
```

---

## Getting Started

### Prerequisites

- Python `3.10+`
- [Git LFS](https://git-lfs.com/) (required to download `hotel_cancellation_model.pkl`)

### 1. Clone the Repository

```bash
git lfs install
git clone https://github.com/rahan1506/classification-project.git
cd classification-project
git lfs pull
```

### 2. Create & Activate a Virtual Environment

```bash
python -m venv .venv
```

- **Windows (PowerShell)**:
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux**:
  ```bash
  source .venv/bin/activate
  ```

### 3. Install Dependencies & Launch

```bash
pip install -r requirements.txt
streamlit run app.py
```

Once running, open `http://localhost:8501` in your browser.

---

## Author

**RAHAN S**  
GitHub: [@rahan1506](https://github.com/rahan1506)
