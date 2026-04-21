# E-Commerce Demand Forecasting: Big Data & AI Pipeline
An end-to-end scalable pipeline designed to ingest millions of e-commerce records, process them through a Big Data lake, and perform advanced demand forecasting using Deep Learning models (LSTM, BiLSTM, GRU).

## 🚀 Project Architecture
The project follows a modular architecture covering the entire data lifecycle:

1.  **Ingestion Layer:** Python Kafka Producer for high-speed record streaming.
2.  **Processing Layer:** PySpark Structured Streaming for real-time parsing.
3.  **Storage Layer:** Hadoop HDFS (Parquet) for resilient data lake storage.
4.  **Feature Engineering:** PySpark batch processing for time-series extraction.
5.  **AI Modeling Layer:** Deep Learning (LSTM/BiLSTM/GRU) for demand projection.
6.  **Presentation Layer:** Streamlit interactive command center.

---

## 🛠️ Tech Stack
*   **Big Data:** Apache Kafka, Apache Spark, Hadoop HDFS, Docker.
*   **Deep Learning:** PyTorch (Neural Networks), Scikit-Learn (Scaling).
*   **Frontend:** Streamlit, Plotly (Vibrant interactive charts).

---

## 📦 Pipeline Phases

### 1-4. Big Data Pipeline & Feature Engineering
**Scripts:** `kafka/producer.py`, `spark/stream_processor.py`, `spark/feature_engineering.py`
The system ingests and processes millions of Olist records into daily momentum metrics (Rolling Averages, Lags). 
**Output:** `data/features/final_features.csv`.

### 5. Deep Learning Model Training
**Folder:** `model/`
The project implements and compares three different Recurrent Neural Network (RNN) architectures to determine the best predictor for e-commerce demand:
- **LSTM (Long Short-Term Memory):** Captures long-range dependencies in historical sales.
- **BiLSTM (Bidirectional LSTM):** Analyzes sales trends in both forward and backward time directions for deeper pattern recognition.
- **GRU (Gated Recurrent Unit):** A more efficient, streamlined RNN architecture for high-speed inference.

**Training Output:** Serialized `.pt` brain files stored in the `models/` directory.

### 6. Predictive Command Center (Dashboard)
**Script:** `dashboard/app.py`
An interactive Streamlit-based interface that acts as the final inference engine.
- **Visual Analytics:** Real-time historical trend analysis and category-wise breakdowns.
- **Live AI Predictor:** Users can select a specific future date, triggering the neural network to perform inference on a 30-day "lookback" tensor to predict the top 5 product categories in demand.
- **English Translation:** Automatically maps internal Portuguese category names to readable English strings for business decision-making.

---

## ⚙️ Installation & Usage

### 1. Setup Environment
```bash
git clone <repo-url>
pip install -r requirements.txt
```

### 2. Infrastructure (Docker)
```bash
docker-compose up -d
```

### 3. Execution Flow
1. **Ingest Data:** `python kafka/producer.py`
2. **Process Stream:** `spark-submit spark/stream_processor.py`
3. **Generate Features:** `python spark/feature_engineering.py`
4. **Train AI Models:** `python model/train_lstm.py` (or bilstm/gru)
5. **Launch Dashboard:** `streamlit run dashboard/app.py`
