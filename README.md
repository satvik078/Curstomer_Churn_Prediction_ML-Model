# Curstomer_Churn_Prediction_ML-Model


Customer churn is one of the biggest challenges for subscription-based businesses such as telecom, banking, SaaS and streaming services.
This project builds a Neural Network–based machine learning model to predict whether a customer will churn, enabling businesses to take proactive retention actions.

## 🚀 Project Highlights

End-to-end Deep Learning Pipeline

Data Cleaning, Encoding & Feature Engineering

Feature Scaling using StandardScaler

Neural Network Models (Basic & Enhanced)

Performance Evaluation using ROC Curve & AUC Score

Ready for Deployment (optimized_churn_model.h5)

## 📂 Dataset

The dataset used is Churn_Modelling.csv, containing:

Demographic Info – Gender, Age, Geography

Account Details – Tenure, Balance, Credit Score

Service Information – Active membership, products, card type

Billing Info – Estimated monthly charges

Target Variable – Exited (1 = Churned, 0 = Not Churned)

## Rows removed during cleaning:

RowNumber

CustomerId

Surname

## Categorical features encoded using One-Hot Encoding with drop_first=True.

## 🧠 Tech Stack

Python

TensorFlow / Keras

Pandas, NumPy

Matplotlib, Seaborn

Scikit-Learn (StandardScaler, Train-Test Split)

Google Colab

## 🔄 Workflow
1. Data Loading
db = pd.read_csv('/content/drive/MyDrive/Colab Notebooks/Churn_Modelling.csv')

2. Cleaning
db.drop(columns=['RowNumber','CustomerId','Surname'], inplace=True)

3. Encoding
db = pd.get_dummies(db, columns=['Geography','Gender'], drop_first=True)

4. Splitting
X = db.drop('Exited', axis=1)
y = db['Exited']

5. Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

## 🤖 Model Architecture
🟦 Basic Neural Network
model = tf.keras.Sequential([
    tf.keras.layers.Dense(11, activation='relu', input_dim=11),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

## 🟩 Enhanced Neural Network
model_enhanced = tf.keras.Sequential([
    tf.keras.layers.Dense(512, activation='relu', input_dim=X_train_scaled.shape[1]),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

## Loss & Optimizer
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

## 📈 Evaluation Metrics

The following metrics were used:

Accuracy

Precision & Recall

F1 Score

ROC Curve

AUC Score

ROC Curve Example
fpr, tpr, thresholds = roc_curve(y_test, y_log_pred)
roc_auc = auc(fpr, tpr)


The project visualizes the ROC curve for both models to compare performance.

## 📊 Results

✔ The Enhanced Neural Network achieved higher performance than the basic model.
✔ ROC-AUC showed significant improvement.
✔ The model effectively separates churn vs non-churn behavior.

Accuracy Score for enhanced model: 0.8240

## Classification Report for enhanced model:

              precision    recall  f1-score   support

           0       0.87      0.92      0.89      1585
           1       0.60      0.47      0.53       415

    accuracy                           0.82      2000
   macro avg       0.73      0.69      0.71      2000
weighted avg       0.81      0.82      0.82      2000


## 📁 Project Structure
customer-churn-prediction/
│
├── data/
│   └── Churn_Modelling.csv
│
├── models/
│   └── churn_model.h5 (optional)
│
├── notebook/
│   └── Customer_churn.ipynb
│
├── README.md
└── requirements.txt

## ▶️ How to Run
1. Clone the repo
git clone https://github.com/your-username/customer-churn-prediction.git
cd customer-churn-prediction

2. Install dependencies
pip install -r requirements.txt

3. Open the notebook
jupyter notebook notebook/Customer_churn.ipynb

## 🔮 Future Improvements

Build API using Flask / FastAPI

Deploy on Streamlit, Render, or HuggingFace

Add hyperparameter tuning using KerasTuner

Try Gradient Boosting (XGBoost, LightGBM)

Add SHAP Explainability for feature importance

## 👤 Author

Satvik Pandey
📧 Email: Satvikpandey078@gmail.com