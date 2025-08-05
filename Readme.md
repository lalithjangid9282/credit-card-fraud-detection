Credit Card Fraud Detection
Project Overview
This project aims to detect fraudulent credit card transactions from a highly imbalanced dataset using machine learning. We explore two different approaches: an unsupervised anomaly detection model (Isolation Forest) and a supervised classification model (Logistic Regression). The final model is deployed in a simple, interactive web application built with Streamlit.

The primary challenge of this project is the severe class imbalance, where the number of fraudulent transactions is extremely low compared to normal transactions.

File Structure
credit_card_fraud_detection/
├── app.py                              # The Streamlit web application
├── creditcard.csv                      # The dataset file
├── models/
│   ├── logistic_model.pkl              # The saved Logistic Regression model
│   └── scaler.pkl                      # The saved StandardScaler object
├── notebooks/
│   └── Credit Card Fraud.py            # The script for model training and evaluation
├── images/
│   ├── Isolation Forest confusion Matrix.png
│   ├── Logistic Regression Confusion Matrix.png
│   └── Output Screenshot.png           # Screenshot of the code's output
├── Project Description- Credit Card Fraud Detection.docx
├── README.md                           # Project README file
├── requirements.txt                    # Required Python libraries
└── LICENSE                             # (Optional) License file

Tech Stack
The project is built using the following libraries and tools:

Python: The core programming language.

pandas: For data manipulation and analysis.

numpy: For numerical operations.

scikit-learn: The machine learning library used for building and evaluating models.

matplotlib & seaborn: For data visualization and plotting confusion matrices.

joblib: For saving and loading the trained machine learning model and scaler.

Streamlit: For creating the interactive web application.

Dataset
The dataset used in this project is the Credit Card Fraud Detection Dataset from Kaggle. It contains anonymized transaction data with features V1 to V28 (PCA features), the Amount of the transaction, and the Class label (0 for normal, 1 for fraud).

How to Run the Project
Prerequisites
You need Python installed on your system. It is recommended to use a virtual environment.

Clone the repository:

git clone <your-repository-url>
cd <your-repository-name>

Install the required libraries:

pip install -r requirements.txt

Running the Web Application
Before you can run the web application, you must first train the model and save the necessary files (logistic_model.pkl and scaler.pkl).

Train the model:

python "notebooks/Credit Card Fraud.py"

This script will train the models, print the evaluation reports, and save the model files in the project directory.

Run the Streamlit app:

streamlit run app.py

The application will open in your web browser. You can enter transaction details and click the "Predict" button to see the model's prediction.

Model Evaluation
The project focuses on key metrics for imbalanced datasets, such as Precision, Recall, and F1-Score. The Logistic Regression model with class_weight='balanced' was chosen as the final model due to its superior performance in detecting fraudulent transactions (high recall) compared to the Isolation Forest model.

Model Evaluation Output
Here is a screenshot of the evaluation reports for both the Isolation Forest and Logistic Regression models, demonstrating their performance on the test data.

![Output Screenshot of Classification Reports](images/Output Screenshot.png)