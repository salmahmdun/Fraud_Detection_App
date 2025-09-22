# 💰 FRAUD DETECTION SYSTEM (94% ACCURACY)
____________________________________________________________________________________________________________________

✒️ **Author:** Salma Hamdun | **Date:** 19/9/2025 | **Version:** 1.0
____________________________________________________________________________________________________________________

## 👋🏻Welcome to this Repo !!!!
### 🚕✈️ Let's take a look on the Demo of this project to make sense of what's this project about  

![This is the quick way to run the model](Assets/DemoRun.mp4)

- You can also take a look to these two images: <br>
        + This is for the Fraudulant prediction <br>
            <img src="Assets/FraudDetectedDemo.jpg" alt="Fraudulant Detection" width="600"><br>
        + This another prediction for a non-fraudulant prediction <br>
            <img src="Assets/NonFraudDemo.jpg" alt="Non-Fraudulant Detection" width="600">

____________________________________________________________________________________________________________________

## 1. Project Overview & Introduction :

### 👀**Project Overview**
End-to-end Machine learning WorkFlow means the entire pipeline from raw data to deployed model , not just training an isolated model , it includes the steps detailed below in the readme file & this project is a real project of end-to-end machine learning workFlow with **94% accuracy** , it's about Fraud Detection which is a real problem that this project aims to solve by predicting the Fraud transactions based on features (inputs) starting from the Raw data till the deployment.

### 📌 **Project goals**
- Build an end-to-end AI system for Fraud Detection (from raw data to deployment) using Python,MLFlow,Fast API and Docker
- Implement a modular pipline for data processing,feature engineering,training and evaluation
- Track experiments and scores and manage models with MLFlow 
- Develop a FastAPI  HTTP endpoint for real-time Fraud predictions
- Use Docker for containerizing the application for consistent deployment
- Use CI/CD for automate testing and deployment using GitHub actions 
- Build simple Gradio app to run the model as a user interface
- Reach the highest accuracy

### 🎓 **What You'll Learn**
- Larn how to handle imbalanced dataset which is a critical challenge in real-world Fraud Detection
- Follow Steps and gain experience and build professional project ready to deploy 
- Training and evaluating models using classification metrics (classification report,confusion matrix)
- Demonstrate the model using Gradio as a running sample

____________________________________________________________________________________________________________________

## 2.📋 **Prerequisites**

- **Python:** Basic to intermediate level
- **NumPy and pandas:** Array operations and data processing
- **ML Concepts:** Supervised learning fundamentals 
- **Docker:** for containerization
- **CI/CD:**for Github actions

____________________________________________________________________________________________________________________

## 3.📚 **Libraries**

```python
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report , confusion_matrix 
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import gradio as gr               
import joblib 
```

____________________________________________________________________________________________________________________

## 4.🔑 **Data insights**

| Feature Name      | Description                                                                                |
|-------------------|--------------------------------------------------------------------------------------------|
| `type`            | Type of transaction (`CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`)                |  
| `amount`          | Amount of the transaction                                                                  |
| `nameOrig`        | Customer ID of the originator (sender)                                                     |
| `oldbalanceOrg`   | Sender’s balance before the transaction                                                    |
| `newbalanceOrig`  | Sender’s balance after the transaction                                                     |
| `nameDest`        | Customer ID of the recipient (receiver)                                                    |
| `oldbalanceDest`  | Recipient’s balance before the transaction                                                 |
| `newbalanceDest`  | Recipient’s balance after the transaction                                                  |
| `isFraud`         | **Target variable:** 1 if the transaction is fraudulent, 0 otherwise                       |
| `isFlaggedFraud`  | 1 if the transaction was flagged as suspicious by the system, 0 otherwise                  |

____________________________________________________________________________________________________________________

## 5.🚀**ML end-to-end workFlow**

### **Definition:**
An end-to-end machine learning workflow covers the complete process of building, training, deploying, and maintaining a machine learning model. It ensures that raw data is transformed into a production-ready solution that can generate real-world predictions.

### **Steps Of the WorkFlow:**

#### *1st step : Problem Definition:*
    - Understanding the model goal and the problem.
    - Define the objective which is fraud detection in this project.

#### *2nd step : Data Collection*
    - Gather raw data from dataset.

#### *3rd step :Exploratory Data Analysis (EDA):*
    - Visualize data distributions and correlations.
    - Identify patterns and relationships.

#### *4th step :Feature Engineering & Selection:*
    - Encode categorical variables and scale , normalize numerical features, handle missing values.
    - Create new features & Select the most important features for model training.

#### *5th step :Model Selection & Training:*
    - Choose the appropriate algorithm which is logisttic regression in this project.
    - Train the model on training data and optimize using hyperparameter tuning.

#### *6th step :Experiment Tracking:*
    - Log experiments,parameters,metrics,& artifact(MLflow)
    - Compare runs to identify the best performing model.

#### *7th step :Serving Layer + UI:*
This layer is responsible for making the trained ML model accessible to users. It provides an interface for input & displays the output predictions.
        *Components:*
            - *API Server:*FastAPI service serving the ML model.
            - *User Interface (UI):* Web interface or Gradio dashboard where users can interact with the model.
            - *Model Inference:* Handles requests from the UI, runs the model, & returns predictions.
            - *Workflow:*
                        + User sends input data via UI or API.
                        + Serving layer receives input & preprocesses it.
                        + ML model predicts the output.
                        + Output is returned to the UI for display.
#### *8th step :Docker (Containerization):*
    - Package your application and all dependencies into a Docker container.
    - Ensures the app runs identically on any machine or cloud service.
    - Docker image is the artifact that CI/CD will build, test, and deploy.
#### *9th step :CI/CD-GitHub actions:*
    - Automates testing,building, and deployment processes to ensure smooth updates & reliable model serving.
        *Components:*
            + *GitHub Actions:* Automates workflows for code changes.
            + *Build Stage:* Packages the application and Docker image.
            + *Smoke Tests:* Runs basic tests to ensure critical functionality works.
            + *Push to Registry:* Pushes Docker image to Docker Hub or AWS ECR for deployment.
#### *10th and last step :AWS Deployment + End Users:*
    - Pull Docker image from registry (Docker Hub / ECR).
    - Deploy it on AWS ECS/Fargate, EC2, or Lambda.
    - End users access the app via API or UI.

____________________________________________________________________________________________________________________

## 6.📸**Images for EDA:**

- Shows bars for the fraud '1' and non-fraud '0' classes 
<img src="Assets/FraudVSNonFraud.png" alt="Targets bar" width="600">

- Shows the Flagged Fraud snd the flagged non-Frauds
<img src="Assets/FlaggedFraudVSnonFraud.png" alt="Flags for Fraud vs non-Fraud" width="600">

- Shows the Transactions types in the dataset.
<img src="Assets/transactionsType.png" alt="Transactions types" width="600">

- Shows Fraud Rate in front of types of Transactions
<img src="Assets/FraudRateVsType.png" alt="Fraud rate vsTransactions types" width="600">

- Shows the amount with (log scale)
<img src="Assets/ScaledAmount.png" alt="Amount(log scale)" width="600">

- Shows the target in front of the amounts under 50k
<img src="Assets/isFraudVSAmount.png" alt="isFraud vs amounts(under 50k)" width="600">

- Shows the Fraud distribution in front of transactions types
<img src="Assets/FraudDistVSTransactionType.png" alt="Fraud distribution vs Transactions Types" width="600">

- Shows the correlation Matrix between the features 
<img src="Assets/CorrelationMatrix.png" alt="Correlation matrix" width="600">

- Shows the confusion matrix evaluation for the model
<img src="Assets/ConfusionMatrix.png" alt="Confusion matrix" width="600">