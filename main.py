''' In this file i am going to develop Logistic algorithm using heart disease dataset '''
import numpy as np
import pandas as pd
import sklearn
import sys
import warnings
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

warnings.filterwarnings("ignore")


class LOGISTIC_REGRESSION:

    def __init__(self, path):
        try:
            self.path = path
            self.df = pd.read_csv(self.path)
            # Remove all rows containing null values
            self.df = self.df.dropna()

            print("\nDataset after removing null values:")
            print(self.df.isnull().sum())
            print("Dataset Shape:", self.df.shape)

            # Convert Gender into numeric values
            self.df['Gender'] = self.df['Gender'].map({
                'Male': 1,
                'Female': 0
            })
            print(self.df['education'].unique())
            print("Prevalent Stroke:")
            print(self.df['prevalentStroke'].unique())

            print("Heart Stroke:")
            print(self.df['Heart_ stroke'].unique())

            # Convert Education into numeric values
            self.df['education'] = self.df['education'].map({
                'uneducated': 0,
                'primaryschool': 1,
                'graduate': 2,
                'postgraduate': 3
            })

            # Convert Heart Stroke into numeric values
            self.df['Heart_ stroke'] = self.df['Heart_ stroke'].map({
                'No': 0,
                'yes': 1
            })

            # Convert Prevalent Stroke into numeric values
            self.df['prevalentStroke'] = self.df['prevalentStroke'].map({
                'no': 1,
                'yes': 2
            })
            self.X = self.df.iloc[:, :-1]
            self.y = self.df.iloc[:, -1]
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.X, self.y, test_size=0.2,
                                                                                    random_state=42)
            print(self.X_train.shape)
            print(self.X_test.shape)
            print(self.y_train.shape)
            print(self.y_test.shape)


        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f"Error is from: {er_lineno.tb_lineno} : due to: {er_type} : Reason: {er_msg}")

    def training(self):
        try:
            self.reg = LogisticRegression()
            self.reg.fit(self.X_train, self.y_train)
            # Train Performance
            sat_ans = self.reg.predict(self.X_train)
            print(f"Confusion Matrix : \n : {confusion_matrix(self.y_train, sat_ans)}")
            print(f"Train Accuracy was  : \n : {accuracy_score(self.y_train, sat_ans)}")
            print(f"Classification Report : \n : {classification_report(self.y_train, sat_ans)}")
        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f"Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}")

    def testing(self):
        try:
            sun_ans = self.reg.predict(self.X_test)
            print(f"Confusion Matrix : \n : {confusion_matrix(self.y_test, sun_ans)}")
            print(f"Test Accuracy was  : \n : {accuracy_score(self.y_test, sun_ans)}")
            print(f"Classification Report : \n : {classification_report(self.y_test, sun_ans)}")
        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f"Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}")

    def save_model(self):
        try:
            with open("HEART_STROKE_MODEL.pkl", "wb") as f:
                pickle.dump(self.reg, f)

            # load and test:
            with open("HEART_STROKE_MODEL.pkl", "rb") as p:
                model = pickle.load(p)
            sample = pd.DataFrame([[
                1,  # Gender (Male)
                45,  # Age
                2,  # Education (Graduate)
                1,  # Current Smoker (Yes)
                10,  # Cigarettes Per Day
                0,  # BP Medications (No)
                0,  # Prevalent Stroke (No)
                0,  # Prevalent Hypertension (No)
                0,  # Diabetes (No)
                220,  # Total Cholesterol
                120,  # Systolic BP
                80,  # Diastolic BP
                25.5,  # BMI
                75,  # Heart Rate
                85  # Glucose
            ]], columns=self.X.columns)

            prediction = model.predict(sample)

            if prediction[0] == 1:
                print("Heart Stroke Prediction: Yes")
            else:
                print("Heart Stroke Prediction: No")

        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f"Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}")
if __name__ == '__main__':

    try:
        dataset_path = "heart_stroke_disease.csv"

        anil = LOGISTIC_REGRESSION(dataset_path)
        anil.training()
        anil.testing()
        anil.save_model()

    except Exception as e:
        er_type, er_msg, er_lineno = sys.exc_info()
        print(f"Error is from: {er_lineno.tb_lineno} : due to: {er_type} : Reason: {er_msg}")