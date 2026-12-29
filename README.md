# ❤️ Heart Disease Prediction Using Machine Learning

## 📌 Project Overview

The **Heart Disease Prediction System** is a Machine Learning-based project designed to predict the possibility of heart disease using patient health information.

This project analyzes various medical attributes such as age, gender, blood pressure, cholesterol, smoking habits, BMI, glucose level, and other health-related factors to predict the likelihood of heart disease.

The project uses Python and Machine Learning techniques to build a predictive model and provides a user-friendly interface using Flask.

## 🎯 Objectives

- To predict the possibility of heart disease using Machine Learning.
- To analyze patient health-related information.
- To understand the relationship between medical attributes and heart disease.
- To build an interactive web application using Flask.
- To provide quick predictions based on user input.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical operations |
| Pandas | Data manipulation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| Flask | Web application development |
| HTML | Frontend development |
| CSS | Styling |
| Pickle | Model serialization |

## 📂 Dataset Information

**Dataset Name:** `heart_stroke_disease.csv`

The dataset contains:
- Total Records: 4,238
- Total Features: 16

### Dataset Attributes

| Feature | Description |
|---|---|
| Gender | Patient gender |
| age | Patient age |
| education | Education level |
| currentSmoker | Smoking status |
| cigsPerDay | Cigarettes per day |
| BPMeds | Blood pressure medication |
| prevalentStroke | Previous stroke history |
| prevalentHyp | Hypertension status |
| diabetes | Diabetes status |
| totChol | Total cholesterol |
| sysBP | Systolic blood pressure |
| diaBP | Diastolic blood pressure |
| BMI | Body Mass Index |
| heartRate | Heart rate |
| glucose | Glucose level |
| Heart_ stroke | Target variable |

## ⚙️ Project Workflow

1. Import the required Python libraries.
2. Load the dataset using Pandas.
3. Perform data cleaning and preprocessing.
4. Handle missing values.
5. Perform Exploratory Data Analysis (EDA).
6. Encode categorical variables.
7. Split the dataset into training and testing data.
8. Train the Machine Learning model.
9. Evaluate model performance.
10. Save the trained model using Pickle.
11. Develop the Flask web application.
12. Display prediction results on the frontend.

## 🤖 Machine Learning Concepts Used

- Classification
- Train-Test Split
- Data Preprocessing
- Feature Selection
- Model Training
- Model Evaluation
- Confusion Matrix
- Accuracy Score

## 📁 Project Structure

```text
Heart-Disease-Prediction/
│
├── app.py
├── train_model.py
├── heart_stroke_disease.csv
├── heart_model.pkl
├── requirements.txt
├── README.md
│
└── templates/
    └── index.html
```

## 🚀 Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/USERNAME/Heart-Disease-Prediction.git
```

### Step 2: Open the Project Folder

```bash
cd Heart-Disease-Prediction
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Flask Application

```bash
python app.py
```

### Step 5: Open in Browser

```text
http://127.0.0.1:5000/
```

## 📊 Model Evaluation

The Machine Learning model can be evaluated using:

- Accuracy Score
- Confusion Matrix
- Precision
- Recall
- F1-Score

Actual performance metrics depend on the trained model and test dataset.

## 🌟 Key Features

- User-friendly interface.
- Patient health information input.
- Machine Learning-based prediction.
- Flask web application.
- Fast prediction results.
- Data-driven analysis.

## 🔮 Future Enhancements

- Improve prediction accuracy through model optimization.
- Add more Machine Learning algorithms.
- Create interactive dashboards.
- Deploy the application online.
- Improve the user interface and experience.

## 👨‍💻 Author

**Aravind Kumar**

Machine Learning | Python | Flask | Data Science

## ⚠️ Disclaimer

This project is developed for educational and learning purposes only. Predictions are not medical diagnoses and should not replace professional medical advice.

---

⭐ If you find this project useful, consider giving this repository a star!
