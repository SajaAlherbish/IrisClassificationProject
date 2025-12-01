# 🌸 Iris Species Classification Project

## 📌 Overview

This project implements a **machine learning classification model** to
predict the species of an Iris flower based on its measurements.\
In addition to the model, a lightweight and user-friendly **Flask-based
web interface** allows users to input measurements and receive immediate
predictions.

This project demonstrates: - Data preprocessing\
- Model training and evaluation\
- Object-oriented programming (OOP) approach\
- Integration of ML model with a web application\
- GUI built with Flask for interactive prediction

------------------------------------------------------------------------

## 📊 Dataset

We use the classic **Iris dataset** containing 150 samples of three
species:

-   *Iris-setosa*\
-   *Iris-versicolor*\
-   *Iris-virginica*

Each sample contains four features: - Sepal Length (cm)\
- Sepal Width (cm)\
- Petal Length (cm)\
- Petal Width (cm)

------------------------------------------------------------------------

## 🤖 Model

The classification model (Logistic Regression) was trained using the iris dataset.

Key steps included: - Loading and exploring the dataset\
- Splitting into training and testing sets\
- Model training using scikit-learn\
- Performance evaluation (accuracy score, confusion matrix.)\
- Saving the trained model for later use in the Flask app

The model is encapsulated using **object-oriented programming
principles**, making the code modular and easier to maintain.

------------------------------------------------------------------------

## 🖥️ Flask Web Application

A simple GUI built using **Flask** allows users to interact with the
model.

### Features:

-   Input form for all four flower measurements
-   Server-side prediction using the trained model
-   Clean and intuitive interface
-   Real-time display of predicted species

### Run the Flask App:

``` bash
python app.py
```

The application will start at:

    http://127.0.0.1:5000/

------------------------------------------------------------------------

## 🚀 How to Use

1.  Clone or download the repository\

2.  Install dependencies:

    ``` bash
    pip install -r requirements.txt
    ```

3.  Run the Flask server:

    ``` bash
    python app.py
    ```

4.  Open your browser and go to:

        http://localhost:5000

5.  Enter flower measurements and get instant predictions!

------------------------------------------------------------------------

## 📦 Dependencies

-   Python 3.x
-   Flask
-   scikit-learn
-   pandas
-   numpy
-   joblib 

Install using:

``` bash
pip install flask scikit-learn pandas numpy
```

------------------------------------------------------------------------

## 📝 Notes

-   The project follows an OOP structure to keep training, prediction,
    and data handling modular.
-   The trained model is serialized and loaded by the Flask app for
    real-time inference.

------------------------------------------------------------------------

## 👥 Team Members
- Saja Alherbish  
- Aryam Aldayhani  
- Razan Alomari  
- Alanoud Almazrua 




