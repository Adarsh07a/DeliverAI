# 🚀 DeliverAI – Food Delivery Time Prediction System

DeliverAI is a machine learning-powered web application that predicts food delivery time using real-world factors such as distance, preparation time, weather conditions, traffic levels, and courier experience.

This project demonstrates a complete **end-to-end Machine Learning pipeline** — from data preprocessing and model training to deployment with an interactive and visually stunning **Streamlit UI**.

---

## 🎯 Project Overview

In modern food delivery systems, accurate delivery time estimation is crucial for customer satisfaction and operational efficiency.

DeliverAI solves this problem using a **Random Forest Regression model** that learns patterns from historical delivery data and provides real-time predictions.

---

## ✨ Key Features

- ⚡ Real-time delivery time prediction  
- 🎨 Modern and attractive Streamlit UI (dark theme + glassmorphism)  
- 📊 Dynamic feature importance visualization  
- 📉 Confidence estimation using Random Forest variance  
- 🌦 Weather & traffic-based predictions  
- 🧠 Clean and optimized ML pipeline  

---

## 🧠 Machine Learning Model

- **Algorithm:** Random Forest Regressor  
- **Estimators:** 100 trees  
- **Target Variable:** Delivery Time (minutes)

### 📌 Features Used:
- Distance (km)  
- Preparation Time (minutes)  
- Courier Experience (years)  
- Weather Conditions:
  - Foggy  
  - Rainy  
  - Snowy  
  - Windy  
- Traffic Levels:
  - Low  
  - Medium  

---

## 🖥️ Tech Stack

| Technology     | Usage |
|----------------|------|
| Python         | Core programming |
| Streamlit      | Web app UI |
| Scikit-learn   | Machine learning |
| Pandas         | Data preprocessing |
| NumPy          | Numerical operations |
| Joblib         | Model serialization |

---

## 📁 Project Structure

DeliverAI/
│── app.py # Streamlit application
│── rf_model.pkl # Trained Random Forest model
│── Food_Delivery_Times.csv # Dataset
│── requirements.txt # Dependencies
│── README.md # Project documentation

📊 How It Works

User inputs delivery details:

Distance
Preparation Time
Courier Experience
Weather
Traffic
Input data is converted into numerical format
Model predicts delivery time using Random Forest


Output displayed with:

Estimated time
Confidence score
Prediction range


📸 UI Highlights:

Dark futuristic theme
Gradient-based hero section
Interactive sliders and dropdowns
Real-time prediction panel
Confidence meter
Feature importance visualization


📈 Example Prediction:

Feature	Value
Distance	7 km
Preparation Time	15 min
Courier Experience	3 years
Weather	Rainy
Traffic	Medium

➡️ Predicted Delivery Time: ~30–35 minutes

📉 Model Performance
Average error: ~±2 minutes
Handles non-linear relationships effectively
Robust to noise due to ensemble learning


🔮 Future Enhancements: 

📊 SHAP-based model explainability
🌍 Map-based distance input (Google Maps API)
☁️ Cloud deployment (AWS / Streamlit Cloud)
📱 Mobile responsive UI improvements
🔐 User authentication system
📦 API integration (FastAPI backend)


🧠 Learning Outcomes:

End-to-end ML project development
Feature engineering & encoding
Model training and evaluation
UI development with Streamlit
Model deployment
🙌 Acknowledgements
Inspired by real-world food delivery systems
Built as part of an AI/ML learning journey
👨‍💻 Author

Adarsh Paul
B.Tech (AI & ML) Student

⭐ Support

If you found this project useful:

⭐ Star this repository
🍴 Fork it
📢 Share it