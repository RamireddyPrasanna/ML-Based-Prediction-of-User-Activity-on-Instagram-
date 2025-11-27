import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from streamlit_lottie import st_lottie
import json

# Title of the app
st.title("Predicting Active and Inactive Instagram Users")

# Function to load Lottie animation
def load_lottiefile(filepath: str):
    with open(filepath, "r") as f:
        return json.load(f)

# Load Lottie animation for the dashboard
lottie_animation = load_lottiefile("C:/Users/gulig/Desktop/Projects2k25/Instagram-Reach-Analysis-main/Animation - 1726682011550.json")

# Display the Lottie animation on the dashboard
st_lottie(lottie_animation, speed=1, width=None, height=None, key=None)

# Sidebar for file uploader
st.sidebar.title("File Uploader")
uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")

if uploaded_file:
    # Load the dataset
    data = pd.read_csv(uploaded_file, encoding='latin1')

    # Create synthetic target 'Active_Status'
    threshold_profile_visits = 50
    threshold_likes = 100
    threshold_follows = 20

    data['Active_Status'] = (data['Profile Visits'] > threshold_profile_visits) & \
                            (data['Likes'] > threshold_likes) & \
                            (data['Follows'] > threshold_follows)
    data['Active_Status'] = data['Active_Status'].apply(lambda x: 'Active' if x else 'Inactive')

    # Menu Options
    st.sidebar.title("Navigation")
    menu = st.sidebar.radio("Go to", ['Data Visualization', 'Models', 'Model Comparison', 'Forecasting'])

    # Initialize accuracy_results to store model results globally
    accuracy_results = {}

    # Define the relevant features for scaling (the 3 features for forecasting)
    forecast_features = ['Profile Visits', 'Likes', 'Follows']

    # Define features and target variable
    X = data[forecast_features]
    y = data['Active_Status']

    # Split the data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Standardize only the selected features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Dictionary to hold models and their names
    models = {
        'Logistic Regression': LogisticRegression(random_state=42),
        'Support Vector Machine': SVC(random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42)
    }

    # Perform GridSearchCV to fine-tune the SVM model
    param_grid = {'C': [0.1, 1, 10,94], 'kernel': ['linear', 'rbf'], 'gamma': [0.001, 0.01, 0.1, 1]}
    grid_search_svm = GridSearchCV(SVC(random_state=42), param_grid, refit=True, verbose=1, cv=5)
    grid_search_svm.fit(X_train_scaled, y_train)

    # Update the SVM model with the best parameters
    best_svm_model = grid_search_svm.best_estimator_
    models['Gradient boosting'] = best_svm_model

    # Evaluate each model
    for model_name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        accuracy_results[model_name] = accuracy

    # Data Visualization Section
    if menu == 'Data Visualization':
        st.subheader('Data Visualization')
        st.write(data.head())  # Show data preview

        # Visualization 1: Profile Visits Distribution
        fig, ax = plt.subplots()
        sns.histplot(data['Profile Visits'], kde=True, color='blue', ax=ax)
        ax.set_title('Distribution of Profile Visits')
        st.pyplot(fig)

        # Visualization 2: Likes Distribution by Active Status
        fig, ax = plt.subplots()
        sns.boxplot(x='Active_Status', y='Likes', data=data, ax=ax)
        ax.set_title('Likes Distribution by Active Status')
        st.pyplot(fig)

        # Visualization 3: Scatter Plot Follows vs Likes
        fig, ax = plt.subplots()
        sns.scatterplot(x='Follows', y='Likes', hue='Active_Status', data=data, ax=ax)
        ax.set_title('Follows vs Likes by Active Status')
        st.pyplot(fig)

    # Models Section
    elif menu == 'Models':
        st.subheader('Model Training and Evaluation')

        for model_name, model in models.items():
            y_pred = model.predict(X_test_scaled)
            st.subheader(f"{model_name} Results")
            st.write(f"Accuracy: {accuracy_results[model_name] * 100:.2f}%")
            st.text(classification_report(y_test, y_pred))

            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt='d', cmap='coolwarm', xticklabels=['Active', 'Inactive'], yticklabels=['Active', 'Inactive'], ax=ax)
            ax.set_title(f'Confusion Matrix: {model_name}')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            st.pyplot(fig)

    # Model Comparison Section
    elif menu == 'Model Comparison':
        st.subheader('Model Comparison: Accuracy')

        # Bar chart to compare model accuracy
        model_names = list(accuracy_results.keys())
        accuracies = list(accuracy_results.values())

        fig, ax = plt.subplots()
        sns.barplot(x=model_names, y=accuracies, palette='coolwarm', ax=ax)
        ax.set_title('Model Comparison: Accuracy')
        ax.set_ylabel('Accuracy')
        ax.set_xlabel('Models')
        st.pyplot(fig)

    # Forecasting Section
    elif menu == 'Forecasting':
        st.subheader('Forecasting')

        # Inputs for the forecast
        st.write("Enter user activity details for forecasting:")
        profile_visits = st.slider("Profile Visits", int(data['Profile Visits'].min()), int(data['Profile Visits'].max()), step=1)
        likes = st.slider("Likes", int(data['Likes'].min()), int(data['Likes'].max()), step=1)
        follows = st.slider("Follows", int(data['Follows'].min()), int(data['Follows'].max()), step=1)

        # Input for forecasting
        user_input = [[profile_visits, likes, follows]]
        user_input_scaled = scaler.transform(user_input)

        # Prediction using the best model
        best_model_name = max(accuracy_results, key=accuracy_results.get)
        best_model = models[best_model_name]
        forecast = best_model.predict(user_input_scaled)

        st.write(f"The predicted user activity status is: **{forecast[0]}**")
