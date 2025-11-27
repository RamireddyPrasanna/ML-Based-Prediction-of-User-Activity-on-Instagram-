import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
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

        # Additional Pie Chart for Gender Distribution
        if 'Gender' in data.columns:
            st.subheader('Gender Distribution of Users')
            gender_distribution = data['Gender'].value_counts()
            fig, ax = plt.subplots(figsize=(6, 6))
            wedges, texts, autotexts = ax.pie(gender_distribution, labels=gender_distribution.index, autopct='%1.1f%%', colors=sns.color_palette('pastel'), startangle=90)
            ax.set_title('Gender Distribution')
            plt.axis('equal')
            plt.legend(wedges, gender_distribution.index, title="Genders", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
            st.pyplot(fig)

        # New Plot 1: Correlation Heatmap
        st.subheader('Correlation Heatmap')
        numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns
        if len(numeric_columns) > 0:
            corr = data[numeric_columns].corr()
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax)
            ax.set_title('Feature Correlation Heatmap')
            st.pyplot(fig)
        else:
            st.write("No numeric columns available for correlation.")

        # New Plot 2: Pairplot
        st.subheader('Pairplot (Relationships Between Features)')
        fig = sns.pairplot(data[['Profile Visits', 'Likes', 'Follows', 'Active_Status']], hue='Active_Status', palette='coolwarm')
        st.pyplot(fig)

        # New Plot 3: Violin Plot
        st.subheader('Violin Plot: Likes by Active Status')
        fig, ax = plt.subplots()
        sns.violinplot(x='Active_Status', y='Likes', data=data, palette='coolwarm', ax=ax)
        ax.set_title('Violin Plot of Likes by Active Status')
        st.pyplot(fig)

        # New Plot 4: Countplot of Active vs Inactive Users
        st.subheader('Count of Active vs Inactive Users')
        fig, ax = plt.subplots()
        sns.countplot(x='Active_Status', data=data, palette='pastel', ax=ax)
        ax.set_title('Count of Active vs Inactive Users')
        st.pyplot(fig)

        # New Plot 5: Bar Plot of Average Likes by Active Status
        st.subheader('Average Likes by Active Status')
        avg_likes = data.groupby('Active_Status')['Likes'].mean().reset_index()
        fig, ax = plt.subplots()
        sns.barplot(x='Active_Status', y='Likes', data=avg_likes, palette='pastel', ax=ax)
        ax.set_title('Average Likes by Active Status')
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

        # Pie Chart for Active vs Inactive Distribution
        st.subheader('Active vs Inactive Users Distribution')
        prediction_distribution = pd.Series(y_pred).value_counts()
        fig, ax = plt.subplots(figsize=(6, 6))
        wedges, texts, autotexts = ax.pie(prediction_distribution, labels=prediction_distribution.index, autopct='%1.1f%%', colors=['#66b3ff', '#ff9999'], startangle=90)
        ax.set_title('Active vs Inactive Users')
        plt.axis('equal')
        plt.legend(wedges, prediction_distribution.index, title="User Status", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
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

        # Best model predictions
        best_model_name = max(accuracy_results, key=accuracy_results.get)
        best_model = models[best_model_name]
        y_pred_best = best_model.predict(X_test_scaled)

        # Donut chart for Active vs Inactive users
        prediction_distribution = pd.Series(y_pred_best).value_counts()
        fig, ax = plt.subplots(figsize=(6, 6))
        wedges, texts, autotexts = ax.pie(prediction_distribution, labels=prediction_distribution.index, autopct='%1.1f%%', colors=['#66b3ff','#ff9999'], startangle=90)
        centre_circle = plt.Circle((0,0),0.70,fc='white')
        fig.gca().add_artist(centre_circle)
        ax.set_title(f'Donut Chart: Active vs Inactive Users ({best_model_name})')
        plt.axis('equal')
        plt.legend(wedges, prediction_distribution.index, title="User Status", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
        st.pyplot(fig)

        # Feature importance for Gradient Boosting
        if best_model_name == 'Gradient Boosting':
            feature_importance = pd.Series(best_model.feature_importances_, index=X.columns)
            fig, ax = plt.subplots()
            feature_importance.nlargest(10).plot(kind='barh', color='skyblue', ax=ax)
            ax.set_title('Top 10 Feature Importances (Gradient Boosting)')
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
