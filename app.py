import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from wordcloud import WordCloud, STOPWORDS

# Set page config
st.set_page_config(page_title="Instagram Reach Analysis", layout="wide")

# Sidebar menu
st.sidebar.title("Menu")
options = st.sidebar.radio("Select a page:", ["Introduction", "Data Upload", "Data Insights", "Visualizations"])

# Function to load data
@st.cache_data
def load_data(uploaded_file):
    data = pd.read_csv(uploaded_file, encoding='latin1')
    data.dropna(inplace=True)
    return data

# Introduction page
if options == "Introduction":
    st.title("Instagram Reach Analysis")
    st.markdown("""
    - Instagram is one of the most popular social media applications today. People using Instagram professionally are using it for promoting their business, building a portfolio, blogging, and creating various kinds of content.
    - As Instagram is a popular application used by millions of people with different niches, Instagram keeps changing to make itself better for content creators and users.
    - This application allows you to analyze the reach of your Instagram posts using the data you provide.
    """)

# Data Upload page
elif options == "Data Upload":
    st.title("Upload Instagram Data")
    st.write("Upload your CSV file containing Instagram data.")

    uploaded_file = st.file_uploader("Choose a file", type=["csv"])
    
    if uploaded_file is not None:
        data = load_data(uploaded_file)
        st.write(data.head())
        st.session_state['data'] = data
    else:
        st.write("Please upload a CSV file to proceed.")

# Data Insights page
elif options == "Data Insights":
    if 'data' in st.session_state:
        data = st.session_state['data']
        st.title("Data Insights")
        st.write("Insights of the columns to understand the data type of all the columns:")
        st.write(data.info())
        
        st.write("Check for null values:")
        st.write(data.isnull().sum())
    else:
        st.write("Please upload a CSV file in the Data Upload section.")

# Visualizations page
elif options == "Visualizations":
    if 'data' in st.session_state:
        data = st.session_state['data']
        st.title("Visualizations")
        
        # Distribution of Impressions From Home
        st.header("Distribution of Impressions From Home")
        plt.figure(figsize=(10, 8))
        plt.title("Distribution of Impressions From Home")
        sns.histplot(data['From Home'])
        st.pyplot(plt.gcf())

        # Distribution of Impressions From Hashtags
        st.header("Distribution of Impressions From Hashtags")
        plt.figure(figsize=(10, 8))
        plt.title("Distribution of Impressions From Hashtags")
        sns.histplot(data['From Hashtags'])
        st.pyplot(plt.gcf())

        # Distribution of Impressions From Explore
        st.header("Distribution of Impressions From Explore")
        plt.figure(figsize=(10, 8))
        plt.title("Distribution of Impressions From Explore")
        sns.histplot(data['From Explore'])
        st.pyplot(plt.gcf())

        # Impressions on Instagram Posts From Various Sources
        st.header("Impressions on Instagram Posts From Various Sources")
        home = data["From Home"].sum()
        hashtags = data["From Hashtags"].sum()
        explore = data["From Explore"].sum()
        other = data["From Other"].sum()
        labels = ['From Home', 'From Hashtags', 'From Explore', 'Other']
        values = [home, hashtags, explore, other]
        fig = px.pie(data, values=values, names=labels, 
                     title='Impressions on Instagram Posts From Various Sources', hole=0.5)
        st.plotly_chart(fig)

        # Wordcloud of Captions
        st.header("Wordcloud of Captions")
        text = " ".join(i for i in data.Caption)
        stopwords = set(STOPWORDS)
        wordcloud = WordCloud(stopwords=stopwords, background_color="white").generate(text)
        plt.figure(figsize=(12, 10))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis("off")
        st.pyplot(plt.gcf())

        # Wordcloud of Hashtags
        st.header("Wordcloud of Hashtags")
        text = " ".join(i for i in data.Hashtags)
        stopwords = set(STOPWORDS)
        wordcloud = WordCloud(stopwords=stopwords, background_color="white").generate(text)
        plt.figure(figsize=(12, 10))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis("off")
        st.pyplot(plt.gcf())

        # Relationship Between Likes and Impressions
        st.header("Relationship Between Likes and Impressions")
        fig = px.scatter(data_frame=data, x="Impressions",
                         y="Likes", size="Likes", trendline="ols", 
                         title="Relationship Between Likes and Impressions")
        st.plotly_chart(fig)

        # Relationship Between Comments and Impressions
        st.header("Relationship Between Comments and Impressions")
        fig = px.scatter(data_frame=data, x="Impressions",
                         y="Comments", size="Comments", trendline="ols", 
                         title="Relationship Between Comments and Impressions")
        st.plotly_chart(fig)

        # Relationship Between Shares and Impressions
        st.header("Relationship Between Shares and Impressions")
        fig = px.scatter(data_frame=data, x="Impressions",
                         y="Shares", size="Shares", trendline="ols", 
                         title="Relationship Between Shares and Impressions")
        st.plotly_chart(fig)

        # Conversion Rate
        st.header("Conversion Rate")
        conversion_rate = (data["Follows"].sum() / data["Profile Visits"].sum()) * 100
        st.write(f"The conversion rate of your Instagram account is {conversion_rate:.2f}%")
        
        # Relationship Between Profile Visits and Followers Gained
        st.header("Relationship Between Profile Visits and Followers Gained")
        fig = px.scatter(data_frame=data, x="Profile Visits",
                         y="Follows", size="Follows", trendline="ols", 
                         title="Relationship Between Profile Visits and Followers Gained")
        st.plotly_chart(fig)
    else:
        st.write("Please upload a CSV file in the Data Upload section.")
