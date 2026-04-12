import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Set page configuration
st.set_page_config(page_title="Spam Detector Dashboard", page_icon="📧", layout="wide")

# 1. Cache the data loading step so it only runs once
@st.cache_data
def load_data():
    # Read the dataset
    df = pd.read_csv('spam.csv', encoding='latin-1')
    
    # Drop empty columns and rename the ones we need
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']
    
    # Create a numerical label column for the machine learning model
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
    return df

# 2. Cache the model training step
@st.cache_resource
def train_model(df):
    # Initialize the TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
    X = vectorizer.fit_transform(df['message'])
    y = df['label_num']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train the Naive Bayes model
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    # Test accuracy
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    return vectorizer, model, accuracy

# Load data and train model
df = load_data()
vectorizer, model, accuracy = train_model(df)

# 3. Build the Sidebar Navigation
st.sidebar.title("Navigation")
menu = st.sidebar.radio("Go to:", ["📊 Dashboard", "🔍 Spam Predictor"])

# 4. Build the Dashboard Page
if menu == "📊 Dashboard":
    st.title("Email/SMS Spam Detection Dashboard")
    st.write("Welcome! This dashboard provides an overview of our dataset and model performance.")
    
    col1, col2 = st.columns(2)
    
    # Left column: Data table
    with col1:
        st.subheader("Dataset Sample")
        st.dataframe(df[['label', 'message']].head(10), use_container_width=True)
        
        st.subheader("Model Performance")
        st.info(f"**Naive Bayes Accuracy:** {accuracy * 100:.2f}%")
        st.write("The model was trained on 80% of the data and tested on the remaining 20%.")

    # Right column: Visualization
    with col2:
        st.subheader("Spam vs. Ham Distribution")
        fig, ax = plt.subplots()
        
        # Count the labels
        label_counts = df['label'].value_counts()
        
        # Create a pie chart
        ax.pie(label_counts, labels=['Ham (Normal)', 'Spam'], autopct='%1.1f%%', 
               colors=['#66b3ff', '#ff9999'], startangle=90, explode=(0, 0.1))
        ax.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
        
        # Display the chart in Streamlit
        st.pyplot(fig)

# 5. Build the Predictor Page
elif menu == "🔍 Spam Predictor":
    st.title("Interactive Spam Predictor")
    st.write("Type or paste an email/SMS message below to see if the Machine Learning model flags it as Spam.")
    
    # Text input area
    user_message = st.text_area("Enter message text here:", height=200, placeholder="e.g., Congratulations! You've won a $1000 gift card. Click here to claim.")
    
    # Predict button
    if st.button("Classify Message", type="primary"):
        if user_message.strip() == "":
            st.warning("Please enter some text to classify.")
        else:
            # Transform the user input using the trained vectorizer
            message_vector = vectorizer.transform([user_message])
            
            # Predict
            prediction = model.predict(message_vector)[0]
            
            # Show results
            st.markdown("### Result:")
            if prediction == 1:
                st.error("🚨 **SPAM DETECTED!** \n\nThis message exhibits patterns commonly found in junk mail or scams.")
            else:
                st.success("✅ **HAM (NORMAL MESSAGE)** \n\nThis message appears to be safe and legitimate.")