import streamlit as st
import joblib
import nltk
from nltk.corpus import stopwords

# 1. Tell the app to download the NLTK dictionary (only happens once)
@st.cache_resource
def load_nltk():
    nltk.download('stopwords')
load_nltk()

stop_words = set(stopwords.words('english'))

# 2. This is the exact cleaning rule from your Jupyter Notebook!
def clean_user_review(text):
    text = text.lower() # Make it lowercase
    # Keep only the important words
    cleaned_words = [word for word in text.split() if word not in stop_words]
    return ' '.join(cleaned_words)

# 3. Add a title to your web app
st.title("🎧 Flipkart Electronics Sentiment Analyzer")
st.write("Type a review about an electronic device below, and my AI will tell you if it's Good or Bad!")

# 4. Load the saved "brains"
model = joblib.load('sentiment_model.pkl')
vectorizer = joblib.load('text_vectorizer.pkl')

# 5. Create a text box for the user to type in
user_review = st.text_area("Enter your review here:")

# # 6. Create a button to make the prediction
# if st.button("Predict Sentiment"):
    
#     if user_review:
#         # STEP A: Clean the text first!
#         cleaned_text = clean_user_review(user_review)
        
#         # STEP B: Turn the clean text into numbers
#         transformed_text = vectorizer.transform([cleaned_text])
        
#         # STEP C: Predict
#         prediction = model.predict(transformed_text)
        
#         # STEP D: Show result
#         if prediction[0] == 1:
#             st.success("Positive Review! 😃")
#         else:
#             st.error("Negative Review! 😞")
#     else:
#         st.warning("Please type a review first!")

# 6. Create a button to make the prediction
if st.button("Predict Sentiment"):
    
    if user_review:
        # STEP A: Clean the text
        cleaned_text = clean_user_review(user_review)
        
        # STEP B: Turn text into numbers
        transformed_text = vectorizer.transform([cleaned_text])
        
        # THE SAFETY NET: Check if the vectorizer found ZERO known words
        if transformed_text.nnz == 0:
            st.warning("🤔 I don't recognize any of these words! Remember, I was only trained on Electronics. Try using words like 'battery', 'screen', or 'sound'.")
        else:
            # STEP C: Predict (only if we know the words!)
            prediction = model.predict(transformed_text)
            
            # STEP D: Show result
            if prediction[0] == 1:
                st.success("Positive Review! 😃")
            else:
                st.error("Negative Review! 😞")
    else:
        st.warning("Please type a review first!")