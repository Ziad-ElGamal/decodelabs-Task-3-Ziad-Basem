import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def main():
    print("---Advanced Tech Stack Recommender ---")
    
    # 1. INGESTION (Simulating the raw_skills.csv dataset)
    data = {
        'Job_Role': ['Cloud Architect', 'DevOps Engineer', 'Data Scientist', 'Frontend Developer', 'Backend Developer'],
        'Required_Skills': [
            'aws azure cloud computing infrastructure serverless',
            'aws docker kubernetes ci cd automation linux',
            'python sql machine learning pandas tensorflow math',
            'html css javascript react vue web design UI UX',
            'java python nodejs sql api microservices database'
        ],
        'Global_Popularity_Rank': [2, 4, 1, 3, 5] # Used for the Cold Start fallback
    }
    df = pd.DataFrame(data)

    # 2. ADVANCED VECTOR MAPPING (TF-IDF with N-Grams)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words='english')
    item_vectors = vectorizer.fit_transform(df['Required_Skills'])

    # Get User Input (Minimum 3 skills as required by the manual)
    print("\n[Digital Matchmaker Initialized]")
    user_input = input("Enter at least 3 skills separated by spaces (e.g., python sql docker): ")
    
    # 3. SCORING (Cosine Similarity)
    user_vector = vectorizer.transform([user_input])
    
    # Calculate the angle (similarity) between the user and all job roles
    similarity_scores = cosine_similarity(user_vector, item_vectors).flatten()
    df['Similarity_Score'] = similarity_scores

    # 4. SORTING & FILTERING
    df_sorted = df.sort_values(by='Similarity_Score', ascending=False)
    
    print("\n--- Recommendation Results ---")
    
    highest_score = df_sorted.iloc[0]['Similarity_Score']
    
    if highest_score == 0:
        print("COLD START DETECTED: No direct skill overlap found.")
        print("Switching to Trending Fallback... Here are the globally most popular roles:\n")
        trending_roles = df.sort_values(by='Global_Popularity_Rank').head(3)
        for index, row in trending_roles.iterrows():
            print(f"{row['Job_Role']}")
    else:
        # Output the Top-N List (Top 3)
        top_3 = df_sorted.head(3)
        for index, row in top_3.iterrows():
            match_percentage = round(row['Similarity_Score'] * 100, 1)
            # Only show if there is at least some mathematical match
            if match_percentage > 0:
                print(f"{row['Job_Role']} (Confidence Match: {match_percentage}%)")

if __name__ == "__main__":
    main()