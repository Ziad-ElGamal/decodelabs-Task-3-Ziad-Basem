# Project 3: AI Recommendation Logic (Tech Stack Recommender)

## Overview
This repository contains a Content-Based Recommendation Engine built during the DecodeLabs industrial training program[cite: 2]. This project marks a shift from passive classification to active prediction, utilizing AI as a "Digital Matchmaker" to cure choice overload by mapping user profiles directly to item attributes[cite: 2].

## The Architecture: IPO Framework
The engine processes data through a strict 4-step pipeline[cite: 2]:

* **1. Ingestion (Input):** Captures the user state by accepting a minimum of 3 raw skills to ensure sufficient data density for accurate matching[cite: 2].
* **2. Scoring (Process):** Bridges the language barrier via Vector Mapping[cite: 2]. It applies Term Frequency-Inverse Document Frequency (TF-IDF) to penalize generic words and reward specific ones, then calculates the Cosine Similarity (the mathematical angle) between the user's vector and the item vectors[cite: 2].
* **3. Sorting (Output):** Organizes the dataset in descending order based on the calculated similarity scores[cite: 2].
* **4. Filtering (Output):** Truncates the output to generate a tailored "Top-N" list (Top 3), preventing information overload for the user[cite: 2].

## Advanced Enhancements (Top Performer Upgrade)
To ensure commercial-grade logic and robust performance, this script includes advanced safety nets:
* **Cold Start Bypass:** Implemented a "Trending Fallback" strategy. If a new user inputs unrecognized data (resulting in a score of 0), the engine detects the User Cold Start and automatically pivots to recommend globally popular roles[cite: 2].
* **N-Gram Vectorization:** Upgraded the TF-IDF vectorizer to use `ngram_range=(1, 2)`, allowing the engine to recognize multi-word tech skills (e.g., "Machine Learning") as single concepts.
* **Confidence Thresholding:** Translates raw cosine similarity scores into readable confidence percentages, hiding mathematically irrelevant results (0% matches).

## Technologies Used
* Python
* Scikit-Learn (TF-IDF, Cosine Similarity)
* Pandas
* NumPy

## Author
**Ziad Basem El Gamal**