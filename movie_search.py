# 1. Install and Import Libraries
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import torch

# This is the heart of our search engine. We load a pre-trained model.
# 'all-MiniLM-L6-v2' is a great model: it's fast and performs well.
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Load the Dataset
# We load our movie data from the CSV file into a pandas DataFrame.
try:
    df = pd.read_csv('movies.csv')
except FileNotFoundError:
    print("Error: 'movies.csv' not found. Make sure the file is in the correct directory.")
    exit()

# 3. Create Embeddings for Movie Plots
# An "embedding" is a list of numbers that represents the meaning of a piece of text.
# We'll convert every movie plot into one of these numerical representations.
# This step can take a few seconds to a minute depending on your computer.
print("Encoding movie plots into embeddings... This may take a moment.")
# We select the 'plot' column and convert it to a list of strings for the model.
plot_embeddings = model.encode(df['plot'].tolist(), convert_to_tensor=True, show_progress_bar=True)
print("Embeddings created successfully!")

def search_movies(query, top_n=5):
    """
    Performs a semantic search for movies based on a query.

    Args:
        query (str): The search query (e.g., 'spy thriller in Paris').
        top_n (int): The number of top results to return.

    Returns:
        pandas.DataFrame: A DataFrame containing the top_n most relevant movies,
                          including their title, plot, and similarity score.
    """
    if 'plot_embeddings' not in globals():
        print("Embeddings are not calculated. Please run the encoding step first.")
        return pd.DataFrame()

    # 4. Implement the Search Function
    # Step 1: Encode the search query into an embedding, just like we did for the plots.
    query_embedding = model.encode(query, convert_to_tensor=True)

    # Step 2: Calculate the cosine similarity between the query embedding and all plot embeddings.
    # Cosine similarity measures how similar two vectors are, with 1 being identical and -1 being opposite.
    cosine_scores = util.pytorch_cos_sim(query_embedding, plot_embeddings)[0]

    # Step 3: Find the `top_n` most similar plots.
    # We use torch.topk to get the scores and indices of the best matches.
    top_results = torch.topk(cosine_scores, k=top_n)

    # Step 4: Format and return the results.
    # We get the indices and scores from our top_results.
    top_indices = top_results.indices.tolist()
    top_scores = top_results.values.tolist()

    # Create a list to hold the results
    results_list = []
    for idx, score in zip(top_indices, top_scores):
        results_list.append({
            'title': df['title'].iloc[idx],
            'plot': df['plot'].iloc[idx],
            'similarity': score
        })

    # Convert the list of dictionaries to a DataFrame
    results_df = pd.DataFrame(results_list)
    return results_df

# 5. Test with a Query
if __name__ == '__main__':
    # This block runs only when you execute the script directly (e.g., `python movie_search.py`)
    search_query = 'a boy who discovers he has magical powers'
    print(f"\nSearching for: '{search_query}'\n")
    
    # Call the search function
    results = search_movies(search_query, top_n=3)
    
    # Print the results
    if not results.empty:
        print(results)