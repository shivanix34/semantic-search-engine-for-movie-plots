# Movie Semantic Search Assignment

This repository contains my solution for the "Semantic Search on Movie Plots" assignment. The project uses the `sentence-transformers` library to build a search engine that finds movies based on the meaning of a query, not just keywords.

## Setup

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/shivanix34/semantic-search-engine-for-movie-plots.git](https://github.com/shivanix34/semantic-search-engine-for-movie-plots.git)
    cd semantic-search-engine-for-movie-plots
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    # On Windows
    venv\Scripts\activate
    # On macOS/Linux
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the notebook:**
    ```bash
    jupyter notebook movie_search_solution.ipynb
    ```

## Testing

To ensure the search function is working correctly, run the provided unit tests from the root directory:

```bash
python -m unittest tests/test_movie_search.py -v