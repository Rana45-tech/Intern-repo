import argparse
import sys
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

def load_csv_maybe(url_or_path):
    """Attempt to load a CSV from a URL or local path. Returns a DataFrame or raises an informative error."""
    try:
        # pandas can read from http(s) urls directly for plain CSVs
        df = pd.read_csv(url_or_path)
        return df
    except Exception as e:
        # Provide a clear error message and re-raise
        raise RuntimeError(f"Failed to load CSV from '{url_or_path}': {e}")
# Sample data
sample_movies = pd.DataFrame([
    {'movieId': 1, 'title': 'Toy Story (1995)', 'genres': 'Animation|Children|Comedy'},
    {'movieId': 2, 'title': 'Jumanji (1995)', 'genres': 'Adventure|Children|Fantasy'},
    {'movieId': 3, 'title': 'Grumpier Old Men (1995)', 'genres': 'Comedy|Romance'},
    {'movieId': 4, 'title': 'Waiting to Exhale (1995)', 'genres': 'Comedy|Drama'},
    {'movieId': 5, 'title': 'Father of the Bride Part II (1995)', 'genres': 'Comedy'},
    {'movieId': 6, 'title': 'Heat (1995)', 'genres': 'Action|Crime|Thriller'},
    {'movieId': 7, 'title': 'Sabrina (1995)', 'genres': 'Comedy|Romance'},
    {'movieId': 8, 'title': 'Tom and Huck (1995)', 'genres': 'Adventure|Children'},
    {'movieId': 9, 'title': 'Sudden Death (1995)', 'genres': 'Action'},
    {'movieId': 10, 'title': 'GoldenEye (1995)', 'genres': 'Action|Adventure|Thriller'}
])

sample_ratings = pd.DataFrame([
    {'userId': 1, 'movieId': 1, 'rating': 5.0},
    {'userId': 1, 'movieId': 2, 'rating': 4.0},
    {'userId': 1, 'movieId': 3, 'rating': 2.0},
    {'userId': 2, 'movieId': 1, 'rating': 4.0},
    {'userId': 2, 'movieId': 4, 'rating': 5.0},
    {'userId': 2, 'movieId': 5, 'rating': 3.0},
    {'userId': 3, 'movieId': 6, 'rating': 5.0},
    {'userId': 3, 'movieId': 7, 'rating': 4.0},
    {'userId': 3, 'movieId': 10, 'rating': 5.0},
    {'userId': 4, 'movieId': 6, 'rating': 4.0},
    {'userId': 4, 'movieId': 9, 'rating': 3.0}
])

# Content-based filtering
class ContentBasedRecommender:
    def __init__(self, movies_df):
        self.movies = movies_df.copy().reset_index(drop=True)
        # Ensure genres column exists
        if 'genres' not in self.movies.columns:
            self.movies['genres'] = ''
        self.movies['text'] = (self.movies.get('title', '').astype(str) + ' ' +
                               self.movies['genres'].astype(str).str.replace('|', ' '))
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = self.vectorizer.fit_transform(self.movies['text'])
        self.sim_matrix = cosine_similarity(self.tfidf_matrix)

    def recommend(self, movie_title, top_n=5):
        if movie_title not in self.movies['title'].values:
            raise ValueError(f"Movie title '{movie_title}' not found in catalog")
        idx = int(self.movies.index[self.movies['title'] == movie_title][0])
        sim_scores = list(enumerate(self.sim_matrix[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        top_indices = [i for i, score in sim_scores[1:top_n+1]]
        return self.movies.loc[top_indices, ['movieId', 'title', 'genres']]
# Item-item collaborative filtering
class ItemItemCF:
    def __init__(self, ratings_df, movies_df):
        self.ratings = ratings_df.copy()
        self.movies = movies_df.copy()
        # create user-item matrix
        self.user_item = self.ratings.pivot_table(index='userId', columns='movieId', values='rating')
        self.user_item_filled = self.user_item.fillna(0)
        self.item_matrix = self.user_item_filled.T
        # handle case with fewer than 2 items gracefully
        if self.item_matrix.shape[0] >= 1:
            sim = cosine_similarity(self.item_matrix)
            self.similarity = pd.DataFrame(sim, index=self.item_matrix.index, columns=self.item_matrix.index)
        else:
            self.similarity = pd.DataFrame()

    def predict_ratings_for_user(self, user_id):
        if user_id not in self.user_item.index:
            return pd.Series(dtype=float)
        user_ratings = self.user_item.loc[user_id]
        preds = {}
        for item in self.item_matrix.index:
            if not np.isnan(user_ratings.get(item, np.nan)) and not np.isnan(user_ratings[item]):
                continue
            if self.similarity.empty:
                continue
            sims = self.similarity[item]
            rated_items = user_ratings[user_ratings.notna()].index
            if len(rated_items) == 0:
                continue
            numerator = (sims[rated_items] * user_ratings[rated_items]).sum()
            denominator = sims[rated_items].abs().sum()
            if denominator > 0:
                preds[item] = numerator / denominator
        if len(preds) == 0:
            return pd.Series(dtype=float)
        return pd.Series(preds).sort_values(ascending=False)

    def recommend(self, user_id, top_n=5):
        preds = self.predict_ratings_for_user(user_id)
        if preds.empty:
            return pd.DataFrame(columns=['movieId', 'title', 'predicted_rating'])
        top = preds.head(top_n).reset_index().rename(columns={'index': 'movieId', 0: 'predicted_rating'})
        top = top.merge(self.movies, on='movieId', how='left')
        return top[['movieId', 'title', 'genres', 'predicted_rating']]

def train_test_split_ratings(ratings_df, test_size=0.25, random_state=42):
    train, test = train_test_split(ratings_df, test_size=test_size, random_state=random_state)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def rmse(actual, predicted):
    return np.sqrt(mean_squared_error(actual, predicted))
# Main: accept URLs or local paths

if __name__ == '__main__':
    # SIMPLE INTERACTIVE MENU
    print("\n=== Interactive Movie Recommender ===")
    print("Using sample dataset.")
    movies_df = sample_movies
    ratings_df = sample_ratings

    # Build recommenders
    cb = ContentBasedRecommender(movies_df)
    cf = ItemItemCF(ratings_df, movies_df)

    # Show number of movies
    print(f"\nTotal movies available: {len(movies_df)}")

    # List movies with index
    for i, row in movies_df.iterrows():
        print(f"{i}: {row['title']}")

    # User chooses a movie
    try:
        choice = int(input("\nEnter the index of the movie you like: "))
        chosen_title = movies_df.loc[choice, 'title']
        print(f"\nYou chose: {chosen_title}")

        print("\nContent-based recommendations:")
        print(cb.recommend(chosen_title, top_n=5).to_string(index=False))
    except Exception as e:
        print("Invalid movie selection.", e)

    # User chooses a userId for collaborative filtering
    print(f"\nAvailable user IDs: {sorted(ratings_df['userId'].unique())}")
    try:
        uid = int(input("Enter a userId to get collaborative filtering recommendations: "))
        print(f"\nTop CF recommendations for user {uid}:")
        print(cf.recommend(uid, top_n=5).to_string(index=False))
    except Exception as e:
        print("Invalid user ID.", e)

    print("\n=== End of Interactive Session ===")
    parser = argparse.ArgumentParser(description='Simple movie recommender (supports loading CSVs from URLs)')
    parser.add_argument('--movies_url', type=str, default=None, help='URL or local path to movies.csv')
    parser.add_argument('--ratings_url', type=str, default=None, help='URL or local path to ratings.csv')
    parser.add_argument('--use_sample', action='store_true', help='Use built-in small sample dataset')
    args = parser.parse_args()

    movies_df = None
    ratings_df = None

    if args.use_sample:
        movies_df = sample_movies
        ratings_df = sample_ratings
        print('Using built-in sample dataset')
    else:
        if args.movies_url is None or args.ratings_url is None:
            print('If you do not provide both --movies_url and --ratings_url the script will use the sample dataset.')
            print('Run with --help for examples.')
            movies_df = sample_movies
            ratings_df = sample_ratings
        else:
            try:
                print(f"Loading movies from: {args.movies_url}")
                movies_df = load_csv_maybe(args.movies_url)
                print(f"Loaded movies: {len(movies_df)} rows")
                print(f"Loading ratings from: {args.ratings_url}")
                ratings_df = load_csv_maybe(args.ratings_url)
                print(f"Loaded ratings: {len(ratings_df)} rows")
            except RuntimeError as e:
                print(str(e))
                print('Falling back to built-in sample dataset')
                movies_df = sample_movies
                ratings_df = sample_ratings
    expected_movie_cols = {'movieId', 'title', 'genres'}
    expected_rating_cols = {'userId', 'movieId', 'rating'}
    if not expected_movie_cols.issubset(set(movies_df.columns)):
        print('Warning: movies CSV does not contain expected columns (movieId, title, genres).')
    if not expected_rating_cols.issubset(set(ratings_df.columns)):
        print('Warning: ratings CSV does not contain expected columns (userId, movieId, rating).')

    try:
        movies_df['movieId'] = movies_df['movieId'].astype(int)
    except Exception:
        pass
    try:
        ratings_df['movieId'] = ratings_df['movieId'].astype(int)
        ratings_df['userId'] = ratings_df['userId'].astype(int)
        ratings_df['rating'] = ratings_df['rating'].astype(float)
    except Exception:
        pass

    # Run demo similar to original
    print('== Content-based recommender demo ==')
    cb = ContentBasedRecommender(movies_df)
    sample_title = movies_df.loc[0, 'title'] if 'title' in movies_df.columns and len(movies_df) > 0 else None
    if sample_title:
        print(f"If you liked: {sample_title}")
        try:
            print(cb.recommend(sample_title, top_n=3).to_string(index=False))
        except Exception as e:
            print('Content-based recommend failed:', e)

    print('== Item-item collaborative filtering demo ==')
    cf = ItemItemCF(ratings_df, movies_df)
    print('Predictions for user 1:')
    try:
        print(cf.predict_ratings_for_user(1).head(5))
    except Exception as e:
        print('CF prediction failed:', e)
    print('Top recommendations for user 1:')
    try:
        print(cf.recommend(1, top_n=5).to_string(index=False))
    except Exception as e:
        print('CF recommend failed:', e)

    print('== Quick evaluation (train/test split) ==')
    train_ratings, test_ratings = train_test_split_ratings(ratings_df, test_size=0.3)
    cf_eval = ItemItemCF(train_ratings, movies_df)
    preds = []
    actuals = []
    for _, row in test_ratings.iterrows():
        user = row['userId']
        movie = row['movieId']
        rating = row['rating']
        preds_series = cf_eval.predict_ratings_for_user(user)
        if movie in preds_series.index:
            preds.append(preds_series[movie])
            actuals.append(rating)
    if preds:
        print('RMSE on test (item-item CF):', rmse(actuals, preds))
    else:
        print('Not enough overlap to evaluate CF on the tiny sample ratings.')