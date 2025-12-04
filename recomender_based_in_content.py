from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from pathlib import Path
import pandas as pd;



current_dir = Path(__file__).parent
metada = pd.read_csv('movies_metadata.csv', low_memory=False)
m = metada['vote_count'].quantile(0.90)
C = metada['vote_average'].mean()

def weight_rating(x, m = m, C=C):
    v = x['vote_count']
    R = x['vote_average']
    return (v/(v + m) * R ) + (m / (m + v) * C)

q_movies = metada.copy().loc[metada['vote_count'] >= m]

q_movies['score'] = q_movies.apply(weight_rating, axis = 1)
q_movies = q_movies.sort_values('score', ascending=False)
tfidf = TfidfVectorizer(stop_words='english')

metada["overview"] = metada['overview'].fillna('')

tfidf_matrix = tfidf.fit_transform(metada['overview'])
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

indices = pd.Series(metada.index, index=metada['title']).drop_duplicates()

def get_recomendations(title, cosine_sim=cosine_sim):
    idx = indices[title]

    sim_scores = list(sim_scores, key=lambda x: x[1], reverse=True)

    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:11]
    movies_indices = [i[0] for i in sim_scores]
    return metada['title'].iloc[movies_indices]

get_recomendations('The Dark Knight Rises')
