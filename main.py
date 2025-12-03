from pathlib import Path
import pandas as pd;



current_dir = Path(__file__).parent
metada = pd.read_csv('archive/movies_metadata.csv', low_memory=False)
m = metada['vote_count'].quantile(0.90)
C = metada['vote_average'].mean()

def weight_rating(x, m = m, C=C):
    v = x['vote_count']
    R = x['vote_average']
    return (v/(v + m) * R ) + (m / (m + v) * C)

q_movies = metada.copy().loc[metada['vote_count'] >= m]

q_movies['score'] = q_movies.apply(weight_rating, axis = 1)
q_movies = q_movies.sort_values('score', ascending=False)
q_movies[['title', 'vote_count', 'vote_average', 'score']].head(20)

print(q_movies)
print(metada['overview'].head())