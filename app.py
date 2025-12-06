from flask import Flask, render_template, request
import pandas as pd
import random
from model.recommender import recommend_movie, get_random_suggestions

app = Flask(__name__)

# Load dataset
df = pd.read_csv("dataset/netflix_titles.csv")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html", data=df.head(20).to_dict(orient='records'))

@app.route("/recommend", methods=["GET", "POST"])
def recommend():
    results = []
    if request.method == "POST":
        movie_name = request.form["movie_name"]
        results = recommend_movie(movie_name, df)
    return render_template("recommendation.html", results=results)

@app.route("/suggestion")
def suggestion():
    suggestions = get_random_suggestions(df)
    return render_template("suggestion.html", suggestions=suggestions)

if __name__ == "__main__":
    app.run(debug=True)



