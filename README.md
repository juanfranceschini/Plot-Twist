<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/images/cover-dark.png">
  <img src="./.github/images/cover-light.png" alt="Plot Twist · R and Python prototypes" width="100%">
</picture>
</p>

Pick a movie for its story. What else follows a similar plot?

These are two early versions of **Plot Twist**. The Shiny prototype gives you a ranked list. The Streamlit version turns the same idea into a network you can explore.

**[Try the current Plot Twist app](https://plot-recommendations.shinyapps.io/movie_reco/)** · [Run a related Python project with bundled data](https://github.com/juanfranceschini/plot-dna)

## Inside the prototypes

- **[R and Shiny](app.R)** ranks the ten closest titles by plot similarity and shows their worldwide box office earnings.
- **[Python and Streamlit](movie_recommender_app.py)** builds a graph with NetworkX and draws the connections in Plotly.

## Running the original code

Both prototypes depend on local files outside this repository. The hosted app has evolved since these versions.

| Prototype | Files expected in the project root |
| --- | --- |
| R | `movie_1000.csv`, `embeddings_top1000_similarity_df.csv`, `setAccountInfo.R` |
| Python | `final_movie_dataset.csv`, `reduced_movie_embeddings.npy`, `movie_dict.pkl`, `movie_similarity_matrix.npy` |

For the R version, the movie rows must line up with the similarity table. For Python, the dataset and arrays must use the same movie order. The [Plot DNA](https://github.com/juanfranceschini/plot-dna) repository includes its own matching files and setup instructions.

[More projects by Juan Franceschini](https://github.com/juanfranceschini)
