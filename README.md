# Penguin Species: Supervised vs. Unsupervised Learning

How accurately can a penguin's species be predicted from body measurements, and if we throw away the labels, does K-means rediscover the species on its own? This project answers both with the Palmer Penguins data.

> Started as coursework for INF2179 (Machine Learning with Python) at the University of Toronto, then extended and rewritten as a standalone project.

## Data
333 penguins (after dropping 11 rows with missing values) from three species (Adelie, Chinstrap, Gentoo) with bill length and depth, flipper length, body mass, island and sex (`data/penguins.csv`).

## Approach
- **Supervised:** KNN on bill and flipper length (in a scaling `Pipeline`, `k` tuned with 5-fold CV), and gradient boosting on all features with one-hot encoded island and sex. Stratified 70/30 split.
- **Unsupervised:** standardize bill and flipper length, choose `k` with an elbow plot, run K-means with k = 3 without labels, then compare clusters with true species (crosstab and adjusted Rand index).

## Results

| Approach | Result |
|---|---|
| KNN, 2 features (k = 5) | 97% test accuracy |
| Gradient boosting, all features | 100% test accuracy |
| K-means (k = 3), no labels | 95.5% of penguins in the matching species cluster, ARI = 0.88 |

![Clusters vs species](images/clusters_vs_species.png)
![Confusion matrices](images/confusion_matrices.png)

## Key findings
- Bill length and flipper length carry most of the signal; sex and body mass add almost nothing.
- K-means with no labels recovers the species almost perfectly. Gentoo is cleanly separated and most errors involve Chinstrap overlapping Adelie.
- The test set is only 100 penguins, so the gap between KNN and boosting is suggestive, not conclusive.

## Run it
```bash
pip install -r requirements.txt
jupyter notebook penguin_species.ipynb
```
