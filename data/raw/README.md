# data/raw

Put the real Amazon reviews file here as `reviews.csv` (or change `paths.raw_data` in `configs/config.yaml`).

Needed: one text column and one 1-5 star rating column. These names are detected automatically:

| Dataset                                   | Text column   | Rating column |
|-------------------------------------------|---------------|---------------|
| Kaggle "Amazon Fine Food Reviews"         | `Text`        | `Score`       |
| UCSD Amazon reviews (2014/2018, json lines) | `reviewText`  | `overall`     |
| Kaggle/other Amazon exports               | `review_body` | `star_rating` |

csv, csv.gz, jsonl and jsonl.gz are supported. 4-5 stars = positive, 1-2 = negative, 3 stars are not trained on.

The `reviews.csv` shipped in this folder is **synthetic demo data** created by
`python -m sentiment_mlops.cli generate-data`. It exists so the pipeline runs end to end out of the box.
Replace it with the real file before quoting any accuracy numbers.
