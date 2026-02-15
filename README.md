# InsightSphere AI

InsightSphere AI is a lightweight browser app for executing advanced market research analytics workflows on CSV data.

## Features

- Data ingestion from pasted CSV plus sample synthetic market dataset
- Data quality + profiling statistics
- Correlation matrix and multiple linear regression
- K-means market segmentation with centroid summaries
- Price analytics (elasticity proxy + Van Westendorp style price points)
- Demand forecasting via exponential smoothing

## Run locally

```bash
python3 -m http.server 4173
```

Open `http://localhost:4173` and click **Load Sample Dataset** then **Run Full Analytics Pipeline**.
