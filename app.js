const sampleCsv = `respondent,age,income,satisfaction,awareness,price_point,sales
1,24,48000,6.2,52,14.99,1200
2,37,92000,8.1,74,24.99,2800
3,29,61000,7.2,68,19.99,1900
4,45,110000,8.8,83,29.99,3300
5,31,70000,7.7,75,22.99,2500
6,27,56000,6.9,61,17.99,1600
7,41,97000,8.4,79,26.99,3000
8,35,83000,8.0,72,23.99,2700
9,22,43000,5.9,49,12.99,900
10,39,98000,8.2,81,27.99,3100
11,33,76000,7.8,71,21.99,2400
12,28,59000,7.1,66,18.99,1750`;

const csvInput = document.getElementById("csvInput");
const resultsEl = document.getElementById("results");

document.getElementById("loadSample").addEventListener("click", () => {
  csvInput.value = sampleCsv;
});

document.getElementById("analyzeData").addEventListener("click", () => {
  try {
    const data = parseCsv(csvInput.value.trim());
    if (!data.length) {
      throw new Error("No rows found. Paste a CSV with at least one data row.");
    }

    const numericColumns = inferNumericColumns(data);
    if (!numericColumns.length) {
      throw new Error("No numeric columns detected.");
    }

    const profile = buildDataProfile(data, numericColumns);
    const corr = correlationMatrix(data, numericColumns);
    const regression = multipleRegression(data, "sales", ["income", "awareness", "price_point"]);
    const segments = kmeans(data, ["age", "income", "satisfaction", "awareness"], 3, 12);
    const pricing = pricingAnalytics(data);
    const forecast = exponentialSmoothing(data.map((row) => Number(row.sales)).filter(Number.isFinite), 0.45, 4);

    renderResults({ profile, corr, regression, segments, pricing, forecast });
  } catch (error) {
    resultsEl.innerHTML = `<p class="muted">Error: ${error.message}</p>`;
  }
});

function parseCsv(raw) {
  const rows = raw.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  if (rows.length < 2) return [];
  const headers = rows[0].split(",").map((h) => h.trim());
  return rows.slice(1).map((line) => {
    const cols = line.split(",").map((c) => c.trim());
    return headers.reduce((obj, key, idx) => {
      obj[key] = cols[idx] ?? "";
      return obj;
    }, {});
  });
}

function inferNumericColumns(data) {
  const headers = Object.keys(data[0] || {});
  return headers.filter((h) => data.every((row) => row[h] !== "" && Number.isFinite(Number(row[h]))));
}

function stats(values) {
  const n = values.length;
  const mean = values.reduce((sum, x) => sum + x, 0) / n;
  const sorted = [...values].sort((a, b) => a - b);
  const median = n % 2 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
  const variance = values.reduce((sum, x) => sum + (x - mean) ** 2, 0) / (n - 1 || 1);
  const sd = Math.sqrt(variance);
  return { n, mean, median, sd, min: sorted[0], max: sorted[n - 1] };
}

function buildDataProfile(data, numericColumns) {
  const profile = {};
  for (const col of numericColumns) {
    const values = data.map((r) => Number(r[col])).filter(Number.isFinite);
    profile[col] = stats(values);
  }
  return profile;
}

function correlationMatrix(data, cols) {
  const matrix = {};
  for (const a of cols) {
    matrix[a] = {};
    for (const b of cols) {
      matrix[a][b] = correlation(
        data.map((r) => Number(r[a])),
        data.map((r) => Number(r[b]))
      );
    }
  }
  return matrix;
}

function correlation(xs, ys) {
  const n = Math.min(xs.length, ys.length);
  const xMean = xs.reduce((s, x) => s + x, 0) / n;
  const yMean = ys.reduce((s, y) => s + y, 0) / n;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i += 1) {
    const vx = xs[i] - xMean;
    const vy = ys[i] - yMean;
    num += vx * vy;
    dx += vx * vx;
    dy += vy * vy;
  }
  return num / Math.sqrt(dx * dy || 1);
}

function multipleRegression(data, target, features) {
  const usable = data.filter((row) => [target, ...features].every((f) => Number.isFinite(Number(row[f]))));
  const X = usable.map((row) => [1, ...features.map((f) => Number(row[f]))]);
  const y = usable.map((row) => Number(row[target]));

  const Xt = transpose(X);
  const XtX = multiply(Xt, X);
  const XtY = multiply(Xt, y.map((v) => [v]));
  const beta = multiply(inverse(XtX), XtY).map((row) => row[0]);

  return {
    target,
    features,
    coefficients: Object.fromEntries(["intercept", ...features].map((f, i) => [f, beta[i]])),
  };
}

function kmeans(data, features, k = 3, maxIter = 10) {
  const points = data
    .map((row) => features.map((f) => Number(row[f])))
    .filter((row) => row.every(Number.isFinite));

  let centroids = points.slice(0, k).map((p) => [...p]);
  let assignments = new Array(points.length).fill(0);

  for (let iter = 0; iter < maxIter; iter += 1) {
    assignments = points.map((p) => argMin(centroids.map((c) => distance(p, c))));

    const next = centroids.map((_, idx) => {
      const clusterPoints = points.filter((_, pIdx) => assignments[pIdx] === idx);
      if (!clusterPoints.length) return centroids[idx];
      return features.map((__, dim) => clusterPoints.reduce((s, p) => s + p[dim], 0) / clusterPoints.length);
    });

    if (JSON.stringify(next) === JSON.stringify(centroids)) break;
    centroids = next;
  }

  const sizes = Array.from({ length: k }, (_, idx) => assignments.filter((a) => a === idx).length);
  return { features, centroids, sizes };
}

function pricingAnalytics(data) {
  const prices = data.map((row) => Number(row.price_point)).filter(Number.isFinite);
  const sales = data.map((row) => Number(row.sales)).filter(Number.isFinite);
  const elasticity = correlation(prices, sales) * (stats(sales).mean / stats(prices).mean);

  const sorted = [...prices].sort((a, b) => a - b);
  return {
    elasticity,
    vanWestendorp: {
      tooCheap: sorted[Math.floor(sorted.length * 0.2)],
      bargain: sorted[Math.floor(sorted.length * 0.4)],
      premium: sorted[Math.floor(sorted.length * 0.6)],
      tooExpensive: sorted[Math.floor(sorted.length * 0.8)],
    },
  };
}

function exponentialSmoothing(series, alpha = 0.4, steps = 3) {
  if (series.length < 2) return [];
  let level = series[0];
  for (let i = 1; i < series.length; i += 1) {
    level = alpha * series[i] + (1 - alpha) * level;
  }
  return Array.from({ length: steps }, (_, i) => ({ period: `t+${i + 1}`, forecast: level }));
}

function transpose(m) {
  return m[0].map((_, i) => m.map((row) => row[i]));
}

function multiply(a, b) {
  const bCols = b[0].length;
  const bRows = b.length;
  return a.map((row) =>
    Array.from({ length: bCols }, (_, j) => row.reduce((sum, val, i) => sum + val * b[i][j], 0))
  );
}

function inverse(m) {
  const n = m.length;
  const aug = m.map((row, i) => [
    ...row,
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);

  for (let i = 0; i < n; i += 1) {
    let pivot = aug[i][i];
    if (Math.abs(pivot) < 1e-10) {
      for (let r = i + 1; r < n; r += 1) {
        if (Math.abs(aug[r][i]) > 1e-10) {
          [aug[i], aug[r]] = [aug[r], aug[i]];
          pivot = aug[i][i];
          break;
        }
      }
    }

    for (let j = 0; j < 2 * n; j += 1) aug[i][j] /= pivot;
    for (let r = 0; r < n; r += 1) {
      if (r === i) continue;
      const factor = aug[r][i];
      for (let c = 0; c < 2 * n; c += 1) aug[r][c] -= factor * aug[i][c];
    }
  }
  return aug.map((row) => row.slice(n));
}

function distance(a, b) {
  return Math.sqrt(a.reduce((sum, val, i) => sum + (val - b[i]) ** 2, 0));
}

function argMin(xs) {
  return xs.reduce((best, val, idx) => (val < xs[best] ? idx : best), 0);
}

function renderResults({ profile, corr, regression, segments, pricing, forecast }) {
  const profileRows = Object.entries(profile)
    .map(
      ([name, s]) => `<tr><td>${name}</td><td>${s.mean.toFixed(2)}</td><td>${s.median.toFixed(2)}</td><td>${s.sd.toFixed(2)}</td><td>${s.min.toFixed(2)} - ${s.max.toFixed(2)}</td></tr>`
    )
    .join("");

  const corrCols = Object.keys(corr);
  const corrHead = corrCols.map((c) => `<th>${c}</th>`).join("");
  const corrRows = corrCols
    .map((row) => `<tr><th>${row}</th>${corrCols.map((col) => `<td>${corr[row][col].toFixed(2)}</td>`).join("")}</tr>`)
    .join("");

  const coefRows = Object.entries(regression.coefficients)
    .map(([name, val]) => `<li><strong>${name}</strong>: ${val.toFixed(4)}</li>`)
    .join("");

  const segmentRows = segments.centroids
    .map((cent, idx) => `<tr><td>Segment ${idx + 1}</td><td>${segments.sizes[idx]}</td><td>${cent.map((v) => v.toFixed(2)).join(" | ")}</td></tr>`)
    .join("");

  const forecastRows = forecast.map((f) => `<li>${f.period}: ${f.forecast.toFixed(2)}</li>`).join("");

  resultsEl.classList.remove("muted");
  resultsEl.innerHTML = `
    <div class="result-section">
      <h3 class="ok">Data Profile</h3>
      <table>
        <thead><tr><th>Variable</th><th>Mean</th><th>Median</th><th>SD</th><th>Range</th></tr></thead>
        <tbody>${profileRows}</tbody>
      </table>
    </div>

    <div class="result-section">
      <h3 class="ok">Correlation Matrix</h3>
      <table>
        <thead><tr><th></th>${corrHead}</tr></thead>
        <tbody>${corrRows}</tbody>
      </table>
    </div>

    <div class="result-section">
      <h3 class="ok">Multiple Regression (${regression.target})</h3>
      <ul>${coefRows}</ul>
    </div>

    <div class="result-section">
      <h3 class="ok">Segmentation (K-means)</h3>
      <p>Features: ${segments.features.join(", ")}</p>
      <table>
        <thead><tr><th>Segment</th><th>Size</th><th>Centroid</th></tr></thead>
        <tbody>${segmentRows}</tbody>
      </table>
    </div>

    <div class="result-section">
      <h3 class="ok">Pricing + Demand Forecast</h3>
      <p><strong>Elasticity Proxy:</strong> ${pricing.elasticity.toFixed(3)}</p>
      <p><strong>Van Westendorp-style Price Band:</strong>
      Too Cheap ${pricing.vanWestendorp.tooCheap}, Bargain ${pricing.vanWestendorp.bargain}, Premium ${pricing.vanWestendorp.premium}, Too Expensive ${pricing.vanWestendorp.tooExpensive}</p>
      <p><strong>Smoothed Forecast:</strong></p>
      <ul>${forecastRows}</ul>
    </div>
  `;
}
