const PALETTE = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444"];

const PRESETS = {
  regression_linear: {
    endpoint: "/api/v1/regression/fit-predict",
    models: [
      { value: "ols", label: "LinearRegression (OLS)" },
      { value: "gd", label: "LinearRegression (Gradient Descent)" }
    ],
    buildPayload(model) {
      const X = [];
      const y = [];
      for (let i = 0; i < 30; i++) {
        const x = -3 + (6 * i) / 29;
        const noise = Math.sin(i * 1.7) * 0.6;
        X.push([x]);
        y.push(2.2 * x + 1.1 + noise);
      }
      return { X_train: X, y_train: y, X_test: X, solver: model, lr: 0.05, n_iters: 250 };
    }
  },
  classification_blobs: {
    endpoint: "/api/v1/classification/fit-predict",
    models: [
      { value: "logistic", label: "LogisticRegression (GD)" },
      { value: "gaussian_nb", label: "GaussianNaiveBayes" },
      { value: "decision_tree", label: "DecisionTreeClassifier (CART)" }
    ],
    buildPayload(model) {
      const X = [];
      const y = [];
      for (let i = 0; i < 20; i++) {
        const a = (i / 20) * Math.PI * 2;
        X.push([-1.5 + Math.cos(a) * 0.8, -1.2 + Math.sin(a) * 0.8]);
        y.push(0);
        X.push([1.5 + Math.cos(a) * 0.8, 1.3 + Math.sin(a) * 0.8]);
        y.push(1);
      }
      return { X_train: X, y_train: y, X_test: X, model };
    }
  },
  classification_xor: {
    endpoint: "/api/v1/classification/fit-predict",
    models: [
      { value: "decision_tree", label: "DecisionTreeClassifier (CART)" },
      { value: "logistic", label: "LogisticRegression (Linear baseline)" },
      { value: "gaussian_nb", label: "GaussianNaiveBayes" }
    ],
    buildPayload(model) {
      const base = [
        [0.1, 0.1, 0], [0.2, 0.8, 1], [0.8, 0.2, 1], [0.9, 0.9, 0],
        [0.15, 0.2, 0], [0.25, 0.85, 1], [0.85, 0.15, 1], [0.85, 0.85, 0]
      ];
      return {
        X_train: base.map((r) => [r[0], r[1]]),
        y_train: base.map((r) => r[2]),
        X_test: base.map((r) => [r[0], r[1]]),
        model,
        params: { max_depth: 3 }
      };
    }
  },
  clustering_blobs: {
    endpoint: "/api/v1/clustering/kmeans",
    models: [{ value: "kmeans", label: "KMeans (k-means++, k=3)" }],
    buildPayload() {
      const centers = [[-3, -2], [0, 3], [3, -1]];
      const X = [];
      centers.forEach(([cx, cy], idx) => {
        for (let i = 0; i < 12; i++) {
          const ang = (i / 12) * Math.PI * 2;
          X.push([cx + Math.cos(ang + idx) * 0.65, cy + Math.sin(ang + idx) * 0.65]);
        }
      });
      return { X, n_clusters: 3, random_state: 42 };
    }
  }
};

const taskSelect = document.getElementById("taskSelect");
const modelSelect = document.getElementById("modelSelect");
const runBtn = document.getElementById("runBtn");
const statusBox = document.getElementById("statusBox");
const metricsList = document.getElementById("metricsList");
const scatterSvg = document.getElementById("scatterSvg");
const lossSvg = document.getElementById("lossSvg");
const lossContainer = document.getElementById("lossContainer");
const endpointBadge = document.getElementById("endpointBadge");
const themeToggle = document.getElementById("themeToggle");

themeToggle.addEventListener("click", () => {
  const html = document.documentElement;
  const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
  html.setAttribute("data-theme", next);
  themeToggle.textContent = next === "dark" ? "Light Mode" : "Dark Mode";
});

function syncModels() {
  const preset = PRESETS[taskSelect.value];
  endpointBadge.textContent = `POST ${preset.endpoint}`;
  modelSelect.innerHTML = "";
  preset.models.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.value;
    opt.textContent = m.label;
    modelSelect.appendChild(opt);
  });
}

function renderMetrics(entries) {
  metricsList.innerHTML = "";
  entries.forEach(([k, v]) => {
    const div = document.createElement("div");
    div.className = "metric-item";
    div.innerHTML = `<dt>${k}</dt><dd>${typeof v === "number" ? v.toFixed(4) : v}</dd>`;
    metricsList.appendChild(div);
  });
}

function renderScatter(points, labels, linePoints = null, centroids = null) {
  const w = 640;
  const h = 360;
  const pad = 32;
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  const minX = Math.min(...xs) - 0.5;
  const maxX = Math.max(...xs) + 0.5;
  const minY = Math.min(...ys) - 0.5;
  const maxY = Math.max(...ys) + 0.5;
  const sx = (x) => pad + ((x - minX) / (maxX - minX || 1)) * (w - 2 * pad);
  const sy = (y) => h - pad - ((y - minY) / (maxY - minY || 1)) * (h - 2 * pad);

  let svg = "";
  if (linePoints && linePoints.length >= 2) {
    const d = linePoints.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ");
    svg += `<path d="${d}" fill="none" stroke="#10b981" stroke-width="2.5"/>`;
  }
  points.forEach((p, idx) => {
    const color = PALETTE[(labels[idx] || 0) % PALETTE.length];
    svg += `<circle cx="${sx(p[0]).toFixed(1)}" cy="${sy(p[1]).toFixed(1)}" r="5" fill="${color}" opacity="0.88"/>`;
  });
  if (centroids) {
    centroids.forEach((c) => {
      const cx = sx(c[0]).toFixed(1);
      const cy = sy(c[1]).toFixed(1);
      svg += `<rect x="${cx - 6}" y="${cy - 6}" width="12" height="12" fill="#ffffff" stroke="#0f1115" stroke-width="2"/>`;
    });
  }
  scatterSvg.innerHTML = svg;
}

function renderLoss(history) {
  if (!history || history.length < 2) {
    lossContainer.classList.add("hidden");
    return;
  }
  lossContainer.classList.remove("hidden");
  const w = 640;
  const h = 160;
  const pad = 20;
  const minL = Math.min(...history);
  const maxL = Math.max(...history);
  const d = history
    .map((val, idx) => {
      const x = pad + (idx / (history.length - 1)) * (w - 2 * pad);
      const y = h - pad - ((val - minL) / (maxL - minL || 1)) * (h - 2 * pad);
      return `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  lossSvg.innerHTML = `<path d="${d}" fill="none" stroke="#3b82f6" stroke-width="2"/>`;
}

async function runExperiment() {
  const preset = PRESETS[taskSelect.value];
  const payload = preset.buildPayload(modelSelect.value);
  statusBox.textContent = "Running...";
  try {
    const res = await fetch(preset.endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) {
      statusBox.textContent = data.error?.message || "Request failed";
      return;
    }

    if (taskSelect.value === "regression_linear") {
      const pts = payload.X_train.map((x, i) => [x[0], payload.y_train[i]]);
      const linePts = payload.X_train.map((x, i) => [x[0], data.predictions[i]]);
      renderScatter(pts, pts.map(() => 0), linePts);
      renderLoss(data.loss_history);
      renderMetrics(Object.entries(data.train_metrics));
    } else if (taskSelect.value === "clustering_blobs") {
      renderScatter(payload.X, data.labels, null, data.centroids);
      renderLoss(null);
      renderMetrics([["Inertia", data.inertia], ["Iterations", data.n_iter]]);
    } else {
      renderScatter(payload.X_train, data.predictions);
      renderLoss(data.loss_history);
      renderMetrics(Object.entries(data.train_metrics));
    }
    statusBox.textContent = `Completed (${data.model}).`;
  } catch (err) {
    statusBox.textContent = `Network error: ${err.message}`;
  }
}

taskSelect.addEventListener("change", () => {
  syncModels();
  runExperiment();
});
runBtn.addEventListener("click", runExperiment);

syncModels();
runExperiment();
