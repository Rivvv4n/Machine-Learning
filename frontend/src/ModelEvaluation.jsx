function displayClassName(name) {
  return String(name).replaceAll("_", " ");
}

function formatPercent(value) {
  if (value === null || value === undefined || value === "") return "-";
  const number = Number(value);
  if (!Number.isFinite(number)) return "-";
  return `${(number <= 1 ? number * 100 : number).toFixed(1)}%`;
}

function getSeries(history, key, label, color, isAccuracy = false) {
  const values = history?.[key];
  if (!Array.isArray(values)) return null;
  const points = values.map(Number).filter(Number.isFinite);
  if (!points.length) return null;
  return {
    label,
    color,
    points: points.map((value) => (isAccuracy && value <= 1 ? value * 100 : value)),
  };
}

function TrainingChart({ title, history, keys, isAccuracy = false }) {
  const colors = ["#277a4a", "#e59643"];
  const series = keys
    .map(([key, label], index) =>
      getSeries(history, key, label, colors[index], isAccuracy),
    )
    .filter(Boolean);

  if (!series.length) {
    return (
      <section className="evaluation-card">
        <h3>{title}</h3>
        <p className="evaluation-empty">Riwayat training belum tersedia.</p>
      </section>
    );
  }

  const allValues = series.flatMap((item) => item.points);
  const maxValue = isAccuracy ? 100 : Math.max(...allValues, 0.001);
  const minValue = isAccuracy ? 0 : Math.min(...allValues, 0);
  const range = maxValue - minValue || 1;
  const chart = { left: 44, top: 16, width: 540, height: 150 };
  const coordinates = (values) =>
    values.map((value, index) => {
      const x =
        chart.left +
        (values.length === 1 ? chart.width / 2 : (index / (values.length - 1)) * chart.width);
      const y = chart.top + ((maxValue - value) / range) * chart.height;
      return `${x},${y}`;
    }).join(" ");

  return (
    <section className="evaluation-card">
      <h3>{title}</h3>
      <div className="training-chart-wrap">
        <svg
          className="training-chart"
          viewBox="0 0 620 205"
          role="img"
          aria-label={`Kurva ${title}`}
        >
          {[0, 1, 2, 3].map((line) => {
            const y = chart.top + (line / 3) * chart.height;
            return (
              <line
                key={line}
                x1={chart.left}
                x2={chart.left + chart.width}
                y1={y}
                y2={y}
                className="chart-grid-line"
              />
            );
          })}
          {series.map((item) => (
            <polyline
              key={item.label}
              points={coordinates(item.points)}
              fill="none"
              stroke={item.color}
              strokeWidth="3"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          ))}
          <text x={chart.left} y="190" className="chart-axis-label">Epoch 1</text>
          <text x={chart.left + chart.width} y="190" textAnchor="end" className="chart-axis-label">
            Epoch {Math.max(...series.map((item) => item.points.length))}
          </text>
        </svg>
      </div>
      <div className="chart-legend">
        {series.map((item) => (
          <span key={item.label}>
            <i style={{ backgroundColor: item.color }} />
            {item.label}
          </span>
        ))}
      </div>
    </section>
  );
}

function ConfusionMatrix({ matrix, classes }) {
  const validMatrix =
    Array.isArray(matrix) &&
    matrix.length > 0 &&
    matrix.every((row) => Array.isArray(row) && row.length === matrix.length);

  if (!validMatrix) {
    return (
      <section className="evaluation-card">
        <h3>Confusion matrix</h3>
        <p className="evaluation-empty">Confusion matrix belum tersedia di metadata model.</p>
      </section>
    );
  }

  const labels =
    classes.length === matrix.length
      ? classes
      : matrix.map((_, index) => `Kelas ${index + 1}`);
  const maxValue = Math.max(0, ...matrix.flat().map(Number).filter(Number.isFinite));

  return (
    <section className="evaluation-card">
      <h3>Confusion matrix</h3>
      <p className="evaluation-caption">Baris: label aktual · Kolom: hasil prediksi</p>
      <div className="confusion-matrix-scroll">
        <table className="confusion-matrix">
          <thead>
            <tr>
              <th>Aktual ↓ / Prediksi →</th>
              {labels.map((label) => <th key={label}>{displayClassName(label)}</th>)}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, rowIndex) => (
              <tr key={labels[rowIndex]}>
                <th>{displayClassName(labels[rowIndex])}</th>
                {row.map((value, columnIndex) => {
                  const count = Number(value);
                  const alpha = maxValue > 0 && Number.isFinite(count)
                    ? 0.06 + (count / maxValue) * 0.28
                    : 0;
                  return (
                    <td
                      key={`${rowIndex}-${columnIndex}`}
                      style={{ backgroundColor: `rgba(39, 122, 74, ${alpha})` }}
                    >
                      {Number.isFinite(count) ? count : "-"}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function PerClassMetrics({ metrics, classes }) {
  const perClass = metrics?.per_class;
  const labels = classes.length
    ? classes.filter((name) => perClass?.[name])
    : Object.keys(perClass || {});

  return (
    <section className="evaluation-card">
      <h3>Precision, recall, dan F1 per kelas</h3>
      {labels.length ? (
        <div className="per-class-scroll">
          <table className="per-class-table">
            <thead>
              <tr><th>Kelas</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Support</th></tr>
            </thead>
            <tbody>
              {labels.map((name) => {
                const row = perClass[name];
                return (
                  <tr key={name}>
                    <th>{displayClassName(name)}</th>
                    <td>{formatPercent(row.precision)}</td>
                    <td>{formatPercent(row.recall)}</td>
                    <td>{formatPercent(row.f1_score)}</td>
                    <td>
                      {row.support !== null && row.support !== undefined && Number.isFinite(Number(row.support))
                        ? Number(row.support)
                        : "-"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="evaluation-empty">Metrik per kelas belum tersedia di metadata model.</p>
      )}
    </section>
  );
}

export default function ModelEvaluation({ metrics, classes, top2MarginThreshold }) {
  const history = metrics?.training_history || {};
  const hasConfusionMatrix =
    Array.isArray(metrics?.confusion_matrix) && metrics.confusion_matrix.length > 0;
  const hasPerClassMetrics =
    metrics?.per_class && Object.keys(metrics.per_class).length > 0;
  const hasTrainingHistory = ["accuracy", "val_accuracy", "loss", "val_loss"].some(
    (key) => Array.isArray(history[key]) && history[key].length > 0,
  );
  const hasEvaluationData =
    hasConfusionMatrix || hasPerClassMetrics || hasTrainingHistory;

  return (
    <section className="evaluation-page">
      <div className="evaluation-heading">
        <span className="evaluation-eyebrow">MODEL &amp; VALIDASI</span>
        <h1>Evaluasi model</h1>
        <p>
          Ringkasan performa pada data evaluasi dan riwayat training model.
          Ambang prediksi ragu saat selisih top-1 dan top-2 ≤ {top2MarginThreshold} poin persentase.
        </p>
      </div>

      <div className="evaluation-notice" role="status">
        {hasEvaluationData
          ? "Angka di bawah berasal dari metadata model. Pastikan metrik dihitung pada data uji yang tidak digunakan untuk training."
          : "Hasil evaluasi dan riwayat training belum tersedia. Belum ada dataset berlabel atau file history training di repository; angka tidak ditampilkan daripada mengarang hasil."}
      </div>

      <ConfusionMatrix matrix={metrics?.confusion_matrix} classes={classes} />
      <PerClassMetrics metrics={metrics} classes={classes} />

      <div className="evaluation-chart-grid">
        <TrainingChart
          title="Akurasi training"
          history={history}
          keys={[["accuracy", "Training"], ["val_accuracy", "Validasi"]]}
          isAccuracy
        />
        <TrainingChart
          title="Loss training"
          history={history}
          keys={[["loss", "Training"], ["val_loss", "Validasi"]]}
        />
      </div>
      {!hasTrainingHistory && (
        <p className="evaluation-caption">
          Simpan array <code>accuracy</code>, <code>val_accuracy</code>, <code>loss</code>, dan <code>val_loss</code> di{" "}
          <code>metrics.training_history</code> pada <code>model_metadata.json</code> untuk menampilkan kurva.
        </p>
      )}
    </section>
  );
}
