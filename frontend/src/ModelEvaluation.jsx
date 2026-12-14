function displayClassName(name) {
  return String(name).replaceAll("_", " ");
}

function formatPercent(value, digits = 2) {
  if (value === null || value === undefined || value === "") return "-";
  const number = Number(value);
  if (!Number.isFinite(number)) return "-";
  return `${(number <= 1 ? number * 100 : number).toFixed(digits)}%`;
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
    return null;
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
    return null;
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

  if (!labels.length) {
    return null;
  }

  return (
    <section className="evaluation-card">
      <h3>Precision, recall, dan F1 per kelas</h3>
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
                  <td>{formatPercent(row.precision, 1)}</td>
                  <td>{formatPercent(row.recall, 1)}</td>
                  <td>{formatPercent(row.f1_score, 1)}</td>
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
    </section>
  );
}

export default function ModelEvaluation({
  modelName = "ResNet50",
  metrics,
  classes,
  confidenceThreshold = 65,
  ttaMinAgreement = 3,
  ttaTotal = 4,
  decisionRule = "",
}) {
  const testSet = metrics?.evaluasi_test_set || {};
  const fieldEval = metrics?.evaluasi_foto_lapangan || {};
  const split = metrics?.data_split || {};
  const history = metrics?.training_history || {};

  const testAccuracy = testSet.accuracy ?? metrics?.accuracy;
  const macroF1 = testSet.macro_f1 ?? metrics?.macro_f1;
  const fieldAccuracy = fieldEval.akurasi_sistem_pct;
  const fieldCount = fieldEval.foto_berlabel;
  const totalSamples =
    Number(split.train || 0) + Number(split.val || 0) + Number(split.test || 0);

  const hasSummaryMetrics =
    testAccuracy !== undefined ||
    macroF1 !== undefined ||
    fieldAccuracy !== undefined ||
    totalSamples > 0;
  const hasTrainingHistory = ["accuracy", "val_accuracy", "loss", "val_loss"].some(
    (key) => Array.isArray(history[key]) && history[key].length > 0,
  );

  return (
    <section className="evaluation-page">
      <div className="evaluation-heading">
        <span className="evaluation-eyebrow">MODEL &amp; VALIDASI • {modelName.toUpperCase()}</span>
        <h1>Evaluasi model {modelName}</h1>
        <p>
          Ringkasan performa model pada <i>test set</i> dan uji foto lapangan berdasarkan{" "}
          <code>model_metadata.json</code>. Foto ditolak otomatis bila kelas teratas adalah{" "}
          <code>Non_Leaf</code>, confidence &lt; {confidenceThreshold}%, atau kesepakatan TTA &lt; {ttaMinAgreement}/{ttaTotal}.
        </p>
      </div>

      {hasSummaryMetrics ? (
        <div className="eval-kpi-grid">
          <div className="eval-kpi-card">
            <span>Akurasi Test Set</span>
            <b>{formatPercent(testAccuracy, 2)}</b>
            <small>{split.test ? `${split.test} citra uji independen` : "Evaluasi data uji"}</small>
          </div>
          <div className="eval-kpi-card">
            <span>Macro F1-Score</span>
            <b>{formatPercent(macroF1, 2)}</b>
            <small>{classes.length || 7} kelas seimbang</small>
          </div>
          <div className="eval-kpi-card">
            <span>Uji Foto Lapangan</span>
            <b>{fieldAccuracy !== undefined ? `${Number(fieldAccuracy).toFixed(1)}%` : "-"}</b>
            <small>
              {fieldCount
                ? `${fieldCount} foto berlabel (Crop 1:1 + TTA ${ttaTotal}x)`
                : "Crop 1:1 + TTA"}
            </small>
          </div>
          <div className="eval-kpi-card">
            <span>Pembagian Dataset</span>
            <b>{totalSamples > 0 ? totalSamples.toLocaleString("id-ID") : "-"}</b>
            <small>
              {totalSamples > 0
                ? `Train ${split.train} · Val ${split.val} · Test ${split.test}`
                : "Total citra dataset"}
            </small>
          </div>
        </div>
      ) : (
        <div className="evaluation-notice" role="status">
          Metrik evaluasi belum tersedia di <code>model_metadata.json</code>.
        </div>
      )}

      <section className="evaluation-card">
        <h3>Aturan inferensi &amp; penolakan sistem</h3>
        <ul className="eval-rule-list">
          <li>
            <b>Prapemrosesan identik notebook:</b> koreksi orientasi EXIF, PNG transparan ke latar putih,{" "}
            <i>center crop</i> persegi 1:1, resize <code>224×224</code> bilinear, piksel{" "}
            <code>0–255 float32</code> tanpa dibagi 255.
          </li>
          <li>
            <b>Test-Time Augmentation (TTA {ttaTotal} variasi):</b> gambar asli, flip horizontal, flip vertikal, dan zoom tengah 90% dirata-rata probabilitasnya.
          </li>
          <li>
            <b>Aturan penolakan:</b>{" "}
            {decisionRule ||
              `DITOLAK jika kelas top-1 == Non_Leaf ATAU confidence < ${confidenceThreshold}% ATAU kesepakatan TTA < ${ttaMinAgreement}/${ttaTotal}.`}
          </li>
          {classes.length > 0 && (
            <li>
              <b>Urutan {classes.length} kelas model:</b>{" "}
              <code>{classes.join(", ")}</code>
            </li>
          )}
        </ul>
      </section>

      <ConfusionMatrix matrix={metrics?.confusion_matrix} classes={classes} />
      <PerClassMetrics metrics={metrics} classes={classes} />

      {hasTrainingHistory && (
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
      )}
    </section>
  );
}
