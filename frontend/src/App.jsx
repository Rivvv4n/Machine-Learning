import { useEffect, useRef, useState } from "react";
import {
  ArrowDownToLine,
  Check,
  CircleAlert,
  Clock3,
  Leaf,
  ShieldCheck,
  Sparkles,
  Upload,
  X,
} from "lucide-react";

function downloadCsv(rows) {
  const columns = ["Waktu", "Nama file", "Prediksi", "Probabilitas (%)"];
  const escapeCsv = (value) => `"${String(value).replaceAll('"', '""')}"`;
  const content = [
    columns.map(escapeCsv).join(","),
    ...rows.map((row) =>
      [row.timestamp, row.filename, row.label, row.probability].map(escapeCsv).join(","),
    ),
  ].join("\r\n");
  const url = URL.createObjectURL(new Blob(["\ufeff", content], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "hasil-deteksi-daun-cabai.csv";
  link.click();
  URL.revokeObjectURL(url);
}

function App() {
  const inputRef = useRef(null);
  const [status, setStatus] = useState("checking");
  const [modelReady, setModelReady] = useState(false);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);

  useEffect(() => {
    let active = true;
    fetch("/api/health")
      .then(async (response) => {
        if (!response.ok) throw new Error("Backend tidak merespons.");
        return response.json();
      })
      .then((health) => {
        if (!active) return;
        setModelReady(health.model_loaded);
        setStatus(health.model_loaded ? "ready" : "missing-model");
      })
      .catch(() => active && setStatus("offline"));
    return () => { active = false; };
  }, []);

  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  function selectFile(nextFile) {
    if (!nextFile) return;
    if (!nextFile.type.startsWith("image/")) {
      setError("Pilih file gambar berformat JPG, PNG, atau WebP.");
      return;
    }
    if (nextFile.size > 10 * 1024 * 1024) {
      setError("Ukuran gambar maksimal 10 MB.");
      return;
    }
    if (preview) URL.revokeObjectURL(preview);
    setFile(nextFile);
    setPreview(URL.createObjectURL(nextFile));
    setResult(null);
    setError("");
  }

  function clearFile() {
    if (preview) URL.revokeObjectURL(preview);
    setFile(null);
    setPreview("");
    setResult(null);
    setError("");
    if (inputRef.current) inputRef.current.value = "";
  }

  async function analyze(event) {
    event.preventDefault();
    if (!file || loading) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const form = new FormData();
      form.append("file", file);
      const response = await fetch("/api/predict", { method: "POST", body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Prediksi gagal dijalankan.");
      const row = {
        timestamp: new Date().toLocaleString("id-ID"),
        filename: data.filename,
        label: data.label,
        probability: data.probability,
        ranked: data.ranked,
        preview,
      };
      setResult(row);
      setHistory((previous) => [row, ...previous]);
    } catch (requestError) {
      setError(requestError.message || "Tidak dapat menghubungi backend.");
    } finally {
      setLoading(false);
    }
  }

  const statusText = {
    checking: "Memeriksa model",
    ready: "Model siap",
    "missing-model": "Model belum dipasang",
    offline: "Backend tidak aktif",
  }[status];

  return (
    <main className="page-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="CabaiSehat beranda">
          <span className="brand-mark"><Leaf size={19} /></span>
          <span>cabai<span className="brand-accent">sehat</span></span>
        </a>
        <div className={`service-status ${status}`} role="status">
          <span className="status-dot" />{statusText}
        </div>
      </header>

      <section className="hero">
        <div className="hero-copy">
          <div className="eyebrow"><Sparkles size={14} /> DETEKSI DAUN CABAI</div>
          <h1>Lihat kondisi daun.<br /><span>Deteksi lebih awal.</span></h1>
          <p>Unggah foto daun cabai untuk membantu mengenali tanda sehat, layu, bercak, atau kondisi kering.</p>
          <div className="trust-note"><ShieldCheck size={16} /> Gunakan sebagai pendukung keputusan budidaya</div>
        </div>
        <div className="hero-art" aria-hidden="true">
          <div className="leaf leaf-one" /><div className="leaf leaf-two" /><div className="leaf leaf-three" />
          <div className="hero-scan"><Leaf size={42} /><span /></div>
          <div className="art-spark">✳</div>
        </div>
      </section>

      {status === "missing-model" && (
        <div className="setup-notice" role="status">
          <CircleAlert size={18} />
          <div><b>Model belum tersedia</b><p>Letakkan <code>daun_cabai.onnx</code> di <code>hasil/model/</code> lalu mulai ulang backend.</p></div>
        </div>
      )}
      {status === "offline" && (
        <div className="setup-notice" role="alert">
          <CircleAlert size={18} />
          <div><b>Backend tidak dapat dihubungi</b><p>Aktifkan virtual environment, lalu jalankan <code>python app.py</code> dari folder <code>backend</code>.</p></div>
        </div>
      )}

      <section className="workspace">
        <div className="analysis-card">
          <div className="section-heading">
            <div className="heading-icon"><Leaf size={19} /></div>
            <div><h2>Deteksi kondisi daun</h2><p>Unggah satu foto daun yang jelas dan fokus.</p></div>
          </div>

          <form onSubmit={analyze}>
            <input
              ref={inputRef}
              className="sr-only"
              id="leaf-image"
              type="file"
              accept="image/jpeg,image/png,image/webp"
              onChange={(event) => selectFile(event.target.files?.[0])}
            />
            {!preview ? (
              <label
                className={`upload-zone ${dragging ? "dragging" : ""}`}
                htmlFor="leaf-image"
                onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                onDragLeave={() => setDragging(false)}
                onDrop={(event) => {
                  event.preventDefault();
                  setDragging(false);
                  selectFile(event.dataTransfer.files?.[0]);
                }}
              >
                <span className="upload-icon"><Upload size={21} /></span>
                <b>Pilih foto daun cabai</b>
                <small>atau seret dan letakkan gambar di sini</small>
                <em>JPG, PNG, atau WebP • maks. 10 MB</em>
              </label>
            ) : (
              <div className="preview-wrap">
                <img src={preview} alt="Pratinjau daun cabai" />
                <button type="button" className="remove-button" onClick={clearFile} aria-label="Hapus gambar"><X size={16} /></button>
                <div className="preview-label"><Leaf size={13} /> {file?.name}</div>
              </div>
            )}
            {error && <div className="error-message"><CircleAlert size={16} />{error}</div>}
            <button className="analyze-button" type="submit" disabled={!file || loading || !modelReady}>
              {loading ? "Mendeteksi..." : "Deteksi kondisi daun"} <Leaf size={17} />
            </button>
          </form>

          {result && (
            <section className="result-panel" aria-live="polite">
              <div className="result-topline">
                <span className="result-indicator clear"><Check size={17} /></span>
                <div><span className="result-kicker">HASIL MODEL</span><h3>{result.label}</h3></div>
                <span className="result-score">{result.probability.toFixed(2)}%</span>
              </div>
              <div className="result-bars">
                {result.ranked.map((item) => (
                  <div className="result-bar" key={item.label}>
                    <span>{item.label}</span>
                    <div><i style={{ width: `${item.probability}%` }} /></div>
                    <b>{item.probability.toFixed(1)}%</b>
                  </div>
                ))}
              </div>
              <p className="disclaimer">Prediksi model bukan diagnosis final. Periksa gejala dan kondisi lapangan.</p>
            </section>
          )}
        </div>

        <aside className="guide-card">
          <div className="guide-header"><span className="guide-icon"><ShieldCheck size={18} /></span><h2>Cara mengambil foto</h2></div>
          <div className="photo-tip"><span>01</span><div><b>Ambil dari dekat</b><p>Penuhi bingkai dengan permukaan daun.</p></div></div>
          <div className="photo-tip"><span>02</span><div><b>Gunakan cahaya baik</b><p>Hindari bayangan tebal dan pencahayaan gelap.</p></div></div>
          <div className="photo-tip"><span>03</span><div><b>Satu daun utama</b><p>Hindari latar belakang yang ramai atau banyak daun.</p></div></div>
          <div className="guide-caution"><CircleAlert size={16} /><p>Hasil dapat berbeda pada resolusi rendah, foto kabur, atau kondisi yang belum ada dalam data training.</p></div>
        </aside>
      </section>

      {history.length > 0 && (
        <section className="history-section">
          <div className="history-heading">
            <div><h2>Riwayat deteksi</h2><p>{history.length} gambar dalam sesi ini</p></div>
            <button className="download-button" onClick={() => downloadCsv(history)}><ArrowDownToLine size={16} /> Unduh CSV</button>
          </div>
          <div className="history-list">
            {history.map((item, index) => (
              <article className="history-row" key={`${item.timestamp}-${index}`}>
                {item.preview ? <img className="history-thumb" src={item.preview} alt="" /> : <span className="history-mark" />}
                <div className="history-comment"><p>{item.filename}</p><span><Clock3 size={12} /> {item.timestamp}</span></div>
                <div className="history-prediction"><b>{item.label}</b><span>{item.probability.toFixed(2)}%</span></div>
              </article>
            ))}
          </div>
        </section>
      )}

      <footer className="footer">
        <span>cabai<span className="brand-accent">sehat</span> <span className="footer-divider">/</span> Deteksi daun berbantuan ML</span>
        <span className="footer-note">Hasil awal untuk membantu pengamatan tanaman.</span>
      </footer>
    </main>
  );
}

export default App;
