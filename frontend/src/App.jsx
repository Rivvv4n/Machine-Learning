import { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowDownToLine,
  BarChart3,
  BookOpen,
  Camera,
  Check,
  CircleAlert,
  Clock3,
  Crop,
  ExternalLink,
  FlaskConical,
  Layers,
  Leaf,
  Move,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Stethoscope,
  Trash2,
  Upload,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import ModelEvaluation from "./ModelEvaluation.jsx";

const MIN_CROP_OUTPUT_SIZE = 512;
const MAX_CROP_OUTPUT_SIZE = 1024;
const MIN_ZOOM = 1;
const MAX_ZOOM = 3;

function clampCropOffset(offset, zoom, meta, boxSize) {
  if (!meta.width || !meta.height || !boxSize) return { x: 0, y: 0 };
  const baseScale = Math.max(boxSize / meta.width, boxSize / meta.height);
  const renderedW = meta.width * baseScale * zoom;
  const renderedH = meta.height * baseScale * zoom;
  const maxX = Math.max(0, (renderedW - boxSize) / 2);
  const maxY = Math.max(0, (renderedH - boxSize) / 2);
  return {
    x: Math.min(maxX, Math.max(-maxX, offset.x)),
    y: Math.min(maxY, Math.max(-maxY, offset.y)),
  };
}

function summarizeTreatment(treatment) {
  if (!treatment) return "-";
  return treatment.steps.map((step) => `${step.title}: ${step.detail}`).join(" | ");
}

function summarizeReferences(treatment) {
  if (!treatment?.references?.length) return "-";
  return treatment.references
    .map((ref) => `[${ref.type}] ${ref.citation} (${ref.url})`)
    .join(" ; ");
}

function formatVerificationStatus(row) {
  if (row.isRejected) {
    if (row.rejectionReasons?.length) {
      return `Ditolak (${row.rejectionReasons.join("; ")})`;
    }
    return "Ditolak (Foto bukan daun cabai atau kurang jelas)";
  }
  return `Diterima (Confidence >= ${row.confidenceThreshold}%, TTA ${row.ttaSepakat})`;
}

function downloadCsv(rows) {
  const columns = [
    "Waktu",
    "Nama file",
    "Status Keputusan",
    "Hasil Diagnosis",
    "Confidence (%)",
    "Kesepakatan TTA",
    "Kelas Kedua (Alternatif)",
    "Status Verifikasi",
    "Saran Penanganan",
    "Sumber Literatur (Jurnal / E-Book)",
  ];
  const escapeCsv = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;
  const content = [
    columns.map(escapeCsv).join(","),
    ...rows.map((row) =>
      [
        row.timestamp,
        row.filename,
        row.isRejected ? "DITOLAK" : "DITERIMA",
        row.isRejected
          ? "Foto ditolak (bukan daun cabai / kurang jelas)"
          : `${row.label} (${row.rawLabel})`,
        row.probability,
        row.ttaSepakat,
        row.secondCandidate
          ? `${row.secondCandidate.label} (${row.secondCandidate.probability}%)`
          : "-",
        formatVerificationStatus(row),
        row.isRejected ? "-" : summarizeTreatment(row.treatment),
        row.isRejected ? "-" : summarizeReferences(row.treatment),
      ]
        .map(escapeCsv)
        .join(","),
    ),
  ].join("\r\n");
  const url = URL.createObjectURL(
    new Blob(["\ufeff", content], { type: "text/csv;charset=utf-8" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = "hasil-deteksi-daun-cabai.csv";
  link.click();
  URL.revokeObjectURL(url);
}

function App() {
  const inputRef = useRef(null);
  const mobileCaptureRef = useRef(null);
  const videoRef = useRef(null);
  const streamRef = useRef(null);

  // Referensi untuk fitur crop interaktif 1:1
  const cropViewportRef = useRef(null);
  const cropImgRef = useRef(null);
  const dragOriginRef = useRef(null);

  const [status, setStatus] = useState("checking");
  const [modelReady, setModelReady] = useState(false);
  const [modelName, setModelName] = useState("ResNet50");
  const [numClasses, setNumClasses] = useState(7);
  const [defaultThreshold, setDefaultThreshold] = useState(65);
  const [ttaMinAgreement, setTtaMinAgreement] = useState(3);
  const [ttaVariants, setTtaVariants] = useState([
    "original",
    "flip_h",
    "flip_v",
    "zoom_90",
  ]);
  const [decisionRule, setDecisionRule] = useState("");
  const [classNames, setClassNames] = useState([]);
  const [modelMetrics, setModelMetrics] = useState({});
  const [activePage, setActivePage] = useState("prediction");
  const [inputMode, setInputMode] = useState("upload");
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraStarting, setCameraStarting] = useState(false);
  const [facingMode, setFacingMode] = useState("environment");
  const [capturedFromCamera, setCapturedFromCamera] = useState(false);

  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);

  // State crop 1:1
  const [viewportSize, setViewportSize] = useState(320);
  const [imgMeta, setImgMeta] = useState({ width: 0, height: 0 });
  const [cropZoom, setCropZoom] = useState(1);
  const [cropOffset, setCropOffset] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
    setCameraStarting(false);
  }, []);

  const checkHealth = useCallback(async () => {
    try {
      const response = await fetch("/api/health");
      if (!response.ok) throw new Error("Backend tidak merespons.");
      const health = await response.json();
      setModelReady(Boolean(health.model_loaded));
      if (health.model_name) setModelName(health.model_name);
      if (Array.isArray(health.classes) && health.classes.length > 0) {
        setNumClasses(health.classes.length);
        setClassNames(health.classes);
      }
      if (health.metrics && typeof health.metrics === "object" && !Array.isArray(health.metrics)) {
        setModelMetrics(health.metrics);
      }
      if (typeof health.confidence_threshold === "number") {
        setDefaultThreshold(Math.round(health.confidence_threshold * 10000) / 100);
      }
      if (typeof health.tta_min_agreement === "number") {
        setTtaMinAgreement(health.tta_min_agreement);
      }
      if (Array.isArray(health.tta_variants) && health.tta_variants.length > 0) {
        setTtaVariants(health.tta_variants);
      }
      if (typeof health.decision_rule === "string") {
        setDecisionRule(health.decision_rule);
      }
      setStatus(health.model_loaded ? "ready" : "missing-model");
    } catch {
      setModelReady(false);
      setStatus("offline");
    }
  }, []);

  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  useEffect(() => {
    if (status === "ready") return undefined;
    const timer = setInterval(() => {
      checkHealth();
    }, 3000);
    return () => clearInterval(timer);
  }, [status, checkHealth]);

  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  // Ukur lebar kotak crop secara responsif
  useEffect(() => {
    if (!preview || !cropViewportRef.current) return;
    const node = cropViewportRef.current;

    const updateSize = () => {
      const nextSize = node.clientWidth || 320;
      setViewportSize(nextSize);
    };

    updateSize();
    const observer = new ResizeObserver(updateSize);
    observer.observe(node);
    return () => observer.disconnect();
  }, [preview]);

  // Pastikan posisi gambar tetap menutup penuh kotak crop saat zoom / ukuran berubah
  useEffect(() => {
    setCropOffset((prev) => clampCropOffset(prev, cropZoom, imgMeta, viewportSize));
  }, [cropZoom, imgMeta, viewportSize]);

  const startCamera = useCallback(
    async (preferredFacing = facingMode) => {
      stopCamera();
      setError("");

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setError("Browser tidak mendukung akses kamera langsung. Gunakan tombol Unggah Foto.");
        if (mobileCaptureRef.current) mobileCaptureRef.current.click();
        return;
      }

      setInputMode("camera");
      setCameraStarting(true);
      try {
        let stream;
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: {
              facingMode: { ideal: preferredFacing },
              width: { ideal: 1280 },
              height: { ideal: 960 },
            },
            audio: false,
          });
        } catch {
          stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        }

        streamRef.current = stream;
        setCameraActive(true);
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => { });
        }
      } catch (camError) {
        stopCamera();
        if (camError?.name === "NotAllowedError" || camError?.name === "PermissionDeniedError") {
          setError("Izin kamera ditolak. Izinkan akses kamera pada pengaturan browser lalu coba lagi.");
        } else if (camError?.name === "NotFoundError" || camError?.name === "DevicesNotFoundError") {
          setError("Perangkat kamera tidak ditemukan pada perangkat ini.");
        } else {
          setError("Kamera tidak dapat dibuka. Pastikan tidak sedang dipakai aplikasi lain.");
        }
      } finally {
        setCameraStarting(false);
      }
    },
    [facingMode, stopCamera],
  );

  useEffect(() => {
    if (cameraActive && videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
      videoRef.current.play().catch(() => { });
    }
  }, [cameraActive]);

  function resetCropState() {
    setCropZoom(1);
    setCropOffset({ x: 0, y: 0 });
    setIsPanning(false);
    dragOriginRef.current = null;
  }

  function selectFile(nextFile, fromCamera = false) {
    if (!nextFile) return;
    if (!nextFile.type.startsWith("image/")) {
      setError("Pilih file gambar berformat JPG, PNG, atau WebP.");
      return;
    }
    if (nextFile.size > 10 * 1024 * 1024) {
      setError("Ukuran gambar maksimal 10 MB.");
      return;
    }
    stopCamera();
    if (preview) URL.revokeObjectURL(preview);
    setFile(nextFile);
    setPreview(URL.createObjectURL(nextFile));
    setCapturedFromCamera(fromCamera);
    setImgMeta({ width: 0, height: 0 });
    resetCropState();
    setResult(null);
    setError("");
  }

  function clearFile() {
    stopCamera();
    if (preview) URL.revokeObjectURL(preview);
    setFile(null);
    setPreview("");
    setCapturedFromCamera(false);
    setImgMeta({ width: 0, height: 0 });
    resetCropState();
    setResult(null);
    setError("");
    if (inputRef.current) inputRef.current.value = "";
    if (mobileCaptureRef.current) mobileCaptureRef.current.value = "";
  }

  function handleSwitchMode(nextMode) {
    if (nextMode === "upload") {
      stopCamera();
      setInputMode("upload");
      setError("");
    } else {
      clearFile();
      startCamera(facingMode);
    }
  }

  function handleFlipCamera() {
    const nextFacing = facingMode === "environment" ? "user" : "environment";
    setFacingMode(nextFacing);
    startCamera(nextFacing);
  }

  function capturePhoto() {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) {
      setError("Kamera belum siap mengambil gambar. Tunggu sebentar lalu coba lagi.");
      return;
    }

    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext("2d");
    if (!context) {
      setError("Gagal memproses tangkapan kamera.");
      return;
    }

    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          setError("Gagal menyimpan foto dari kamera.");
          return;
        }
        const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
        const capturedFile = new File([blob], `kamera-daun-${timestamp}.jpg`, {
          type: "image/jpeg",
        });
        selectFile(capturedFile, true);
      },
      "image/jpeg",
      0.95,
    );
  }

  function retakePhoto() {
    clearFile();
    startCamera(facingMode);
  }

  // Handler interaksi geser & zoom kotak crop
  function handleCropImageLoad(event) {
    const { naturalWidth, naturalHeight } = event.currentTarget;
    setImgMeta({ width: naturalWidth, height: naturalHeight });
    setCropZoom(1);
    setCropOffset({ x: 0, y: 0 });
    setIsPanning(false);
    dragOriginRef.current = null;
  }

  function handleCropPointerDown(event) {
    if (!imgMeta.width) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    setIsPanning(true);
    dragOriginRef.current = {
      startX: event.clientX,
      startY: event.clientY,
      originX: cropOffset.x,
      originY: cropOffset.y,
    };
  }

  function handleCropPointerMove(event) {
    if (!dragOriginRef.current) return;
    const dx = event.clientX - dragOriginRef.current.startX;
    const dy = event.clientY - dragOriginRef.current.startY;
    const next = {
      x: dragOriginRef.current.originX + dx,
      y: dragOriginRef.current.originY + dy,
    };
    setCropOffset(clampCropOffset(next, cropZoom, imgMeta, viewportSize));
  }

  function handleCropPointerEnd(event) {
    if (!dragOriginRef.current) return;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    dragOriginRef.current = null;
    setIsPanning(false);
  }

  function adjustZoom(delta) {
    setCropZoom((prev) => {
      const next = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, Math.round((prev + delta) * 100) / 100));
      return next;
    });
  }

  // Siapkan payload crop persegi 1:1:
  // - Bila posisi default (zoom 1x, tanpa geser), kirim file asli secara utuh agar
  //   center-crop 1:1 + PIL BILINEAR di backend identik 100% dengan predict_example.py.
  // - Bila pengguna menggeser atau memperbesar (crop interaktif), potong area persegi 1:1
  //   secara presisi berlatar putih (PNG lossless) agar backend menerima gambar 1:1 murni.
  function buildCroppedPayload() {
    return new Promise((resolve) => {
      const imgEl = cropImgRef.current;
      if (!imgEl || !imgMeta.width || !imgMeta.height || !viewportSize) {
        resolve({ uploadFile: file, thumbUrl: preview });
        return;
      }

      const baseScale = Math.max(viewportSize / imgMeta.width, viewportSize / imgMeta.height);
      const totalScale = baseScale * cropZoom;
      const renderedW = imgMeta.width * totalScale;
      const renderedH = imgMeta.height * totalScale;
      const imgLeft = (viewportSize - renderedW) / 2 + cropOffset.x;
      const imgTop = (viewportSize - renderedH) / 2 + cropOffset.y;

      const sideSrc = Math.min(imgMeta.width, imgMeta.height, viewportSize / totalScale);
      const sx = Math.min(Math.max(0, -imgLeft / totalScale), imgMeta.width - sideSrc);
      const sy = Math.min(Math.max(0, -imgTop / totalScale), imgMeta.height - sideSrc);

      // Buat thumbnail kecil 1:1 untuk riwayat deteksi
      const makeThumbDataUrl = () => {
        const thumbCanvas = document.createElement("canvas");
        thumbCanvas.width = 160;
        thumbCanvas.height = 160;
        const thumbCtx = thumbCanvas.getContext("2d");
        if (!thumbCtx) return preview;
        thumbCtx.fillStyle = "#ffffff";
        thumbCtx.fillRect(0, 0, 160, 160);
        thumbCtx.drawImage(imgEl, sx, sy, sideSrc, sideSrc, 0, 0, 160, 160);
        return thumbCanvas.toDataURL("image/jpeg", 0.8);
      };

      const isDefaultCenterCrop =
        cropZoom === 1 && cropOffset.x === 0 && cropOffset.y === 0;

      if (isDefaultCenterCrop) {
        resolve({ uploadFile: file, thumbUrl: makeThumbDataUrl() });
        return;
      }

      const outputSide = Math.min(
        MAX_CROP_OUTPUT_SIZE,
        Math.max(MIN_CROP_OUTPUT_SIZE, Math.round(sideSrc)),
      );
      const canvas = document.createElement("canvas");
      canvas.width = outputSide;
      canvas.height = outputSide;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        resolve({ uploadFile: file, thumbUrl: makeThumbDataUrl() });
        return;
      }

      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, outputSide, outputSide);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(imgEl, sx, sy, sideSrc, sideSrc, 0, 0, outputSide, outputSide);

      const thumbUrl = makeThumbDataUrl();
      canvas.toBlob(
        (blob) => {
          if (!blob) {
            resolve({ uploadFile: file, thumbUrl });
            return;
          }
          const baseName = (file?.name || "daun-cabai").replace(/\.[^/.]+$/, "");
          const croppedFile = new File([blob], `${baseName}-crop.png`, {
            type: "image/png",
          });
          resolve({ uploadFile: croppedFile, thumbUrl });
        },
        "image/png",
      );
    });
  }

  async function analyze(event) {
    event.preventDefault();
    if (!file || loading) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const { uploadFile, thumbUrl } = await buildCroppedPayload();
      const form = new FormData();
      form.append("file", uploadFile);
      const response = await fetch("/api/predict", { method: "POST", body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Prediksi gagal dijalankan.");
      const ranked = Array.isArray(data.ranked) ? data.ranked : [];
      const secondCandidate =
        data.second_candidate || (ranked.length >= 2 ? ranked[1] : null);
      const isRejected = Boolean(data.is_rejected ?? data.ditolak);
      const ttaAgreement =
        typeof data.tta_agreement === "number" ? data.tta_agreement : 1;
      const ttaTotal = typeof data.tta_total === "number" ? data.tta_total : 1;
      const ttaMin =
        typeof data.tta_min_agreement === "number"
          ? data.tta_min_agreement
          : ttaMinAgreement;

      const row = {
        id:
          typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
            ? crypto.randomUUID()
            : `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        timestamp: new Date().toLocaleString("id-ID"),
        filename: file.name || data.filename,
        label: data.label,
        rawLabel: data.raw_label || data.kelas_top1 || data.label,
        displayTitle: isRejected
          ? data.rejection_message ||
            "Foto bukan daun cabai atau kurang jelas, coba foto lagi"
          : data.label,
        probability: Number(data.probability ?? 0),
        confidenceThreshold: data.confidence_threshold ?? defaultThreshold,
        isRejected,
        rejectionMessage:
          data.rejection_message ||
          "Foto bukan daun cabai atau kurang jelas, coba foto lagi.",
        rejectionReasons: Array.isArray(data.rejection_reasons)
          ? data.rejection_reasons
          : [],
        belowThreshold: Boolean(data.below_threshold),
        isNonLeaf: Boolean(data.is_non_leaf),
        lowTtaAgreement: Boolean(data.low_tta_agreement),
        ttaAgreement,
        ttaTotal,
        ttaMinAgreement: ttaMin,
        ttaSepakat: data.tta_sepakat || `${ttaAgreement}/${ttaTotal}`,
        ttaDetails: Array.isArray(data.tta_details) ? data.tta_details : [],
        secondCandidate,
        topTwoMargin:
          typeof data.top_two_margin === "number" ? data.top_two_margin : null,
        rejectClass: data.reject_class || "Non_Leaf",
        predictionStatus: data.prediction_status || (isRejected ? "rejected" : "accepted"),
        treatment: isRejected ? null : data.treatment || null,
        ranked,
        preview: thumbUrl,
      };
      setResult(row);
      setHistory((previous) => [row, ...previous]);
    } catch (requestError) {
      setError(requestError.message || "Tidak dapat menghubungi backend.");
    } finally {
      setLoading(false);
    }
  }

  function removeHistoryItem(targetId) {
    setHistory((previous) => {
      const removed = previous.find((item) => item.id === targetId);
      if (removed?.preview?.startsWith("blob:") && removed.preview !== preview) {
        URL.revokeObjectURL(removed.preview);
      }
      return previous.filter((item) => item.id !== targetId);
    });
  }

  function navigateToPage(page) {
    if (page !== "prediction") stopCamera();
    setActivePage(page);
  }

  // Hitung style gambar di dalam kotak crop 1:1
  const cropImgStyle = (() => {
    if (!imgMeta.width || !imgMeta.height) {
      return {
        width: "100%",
        height: "100%",
        objectFit: "cover",
        display: "block",
        pointerEvents: "none",
        userSelect: "none",
      };
    }
    const baseScale = Math.max(viewportSize / imgMeta.width, viewportSize / imgMeta.height);
    const totalScale = baseScale * cropZoom;
    const renderedW = imgMeta.width * totalScale;
    const renderedH = imgMeta.height * totalScale;
    const left = (viewportSize - renderedW) / 2 + cropOffset.x;
    const top = (viewportSize - renderedH) / 2 + cropOffset.y;
    return {
      position: "absolute",
      left: `${left}px`,
      top: `${top}px`,
      width: `${renderedW}px`,
      height: `${renderedH}px`,
      maxWidth: "none",
      maxHeight: "none",
      pointerEvents: "none",
      userSelect: "none",
      draggable: false,
    };
  })();

  const statusText = {
    checking: "Memeriksa model",
    ready: `Model siap • ${modelName}`,
    "missing-model": "Model belum dipasang",
    offline: "Backend tidak aktif",
  }[status];

  const isDiseasedResult = Boolean(!result?.isRejected && result?.treatment?.is_diseased);
  const indicatorVariant = result?.isRejected
    ? "rejected"
    : isDiseasedResult
      ? "disease"
      : "clear";

  return (
    <div className="app-layout">
      <aside className="app-sidebar" aria-label="Navigasi utama">
        <span className="sidebar-caption">MENU UTAMA</span>
        <nav className="sidebar-nav">
          <button
            type="button"
            className={`sidebar-link ${activePage === "prediction" ? "active" : ""}`}
            aria-current={activePage === "prediction" ? "page" : undefined}
            onClick={() => navigateToPage("prediction")}
          >
            <Leaf size={17} /> Prediksi daun
          </button>
          <button
            type="button"
            className={`sidebar-link ${activePage === "evaluation" ? "active" : ""}`}
            aria-current={activePage === "evaluation" ? "page" : undefined}
            onClick={() => navigateToPage("evaluation")}
          >
            <BarChart3 size={17} /> Evaluasi model
          </button>
        </nav>
        <p className="sidebar-footer">Analisis kondisi daun cabai berbantuan ML</p>
      </aside>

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

        {activePage === "prediction" ? (
          <>
            <section className="hero">
              <div className="hero-copy">
                <div className="eyebrow"><Sparkles size={14} /> DETEKSI DAUN CABAI</div>
                <h1>Lihat kondisi daun.<br /><span>Deteksi lebih awal.</span></h1>
                <p>
                  Unggah foto atau gunakan kamera langsung untuk mengenali daun sehat, bercak bakteri,
                  bercak daun Cercospora, virus keriting, defisiensi nutrisi, atau embun tepung beserta saran penanganannya.
                </p>
                <div className="trust-note">
                  <ShieldCheck size={16} /> Model {modelName} ({numClasses} kelas • ambang confidence {defaultThreshold}% • TTA {ttaMinAgreement}/{ttaVariants.length} variasi)
                </div>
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
                <div>
                  <b>Model belum tersedia</b>
                  <p>
                    Letakkan <code>model_daun_cabai_final.keras</code> dan <code>model_metadata.json</code>{" "}
                    di <code>hasil/model/</code> lalu mulai ulang backend.
                  </p>
                </div>
              </div>
            )}
            {status === "offline" && (
              <div className="setup-notice" role="alert">
                <CircleAlert size={18} />
                <div className="setup-notice-body">
                  <b>Backend belum aktif atau sedang memuat model</b>
                  <p>
                    Pastikan terminal backend menjalankan <code>python app.py</code> di folder{" "}
                    <code>Machine-Learning\backend</code> (proses muat TensorFlow &amp; ResNet50 awal butuh ~10–15 detik; halaman ini akan tersambung otomatis).
                  </p>
                </div>
                <button type="button" className="retry-health-btn" onClick={checkHealth}>
                  <RefreshCw size={13} /> Cek ulang
                </button>
              </div>
            )}

            <section className="workspace">
              <div className="analysis-card">
                <div className="section-heading-row">
                  <div className="section-heading">
                    <div className="heading-icon"><Leaf size={19} /></div>
                    <div><h2>Deteksi kondisi daun</h2><p>Unggah gambar atau ambil foto langsung dari kamera (crop persegi 1:1).</p></div>
                  </div>
                  <div className="mode-switch" role="tablist" aria-label="Metode input gambar">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={inputMode === "upload"}
                      className={`mode-tab ${inputMode === "upload" ? "active" : ""}`}
                      onClick={() => handleSwitchMode("upload")}
                    >
                      <Upload size={14} /> Unggah
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={inputMode === "camera"}
                      className={`mode-tab ${inputMode === "camera" ? "active" : ""}`}
                      onClick={() => handleSwitchMode("camera")}
                    >
                      <Camera size={14} /> Kamera
                    </button>
                  </div>
                </div>

                <form onSubmit={analyze}>
                  <input
                    ref={inputRef}
                    className="sr-only"
                    id="leaf-image"
                    type="file"
                    accept="image/jpeg,image/png,image/webp"
                    onChange={(event) => selectFile(event.target.files?.[0], false)}
                  />
                  <input
                    ref={mobileCaptureRef}
                    className="sr-only"
                    type="file"
                    accept="image/*"
                    capture="environment"
                    onChange={(event) => selectFile(event.target.files?.[0], true)}
                  />

                  {preview ? (
                    <div className="crop-editor">
                      <div className="crop-stage-outer">
                        <div
                          ref={cropViewportRef}
                          className={`crop-viewport ${isPanning ? "panning" : ""}`}
                          onPointerDown={handleCropPointerDown}
                          onPointerMove={handleCropPointerMove}
                          onPointerUp={handleCropPointerEnd}
                          onPointerCancel={handleCropPointerEnd}
                        >
                          <img
                            ref={cropImgRef}
                            src={preview}
                            alt="Area crop persegi 1:1 daun cabai"
                            style={cropImgStyle}
                            onLoad={handleCropImageLoad}
                            draggable={false}
                          />
                          <div className="crop-grid" aria-hidden="true">
                            <span />
                            <span />
                            <span />
                            <span />
                          </div>
                        </div>

                        <div className="preview-actions">
                          {(capturedFromCamera || inputMode === "camera") && (
                            <button
                              type="button"
                              className="retake-button"
                              onClick={retakePhoto}
                            >
                              <RefreshCw size={13} /> Foto ulang
                            </button>
                          )}
                          <button
                            type="button"
                            className="remove-button"
                            onClick={clearFile}
                            aria-label="Hapus gambar"
                          >
                            <X size={16} />
                          </button>
                        </div>

                        <div className="preview-label">
                          {capturedFromCamera ? <Camera size={13} /> : <Crop size={13} />} {file?.name} • 1:1
                        </div>
                      </div>

                      <div className="crop-toolbar">
                        <div className="crop-hint">
                          <Move size={13} />
                          <span>Kotak crop persegi (1:1): biarkan di tengah untuk center-crop standar atau geser &amp; zoom fokus ke satu daun</span>
                        </div>
                        <div className="crop-controls-row">
                          <button
                            type="button"
                            className="crop-icon-btn"
                            onClick={() => adjustZoom(-0.2)}
                            disabled={cropZoom <= MIN_ZOOM}
                            aria-label="Perkecil"
                            title="Perkecil"
                          >
                            <ZoomOut size={15} />
                          </button>
                          <input
                            className="crop-zoom-slider"
                            type="range"
                            min={MIN_ZOOM}
                            max={MAX_ZOOM}
                            step="0.05"
                            value={cropZoom}
                            onChange={(event) => setCropZoom(Number(event.target.value))}
                            aria-label="Perbesaran crop"
                          />
                          <button
                            type="button"
                            className="crop-icon-btn"
                            onClick={() => adjustZoom(0.2)}
                            disabled={cropZoom >= MAX_ZOOM}
                            aria-label="Perbesar"
                            title="Perbesar"
                          >
                            <ZoomIn size={15} />
                          </button>
                          <span className="crop-zoom-value">{cropZoom.toFixed(1)}×</span>
                          <button
                            type="button"
                            className="crop-reset-btn"
                            onClick={resetCropState}
                            disabled={cropZoom === 1 && cropOffset.x === 0 && cropOffset.y === 0}
                          >
                            <RotateCcw size={13} /> Reset
                          </button>
                        </div>
                      </div>
                    </div>
                  ) : inputMode === "camera" ? (
                    <div className="camera-wrap">
                      {cameraActive ? (
                        <>
                          <video
                            ref={videoRef}
                            className={`camera-video ${facingMode === "user" ? "mirrored" : ""}`}
                            autoPlay
                            playsInline
                            muted
                          />
                          <div className="camera-frame-guide" aria-hidden="true" />
                          <div className="camera-topbar">
                            <span className="camera-live-pill">
                              <i /> Kamera aktif
                            </span>
                            <div className="camera-top-actions">
                              <button
                                type="button"
                                className="camera-icon-btn"
                                onClick={handleFlipCamera}
                                title="Ganti kamera depan/belakang"
                                aria-label="Ganti kamera"
                              >
                                <RefreshCw size={15} />
                              </button>
                              <button
                                type="button"
                                className="camera-icon-btn"
                                onClick={() => handleSwitchMode("upload")}
                                title="Tutup kamera"
                                aria-label="Tutup kamera"
                              >
                                <X size={16} />
                              </button>
                            </div>
                          </div>
                          <div className="camera-controls">
                            <button
                              type="button"
                              className="shutter-button"
                              onClick={capturePhoto}
                            >
                              <Camera size={17} /> Ambil foto daun
                            </button>
                          </div>
                        </>
                      ) : (
                        <div className="camera-placeholder">
                          <span className="upload-icon"><Camera size={21} /></span>
                          <b>{cameraStarting ? "Membuka kamera..." : "Kamera belum aktif"}</b>
                          <small>Arahkan kamera ke satu helai daun cabai memenuhi bingkai, cahaya cukup, dan tidak blur</small>
                          {!cameraStarting && (
                            <div className="camera-placeholder-actions">
                              <button
                                type="button"
                                className="camera-start-btn"
                                onClick={() => startCamera(facingMode)}
                              >
                                <Camera size={15} /> Nyalakan kamera
                              </button>
                              <button
                                type="button"
                                className="camera-fallback-btn"
                                onClick={() => mobileCaptureRef.current?.click()}
                              >
                                Kamera perangkat
                              </button>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  ) : (
                    <label
                      className={`upload-zone ${dragging ? "dragging" : ""}`}
                      htmlFor="leaf-image"
                      onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                      onDragLeave={() => setDragging(false)}
                      onDrop={(event) => {
                        event.preventDefault();
                        setDragging(false);
                        selectFile(event.dataTransfer.files?.[0], false);
                      }}
                    >
                      <span className="upload-icon"><Upload size={21} /></span>
                      <b>Pilih foto daun cabai</b>
                      <small>Satu daun memenuhi bingkai • cahaya cukup • fokus tajam tidak blur</small>
                      <div className="upload-quick-actions">
                        <span className="upload-cta-chip"><Upload size={13} /> Pilih file</span>
                        <button
                          type="button"
                          className="camera-cta-chip"
                          onClick={(event) => {
                            event.preventDefault();
                            event.stopPropagation();
                            handleSwitchMode("camera");
                          }}
                        >
                          <Camera size={13} /> Buka kamera
                        </button>
                      </div>
                      <em>JPG, PNG, atau WebP • maks. 10 MB</em>
                    </label>
                  )}

                  {error && <div className="error-message"><CircleAlert size={16} />{error}</div>}
                  <button className="analyze-button" type="submit" disabled={!file || loading || !modelReady}>
                    {loading ? "Menganalisis 4 variasi TTA..." : "Deteksi kondisi daun"} <Leaf size={17} />
                  </button>
                </form>

                {result && (
                  <section
                    className={`result-panel ${result.isRejected ? "is-rejected" : ""}`}
                    aria-live="polite"
                  >
                    <div className="result-topline">
                      <span className={`result-indicator ${indicatorVariant}`}>
                        {result.isRejected ? (
                          <ShieldAlert size={18} />
                        ) : indicatorVariant === "clear" ? (
                          <Check size={17} />
                        ) : (
                          <CircleAlert size={17} />
                        )}
                      </span>
                      <div className="result-headline-wrap">
                        <span className={`result-kicker ${result.isRejected ? "rejected" : ""}`}>
                          {result.isRejected
                            ? "FOTO DITOLAK • TIDAK DAPAT DIDIAGNOSIS"
                            : `DIAGNOSIS DITERIMA • ${result.rawLabel}`}
                        </span>
                        <h3>
                          {result.isRejected
                            ? "Foto bukan daun cabai atau kurang jelas, coba foto lagi"
                            : result.label}
                        </h3>
                      </div>
                      <div className="result-score-box">
                        <span className="result-score-caption">Confidence</span>
                        <span className={`result-score ${indicatorVariant}`}>
                          {result.probability.toFixed(2)}%
                        </span>
                      </div>
                    </div>

                    {result.isRejected && (
                      <div className="rejection-alert" role="alert">
                        <CircleAlert size={16} />
                        <div>
                          <b>Mengapa foto ini ditolak?</b>
                          <ul>
                            {result.rejectionReasons.length > 0 ? (
                              result.rejectionReasons.map((reason) => (
                                <li key={reason}>{reason}</li>
                              ))
                            ) : (
                              <li>
                                Foto tidak memenuhi syarat verifikasi model (bukan daun cabai, confidence &lt; {result.confidenceThreshold}%, atau kesepakatan TTA &lt; {result.ttaMinAgreement}/{result.ttaTotal}).
                              </li>
                            )}
                          </ul>
                          <p>
                            Sistem sengaja menahan diagnosis agar tidak salah menebak penyakit. Silakan ambil ulang foto dengan <b>satu helai daun cabai memenuhi kotak 1:1</b>, <b>cahaya cukup terang</b>, dan <b>tidak blur</b>, atau sesuaikan posisi <i>crop</i> tepat ke permukaan daun.
                          </p>
                        </div>
                      </div>
                    )}

                    <div className="result-meta-grid">
                      <div className="result-meta-item">
                        <span className="meta-label">Confidence Top-1</span>
                        <b className={result.belowThreshold ? "text-warn" : ""}>
                          {result.probability.toFixed(2)}%
                        </b>
                        <small>Ambang minimum ≥ {result.confidenceThreshold}%</small>
                      </div>

                      <div className="result-meta-item">
                        <span className="meta-label">
                          <Layers size={11} /> Kesepakatan TTA
                        </span>
                        <b className={result.lowTtaAgreement ? "text-warn" : ""}>
                          {result.ttaSepakat} variasi
                        </b>
                        <small>Syarat minimal {result.ttaMinAgreement}/{result.ttaTotal} variasi sepakat</small>
                      </div>

                      {result.secondCandidate && (
                        <div className="result-meta-item">
                          <span className="meta-label">Kandidat Kelas Kedua</span>
                          <b>
                            {result.secondCandidate.label} ({result.secondCandidate.probability.toFixed(2)}%)
                          </b>
                          <small>
                            {result.topTwoMargin !== null
                              ? `Selisih ${result.topTwoMargin.toFixed(2)} poin dari urutan ke-1`
                              : "Pembanding keraguan model"}
                          </small>
                        </div>
                      )}
                    </div>

                    <div className="result-bars-section">
                      <div className="result-bars-caption">
                        {result.isRejected
                          ? "Rincian skor mentah 7 kelas (bukan hasil diagnosis karena foto ditolak)"
                          : "Distribusi probabilitas rata-rata 7 kelas (TTA 4 variasi: asli, flip H, flip V, zoom 90%)"}
                      </div>
                      <div className="result-bars">
                        {result.ranked.map((item, idx) => {
                          const isWarnBar =
                            result.isRejected ||
                            item.raw_label === (result.rejectClass || "Non_Leaf");
                          return (
                            <div
                              className={`result-bar ${idx === 1 ? "second-rank" : ""}`}
                              key={item.raw_label || item.label}
                            >
                              <span title={item.raw_label}>
                                {item.label}
                                {idx === 1 ? " (ke-2)" : ""}
                              </span>
                              <div>
                                <i
                                  style={{
                                    width: `${item.probability}%`,
                                    ...(isWarnBar && idx === 0
                                      ? { background: "linear-gradient(90deg, #dc6843, #b5472a)" }
                                      : idx === 1
                                        ? { background: "#8aa393" }
                                        : {}),
                                  }}
                                />
                              </div>
                              <b>{item.probability.toFixed(1)}%</b>
                            </div>
                          );
                        })}
                      </div>
                    </div>

                    {!result.isRejected && result.treatment && (
                      <div className={`treatment-card ${result.treatment.is_diseased ? "diseased" : "healthy"}`}>
                        <div className="treatment-header">
                          <span className="treatment-icon">
                            {result.treatment.is_diseased ? <Stethoscope size={17} /> : <ShieldCheck size={17} />}
                          </span>
                          <div>
                            <span className="treatment-kicker">
                              {result.treatment.is_diseased ? "REKOMENDASI PENGOBATAN & PENANGANAN" : "PEMELIHARAAN TANAMAN"}
                            </span>
                            <h4>{result.treatment.title}</h4>
                          </div>
                        </div>

                        <p className="treatment-summary">
                          <b>Penyebab &amp; gejala:</b> {result.treatment.cause}. {result.treatment.symptoms}
                        </p>

                        {result.treatment.active_ingredients && (
                          <div className="active-ingredient-box">
                            <FlaskConical size={15} />
                            <div>
                              <span>Bahan aktif / nutrisi anjuran</span>
                              <b>{result.treatment.active_ingredients}</b>
                            </div>
                          </div>
                        )}

                        <div className="treatment-steps">
                          {result.treatment.steps.map((step, idx) => (
                            <div className="treatment-step" key={step.title}>
                              <span className="step-badge">{String(idx + 1).padStart(2, "0")}</span>
                              <div>
                                <b>{step.title}</b>
                                <p>{step.detail}</p>
                              </div>
                            </div>
                          ))}
                        </div>

                        {result.treatment.prevention && (
                          <div className="treatment-prevention">
                            <b>Pencegahan lanjutan:</b> {result.treatment.prevention}
                          </div>
                        )}

                        {result.treatment.references?.length > 0 && (
                          <div className="treatment-references">
                            <div className="references-heading">
                              <BookOpen size={13} />
                              <span>Sumber Literatur (Jurnal &amp; E-Book)</span>
                            </div>
                            <ul className="references-list">
                              {result.treatment.references.map((ref) => (
                                <li key={ref.citation} className="reference-item">
                                  <span
                                    className={`ref-badge ${ref.type === "Jurnal" ? "journal" : "ebook"}`}
                                  >
                                    {ref.type}
                                  </span>
                                  <div className="reference-body">
                                    <span>{ref.citation}</span>
                                    {ref.url && (
                                      <a
                                        href={ref.url}
                                        target="_blank"
                                        rel="noopener noreferrer"
                                        className="reference-link"
                                      >
                                        {ref.label || "Buka sumber"} <ExternalLink size={11} />
                                      </a>
                                    )}
                                  </div>
                                </li>
                              ))}
                            </ul>
                          </div>
                        )}
                      </div>
                    )}

                    <p className="disclaimer">
                      <b>Catatan penting:</b> Hasil deteksi ini bukan diagnosis ahli maupun pengganti uji laboratorium fitopatologi. Pastikan kesesuaian gejala di kebun dan konsultasikan dengan penyuluh pertanian sebelum aplikasi pestisida.
                    </p>
                  </section>
                )}
              </div>

              <aside className="guide-card">
                <div className="guide-header"><span className="guide-icon"><ShieldCheck size={18} /></span><h2>Petunjuk memotret daun</h2></div>
                <div className="photo-tip">
                  <span>01</span>
                  <div>
                    <b>Satu daun memenuhi bingkai</b>
                    <p>Posisikan satu helai daun cabai memenuhi kotak persegi (1:1); buang latar belakang tanah, pot, atau daun lain yang bertumpuk.</p>
                  </div>
                </div>
                <div className="photo-tip">
                  <span>02</span>
                  <div>
                    <b>Cahaya cukup &amp; merata</b>
                    <p>Ambil foto pada pencahayaan terang alami; hindari bayangan gelap tebal maupun pantulan silau berlebih.</p>
                  </div>
                </div>
                <div className="photo-tip">
                  <span>03</span>
                  <div>
                    <b>Fokus tajam, tidak blur</b>
                    <p>Pegang kamera dengan stabil hingga bercak, warna klorosis, atau tulang daun terlihat tajam dan tidak kabur.</p>
                  </div>
                </div>
                <div className="guide-caution">
                  <CircleAlert size={16} />
                  <p>
                    <b>Bukan diagnosis ahli:</b> Hasil prediksi model ({modelName}) merupakan alat bantu pengamatan awal di lapangan, bukan diagnosis ahli perlindungan tanaman. Foto otomatis ditolak bila bukan daun cabai, confidence &lt; {defaultThreshold}%, atau kesepakatan TTA &lt; {ttaMinAgreement}/{ttaVariants.length}.
                  </p>
                </div>
              </aside>
            </section>

            {history.length > 0 && (
              <section className="history-section">
                <div className="history-heading">
                  <div><h2>Riwayat deteksi</h2><p>{history.length} gambar dalam sesi ini</p></div>
                  <button type="button" className="download-button" onClick={() => downloadCsv(history)}>
                    <ArrowDownToLine size={16} /> Unduh CSV
                  </button>
                </div>
                <div className="history-list">
                  {history.map((item, index) => (
                    <article className="history-row" key={item.id || `${item.timestamp}-${index}`}>
                      {item.preview ? <img className="history-thumb" src={item.preview} alt="" /> : <span className="history-mark" />}
                      <div className="history-comment">
                        <p>{item.filename}</p>
                        <span><Clock3 size={12} /> {item.timestamp} • TTA {item.ttaSepakat}</span>
                      </div>
                      <div className="history-prediction">
                        <b className={item.isRejected ? "history-rejected-badge" : ""}>
                          {item.isRejected ? "Ditolak (Foto kurang jelas / bukan daun)" : item.label}
                        </b>
                        <span>
                          Confidence {item.probability.toFixed(2)}%
                          {item.secondCandidate ? ` • Ke-2: ${item.secondCandidate.label} (${item.secondCandidate.probability.toFixed(1)}%)` : ""}
                        </span>
                      </div>
                      <button
                        type="button"
                        className="history-delete-btn"
                        onClick={() => removeHistoryItem(item.id)}
                        aria-label={`Hapus ${item.filename} dari riwayat`}
                        title="Hapus riwayat ini"
                      >
                        <Trash2 size={14} />
                      </button>
                    </article>
                  ))}
                </div>
              </section>
            )}
          </>
        ) : (
          <ModelEvaluation
            modelName={modelName}
            metrics={modelMetrics}
            classes={classNames}
            confidenceThreshold={defaultThreshold}
            ttaMinAgreement={ttaMinAgreement}
            ttaTotal={ttaVariants.length}
            decisionRule={decisionRule}
          />
        )}

        <footer className="footer">
          <span>cabai<span className="brand-accent">sehat</span> <span className="footer-divider">/</span> Deteksi daun berbantuan ML ({modelName})</span>
          <span className="footer-note">Alat bantu pengamatan awal — bukan diagnosis ahli.</span>
        </footer>
      </main>
    </div>
  );
}

export default App;
