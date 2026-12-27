"use client";

import { useEffect, useRef, useState } from "react";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

function formatBytes(bytes) {
  if (!bytes) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function UploadZone({ id, tag, title, hint, file, previewUrl, onSelect, onClear }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  function handleDrop(e) {
    e.preventDefault();
    setDragging(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) onSelect(dropped);
  }

  return (
    <div
      className={`dropzone${dragging ? " drag-active" : ""}`}
      onClick={() => inputRef.current?.click()}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
      }}
    >
      <input
        ref={inputRef}
        id={id}
        type="file"
        accept="image/*"
        className="hidden-input"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) onSelect(f);
          e.target.value = "";
        }}
      />

      <div className="dropzone-header">
        <span className="dropzone-title">{title}</span>
        <span className="view-tag">{tag}</span>
      </div>

      {previewUrl ? (
        <div className="preview-wrap">
          <img src={previewUrl} alt={`${title} preview`} className="preview-img" />
        </div>
      ) : (
        <div className="dropzone-empty">
          <div className="dropzone-icon">+</div>
          <div>Drop radiograph here or click to browse</div>
          <div className="dropzone-hint">{hint}</div>
        </div>
      )}

      {file && (
        <div className="file-meta" onClick={(e) => e.stopPropagation()}>
          <span className="file-name" title={file.name}>
            {file.name} ({formatBytes(file.size)})
          </span>
          <button type="button" className="clear-btn" onClick={onClear}>
            Remove
          </button>
        </div>
      )}
    </div>
  );
}

export default function HomePage() {
  const [apFile, setApFile] = useState(null);
  const [latFile, setLatFile] = useState(null);
  const [apPreview, setApPreview] = useState("");
  const [latPreview, setLatPreview] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    if (!apFile) {
      setApPreview("");
      return;
    }
    const url = URL.createObjectURL(apFile);
    setApPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [apFile]);

  useEffect(() => {
    if (!latFile) {
      setLatPreview("");
      return;
    }
    const url = URL.createObjectURL(latFile);
    setLatPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [latFile]);

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setResult(null);
    if (!apFile || !latFile) {
      setError("Please upload both a frontal (AP) and a lateral X-ray image.");
      return;
    }

    const form = new FormData();
    form.append("ap_image", apFile);
    form.append("lat_image", latFile);

    setLoading(true);
    try {
      const res = await fetch(`${API_URL}/predict`, { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Prediction failed.");
      }
      setResult(data);
    } catch (err) {
      setError(err.message || "Could not reach the FastAPI backend at 127.0.0.1:8000.");
    } finally {
      setLoading(false);
    }
  }

  function handleReset() {
    setApFile(null);
    setLatFile(null);
    setResult(null);
    setError("");
  }

  function renderBadge(state) {
    if (state === "needs_review") {
      return <span className="badge badge-review">Needs Review</span>;
    }
    if (state === "elevated_risk") {
      return <span className="badge badge-high">Above Threshold (&ge;0.95 sens)</span>;
    }
    return <span className="badge badge-low">Below Threshold</span>;
  }

  const scorePct = result ? Math.max(0, Math.min(100, result.calibrated_score * 100)) : 0;
  const bandLowPct = result ? Math.max(0, Math.min(100, result.review_band[0] * 100)) : 0;
  const bandHighPct = result ? Math.max(0, Math.min(100, result.review_band[1] * 100)) : 0;

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <span className="brand-dot" />
            <span>Pediatric Wrist Fracture · Two-View Prototype</span>
          </div>
          <div className="disclaimer-pill">Research use only, not for diagnosis</div>
        </div>
      </header>

      <main className="container">
        <section className="hero">
          <span className="eyebrow">GRAZPEDWRI-DX · DenseNet121 · Frozen Phase 6 Calibration</span>
          <h1>Two-View Pediatric Wrist X-Ray Analysis</h1>
          <p className="subtitle">
            Upload a frontal (AP) and a lateral wrist radiograph to compute a temperature-calibrated
            study score (<code>B_mean</code>), triage status with a frozen &ldquo;needs review&rdquo; band,
            and Grad-CAM attention overlays for both views.
          </p>
        </section>

        <form onSubmit={handleSubmit} className="card">
          <div className="grid-2">
            <UploadZone
              id="ap-input"
              tag="AP"
              title="Frontal (AP) View"
              hint="16-bit or 8-bit PNG / grayscale radiograph"
              file={apFile}
              previewUrl={apPreview}
              onSelect={(f) => {
                setApFile(f);
                setError("");
              }}
              onClear={() => setApFile(null)}
            />
            <UploadZone
              id="lat-input"
              tag="LAT"
              title="Lateral View"
              hint="16-bit or 8-bit PNG / grayscale radiograph"
              file={latFile}
              previewUrl={latPreview}
              onSelect={(f) => {
                setLatFile(f);
                setError("");
              }}
              onClear={() => setLatFile(null)}
            />
          </div>

          <div className="actions-row">
            <span className="privacy-note">
              Processed strictly in memory · Uploads are never saved to disk
            </span>
            <div className="btn-group">
              {(apFile || latFile || result) && (
                <button type="button" className="ghost" onClick={handleReset} disabled={loading}>
                  Reset
                </button>
              )}
              <button className="primary" type="submit" disabled={loading || !apFile || !latFile}>
                {loading ? (
                  <>
                    <span className="spinner" />
                    Analyzing...
                  </>
                ) : (
                  "Run Inference & Grad-CAM"
                )}
              </button>
            </div>
          </div>

          {error && <div className="error-box">{error}</div>}
        </form>

        {result && (
          <section className="results card">
            <div className="score-header">
              <div>
                <div className="score-label">Calibrated Study Score (B_mean)</div>
                <div className="score-big">{scorePct.toFixed(1)}%</div>
              </div>
              {renderBadge(result.state)}
            </div>

            <div className="gauge-block">
              <div className="gauge-track">
                <div
                  className="gauge-band"
                  style={{
                    left: `${bandLowPct}%`,
                    width: `${Math.max(1.2, bandHighPct - bandLowPct)}%`,
                  }}
                  title={`Needs-review band: [${result.review_band[0]}, ${result.review_band[1]}]`}
                />
                <div
                  className="gauge-marker"
                  style={{ left: `${scorePct}%` }}
                  title={`Score: ${scorePct.toFixed(1)}%`}
                />
              </div>
              <div className="gauge-ticks">
                <span>0%</span>
                <span>25%</span>
                <span>50%</span>
                <span>75%</span>
                <span>100%</span>
              </div>
              <div className="gauge-legend">
                White marker = calibrated study score · Shaded amber band = frozen{" "}
                <strong>needs-review</strong> zone ({bandLowPct.toFixed(1)}%–{bandHighPct.toFixed(1)}%)
              </div>
            </div>

            <div className="stats-grid">
              <div className="stat-tile">
                <div className="stat-label">AP Raw Score</div>
                <div className="stat-value">{(result.ap_raw_score * 100).toFixed(1)}%</div>
              </div>
              <div className="stat-tile">
                <div className="stat-label">Lateral Raw Score</div>
                <div className="stat-value">{(result.lat_raw_score * 100).toFixed(1)}%</div>
              </div>
              <div className="stat-tile">
                <div className="stat-label">Temperature (T)</div>
                <div className="stat-value">{result.temperature.toFixed(3)}</div>
              </div>
              <div className="stat-tile">
                <div className="stat-label">Threshold (&ge;0.95 sens)</div>
                <div className="stat-value">{(result.threshold_sens95 * 100).toFixed(1)}%</div>
              </div>
            </div>

            <div className="grid-2">
              <div className="heatmap-card">
                <div className="heatmap-head">
                  <h3 className="heatmap-title">Frontal (AP) Grad-CAM</h3>
                  <span className="view-tag">raw {result.ap_raw_score.toFixed(3)}</span>
                </div>
                <img
                  className="heatmap-img"
                  src={result.ap_heatmap_png}
                  alt="AP Grad-CAM heatmap overlay"
                />
              </div>

              <div className="heatmap-card">
                <div className="heatmap-head">
                  <h3 className="heatmap-title">Lateral Grad-CAM</h3>
                  <span className="view-tag">raw {result.lat_raw_score.toFixed(3)}</span>
                </div>
                <img
                  className="heatmap-img"
                  src={result.lat_heatmap_png}
                  alt="Lateral Grad-CAM heatmap overlay"
                />
              </div>
            </div>

            <p className="cam-note">
              Grad-CAM highlights regions that most influenced each view&rsquo;s logit (warm colors =
              stronger influence). It is a visual inspection aid, not a fracture segmentation mask.
            </p>

            <div className="footer-disclaimer">{result.disclaimer}</div>
          </section>
        )}

        <section className="card info-card">
          <h2>Why This Demo Uses B_mean</h2>
          <p>
            On the locked GRAZPEDWRI-DX test set (696 first-visit studies, 636 patients), learned
            two-view fusion (<code>Model C</code>, AUROC 0.9757) showed no statistically supported
            improvement over either the lateral view alone (<code>A_lat</code>, 0.9759) or a simple
            average of both views (<code>B_mean</code>, 0.9783, Brier 0.0431). Both two-view
            approaches clearly outperformed AP alone (<code>A_ap</code>, 0.9528).
          </p>
        </section>
      </main>
    </>
  );
}
