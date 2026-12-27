"use client";

import { useState } from "react";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export default function HomePage() {
  const [apFile, setApFile] = useState(null);
  const [latFile, setLatFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setResult(null);
    if (!apFile || !latFile) {
      setError("Please select both an AP and a lateral X-ray image.");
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
      setError(err.message || "Could not reach backend server.");
    } finally {
      setLoading(false);
    }
  }

  function renderBadge(state) {
    if (state === "needs_review") return <span className="badge badge-review">Needs Review</span>;
    if (state === "elevated_risk") return <span className="badge badge-high">Above Threshold (≥0.95 sens)</span>;
    return <span className="badge badge-low">Below Threshold</span>;
  }

  return (
    <main className="container">
      <div className="banner">Research use only, not for diagnosis</div>

      <h1>Two-View Pediatric Wrist X-Ray Demo</h1>
      <p className="subtitle">
        Upload a frontal (AP) and a lateral radiograph. Images are processed in memory and never stored.
      </p>

      <form onSubmit={handleSubmit} className="card">
        <div className="grid-2">
          <div>
            <label className="upload-label" htmlFor="ap-input">Frontal (AP) View</label>
            <input
              id="ap-input"
              type="file"
              accept="image/*"
              onChange={(e) => setApFile(e.target.files?.[0] || null)}
            />
          </div>
          <div>
            <label className="upload-label" htmlFor="lat-input">Lateral View</label>
            <input
              id="lat-input"
              type="file"
              accept="image/*"
              onChange={(e) => setLatFile(e.target.files?.[0] || null)}
            />
          </div>
        </div>

        <button className="primary" type="submit" disabled={loading || !apFile || !latFile}>
          {loading ? "Analyzing..." : "Run Inference & Grad-CAM"}
        </button>

        {error && <div className="error">{error}</div>}
      </form>

      {result && (
        <section className="results card">
          <div className="score-row">
            <div>
              <div className="meta">Calibrated Study Score</div>
              <div className="score-big">{(result.calibrated_score * 100).toFixed(1)}%</div>
            </div>
            {renderBadge(result.state)}
          </div>

          <p className="meta">
            {result.model_used} · AP raw: {result.ap_raw_score} · LAT raw: {result.lat_raw_score} ·
            T={result.temperature} · Threshold={result.threshold_sens95} ·
            Needs-review band: [{result.review_band[0]}, {result.review_band[1]}]
          </p>

          <div className="grid-2" style={{ marginTop: 16 }}>
            <div>
              <h3>AP Grad-CAM Overlay</h3>
              <img className="heatmap-img" src={result.ap_heatmap_png} alt="AP Grad-CAM heatmap" />
            </div>
            <div>
              <h3>Lateral Grad-CAM Overlay</h3>
              <img className="heatmap-img" src={result.lat_heatmap_png} alt="Lateral Grad-CAM heatmap" />
            </div>
          </div>

          <div className="banner" style={{ marginTop: 20, marginBottom: 0 }}>
            {result.disclaimer}
          </div>
        </section>
      )}
    </main>
  );
}
