import React, { useState, useRef, useCallback } from "react";
import axios from "axios";
import "./App.css";

const API = "http://127.0.0.1:8000";

// ─── helpers ───────────────────────────────────────
const scoreColor = (s) =>
  s >= 70 ? "#10b981" : s >= 40 ? "#f59e0b" : "#ef4444";

const urlTypeClass = (type) => {
  const map = { github: "badge-github", linkedin: "badge-linkedin", portfolio: "badge-portfolio" };
  return map[type] || "badge-other";
};

const urlTypeIcon = (type) => {
  const map = { github: "🐙", linkedin: "🔵", portfolio: "🌐" };
  return map[type] || "🔗";
};

const rankClass = (rank) => {
  if (rank === 1) return "rank-1";
  if (rank === 2) return "rank-2";
  if (rank === 3) return "rank-3";
  return "rank-n";
};

// ─── CandidateCard ─────────────────────────────────
function CandidateCard({ candidate, defaultOpen }) {
  const [open, setOpen] = useState(defaultOpen || false);
  const c = candidate;
  const color = scoreColor(c.score);

  return (
    <div className={`candidate-card ${c.verdict === "ACCEPT" ? "accepted" : "rejected"}`}>
      {/* Header (always visible) */}
      <div className="cand-header" onClick={() => setOpen((o) => !o)}>
        <div className={`rank-badge ${rankClass(c.rank)}`}>#{c.rank}</div>

        <div className="cand-info">
          <div className="cand-name">{c.file_name}</div>
          <div className="cand-sub">
            {c.experience_level && c.experience_level !== "unknown" && (
              <span className="exp-badge" style={{ marginRight: 6 }}>{c.experience_level}</span>
            )}
            {c.matched_skills.length} / {c.matched_skills.length + c.missing_skills.length} skills matched
          </div>
        </div>

        <div className="cand-score-block">
          <span className="score-num" style={{ color }}>{c.score}%</span>
          <span className="score-label">score</span>
        </div>

        <span className={`verdict-chip ${c.verdict === "ACCEPT" ? "chip-accept" : "chip-reject"}`}>
          {c.verdict}
        </span>

        <span className={`expand-icon ${open ? "open" : ""}`}>⌄</span>
      </div>

      {/* Progress bar */}
      <div className="score-bar-wrap">
        <div className="score-bar-track">
          <div className="score-bar-fill" style={{ width: `${c.score}%`, background: color }} />
        </div>
      </div>

      {/* Expanded body */}
      {open && (
        <div className="cand-body">

          {/* Justification */}
          <div className="sub-section">
            <div className="sub-title">📋 Verdict Reasoning</div>
            <div className="justification-box">{c.justification}</div>
          </div>

          {/* Skills grid */}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
            <div className="sub-section">
              <div className="sub-title">✅ Matched Skills</div>
              <div className="tag-set">
                {c.matched_skills.length > 0
                  ? c.matched_skills.map((s, i) => <span key={i} className="tag tag-green">{s}</span>)
                  : <span className="no-items">None matched</span>}
              </div>
            </div>
            <div className="sub-section">
              <div className="sub-title">❌ Missing Skills</div>
              <div className="tag-set">
                {c.missing_skills.length > 0
                  ? c.missing_skills.map((s, i) => <span key={i} className="tag tag-red">{s}</span>)
                  : <span className="no-items">None missing 🎉</span>}
              </div>
            </div>
          </div>

          {/* Improvement Suggestions */}
          {c.improvement_suggestions?.length > 0 && (
            <div className="sub-section">
              <div className="sub-title">💡 Improvement Suggestions</div>
              <div className="suggestions-list">
                {c.improvement_suggestions.map((s, i) => (
                  <div key={i} className="suggestion-item">{s}</div>
                ))}
              </div>
            </div>
          )}

          {/* AI Analysis */}
          {c.ai_analysis && (
            <div className="sub-section">
              <div className="sub-title">🤖 AI Analysis</div>
              <div className="ai-box">{c.ai_analysis}</div>
            </div>
          )}

          {/* Bonus breakdown */}
          {c.bonus_breakdown?.length > 0 && (
            <div className="sub-section">
              <div className="sub-title">⭐ Profile Bonus</div>
              <div className="bonus-pills">
                {c.bonus_breakdown.map((line, i) => (
                  <span key={i} className={`bonus-pill ${line.startsWith("+") ? "bonus-pos" : "bonus-neg"}`}>
                    {line}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* URLs */}
          {c.urls?.length > 0 && (
            <div className="sub-section">
              <div className="sub-title">🔗 Detected Links</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {c.urls.map((u, i) => (
                  <div key={i} className="url-row">
                    <span>{urlTypeIcon(u.type)}</span>
                    <a href={u.url} target="_blank" rel="noopener noreferrer" className="url-link">
                      {u.url.length > 55 ? u.url.slice(0, 52) + "…" : u.url}
                    </a>
                    <span className={`url-type-badge ${urlTypeClass(u.type)}`}>{u.type}</span>
                    <span>{u.valid ? "✅" : "❌"}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Certificates */}
          {c.certificates?.length > 0 && (
            <div className="sub-section">
              <div className="sub-title">🏅 Certifications</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {c.certificates.map((cert, i) => (
                  <div key={i} className="cert-row">
                    <span>🏅</span>
                    <div>
                      <div className="cert-name-text">{cert.name}</div>
                      <div className="cert-issuer-text">{cert.issuer}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

        </div>
      )}
    </div>
  );
}


// ─── Main App ──────────────────────────────────────
export default function App() {
  const [files, setFiles] = useState([]);
  const [jd, setJd] = useState("");
  const [skillInput, setSkillInput] = useState("");
  const [skills, setSkills] = useState([]);
  const [dragOver, setDragOver] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null); // { candidates, summary }
  const [error, setError] = useState("");

  const fileInputRef = useRef(null);

  // ── Drag & Drop ──
  const handleDragOver = useCallback((e) => {
    e.preventDefault(); e.stopPropagation(); setDragOver(true);
  }, []);
  const handleDragLeave = useCallback((e) => {
    e.preventDefault(); e.stopPropagation(); setDragOver(false);
  }, []);
  const handleDrop = useCallback((e) => {
    e.preventDefault(); e.stopPropagation(); setDragOver(false);
    const dropped = Array.from(e.dataTransfer.files).filter(f => f.type === "application/pdf");
    if (dropped.length === 0) { alert("Please drop PDF files only."); return; }
    setFiles((prev) => {
      const names = new Set(prev.map(f => f.name));
      return [...prev, ...dropped.filter(f => !names.has(f.name))];
    });
  }, []);
  const handleFileChange = (e) => {
    const selected = Array.from(e.target.files).filter(f => f.type === "application/pdf");
    setFiles((prev) => {
      const names = new Set(prev.map(f => f.name));
      return [...prev, ...selected.filter(f => !names.has(f.name))];
    });
    e.target.value = "";
  };
  const removeFile = (name) => setFiles(f => f.filter(x => x.name !== name));

  // ── Skills ──
  const addSkill = () => {
    const t = skillInput.trim().toLowerCase();
    if (t && !skills.includes(t)) setSkills(s => [...s, t]);
    setSkillInput("");
  };
  const handleSkillKey = (e) => {
    if (e.key === "Enter" || e.key === ",") { e.preventDefault(); addSkill(); }
  };
  const removeSkill = (s) => setSkills(arr => arr.filter(x => x !== s));

  // ── Submit ──
  const handleAnalyze = async () => {
    if (files.length === 0) { setError("Upload at least one PDF resume."); return; }
    if (skills.length === 0) { setError("Add at least one required skill."); return; }
    if (!jd.trim()) { setError("Paste a job description."); return; }

    setError("");
    setLoading(true);
    setResult(null);

    try {
      // Step 1: upload all resumes in parallel
      const uploadPromises = files.map(async (file) => {
        const fd = new FormData();
        fd.append("file", file);
        const res = await axios.post(`${API}/upload_resume`, fd);
        return { file_name: file.name, resume_text: res.data.resume_text };
      });
      const resumes = await Promise.all(uploadPromises);

      // Step 2: bulk analyze
      const res = await axios.post(`${API}/analyze_bulk`, {
        resumes,
        job_description: jd,
        custom_skills: skills,
      });
      setResult(res.data);
    } catch (err) {
      setError("Analysis failed: " + (err.response?.data?.detail || err.message));
    } finally {
      setLoading(false);
    }
  };

  const summary = result?.summary;
  const candidates = result?.candidates || [];

  return (
    <div className="app-shell">
      {/* Header */}
      <header className="site-header">
        <div className="header-left">
          <div className="header-eyebrow">
            <span className="eyebrow-dot" />
            AI-powered · bias-reduced screening
          </div>
          <h1>Fair <em>Resume</em> Screening</h1>
        </div>
        <div className="header-right">
          <span className="fairness-pill">⚖ Bias-Free Evaluation</span>
        </div>
      </header>

      <div className="main-layout">
        {/* ─── Left Panel: Config ─── */}
        <aside>
          <div className="panel">
            <div className="panel-header">
              <div className="panel-icon">📄</div>
              <span className="panel-title">Configuration</span>
            </div>
            <div className="panel-body">

              {/* File Upload */}
              <div className="field-group">
                <label className="field-label">📄 Resumes (PDF)</label>
                <div
                  className={`drop-zone ${files.length > 0 ? "has-files" : ""} ${dragOver ? "drag-over" : ""}`}
                  onDragOver={handleDragOver}
                  onDragLeave={handleDragLeave}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                >
                  <input
                    type="file"
                    accept=".pdf"
                    multiple
                    ref={fileInputRef}
                    onChange={handleFileChange}
                    style={{ display: "none" }}
                  />
                  <div className="drop-icon">{files.length > 0 ? "✅" : "⬇️"}</div>
                  <div className="drop-main">
                    <strong>Click to upload</strong> or drag & drop
                  </div>
                  <div className="drop-sub">PDF only · multiple files supported</div>
                </div>

                {files.length > 0 && (
                  <div className="file-list">
                    {files.map((f) => (
                      <div key={f.name} className="file-chip">
                        <span>📄</span>
                        <span className="file-chip-name">{f.name}</span>
                        <button className="file-chip-remove" onClick={(e) => { e.stopPropagation(); removeFile(f.name); }}>×</button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Required Skills */}
              <div className="field-group">
                <label className="field-label">⊙ Required Skills</label>
                <div className="skills-box" onClick={() => document.getElementById("skill-input").focus()}>
                  {skills.map((s, i) => (
                    <span key={i} className="skill-pill">
                      {s}
                      <button className="pill-x" onClick={() => removeSkill(s)}>×</button>
                    </span>
                  ))}
                  <input
                    id="skill-input"
                    className="skill-bare-input"
                    placeholder={skills.length === 0 ? "Type a skill, press Enter…" : "Add more…"}
                    value={skillInput}
                    onChange={(e) => setSkillInput(e.target.value)}
                    onKeyDown={handleSkillKey}
                    onBlur={addSkill}
                  />
                </div>
              </div>

              {/* Job Description */}
              <div className="field-group">
                <label className="field-label">📋 Job Description</label>
                <textarea
                  placeholder="Paste the full job description here…"
                  value={jd}
                  onChange={(e) => setJd(e.target.value)}
                />
              </div>

              {error && (
                <div style={{ fontSize: 12, color: "var(--red)", background: "var(--red-dim)", border: "1px solid var(--red-border)", padding: "8px 12px", borderRadius: 6 }}>
                  ⚠ {error}
                </div>
              )}

              <button className="analyze-btn" onClick={handleAnalyze} disabled={loading}>
                {loading
                  ? <span className="loading-inner"><span className="spinner" /> Analyzing {files.length} resume{files.length !== 1 ? "s" : ""}…</span>
                  : `→  Rank ${files.length || ""} Candidate${files.length !== 1 ? "s" : ""}`}
              </button>

            </div>
          </div>

          {/* Fairness note */}
          <div style={{ marginTop: 12, padding: "12px 14px", background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 11, color: "var(--text3)", lineHeight: 1.6 }}>
            🛡 <strong style={{ color: "var(--text2)" }}>Bias-Free Guarantee:</strong> Names, emails, phone numbers, gender pronouns, and addresses are automatically removed before AI evaluation. Scoring is based purely on skills, experience, and project relevance.
          </div>
        </aside>

        {/* ─── Right Panel: Results ─── */}
        <main className="results-panel">
          {!result && !loading && (
            <div className="panel">
              <div className="empty-state">
                <div className="empty-icon">⚖️</div>
                <div className="empty-title">Ready to screen candidates</div>
                <div className="empty-sub">Upload resumes, add required skills, paste a job description — then hit Analyze.</div>
              </div>
            </div>
          )}

          {loading && (
            <div className="panel">
              <div className="empty-state">
                <div className="empty-icon">🔍</div>
                <div className="empty-title">Analyzing {files.length} resume{files.length !== 1 ? "s" : ""}…</div>
                <div className="empty-sub">Removing bias · scoring skills · ranking candidates</div>
              </div>
            </div>
          )}

          {result && (
            <>
              {/* Summary bar */}
              {summary && (
                <div className="summary-bar">
                  <div className="summary-stat">
                    <span className="stat-val">{summary.total}</span>
                    <span className="stat-label">Candidates</span>
                  </div>
                  <div className="summary-divider" />
                  <div className="summary-stat">
                    <span className="stat-val" style={{ color: "var(--green)" }}>{summary.accepted}</span>
                    <span className="stat-label">Accepted</span>
                  </div>
                  <div className="summary-divider" />
                  <div className="summary-stat">
                    <span className="stat-val" style={{ color: "var(--red)" }}>{summary.rejected}</span>
                    <span className="stat-label">Rejected</span>
                  </div>
                  <div className="summary-divider" />
                  <div className="summary-stat">
                    <span className="stat-val" style={{ color: "var(--amber)" }}>{summary.avg_score}%</span>
                    <span className="stat-label">Avg Score</span>
                  </div>
                  {summary.top_candidate && (
                    <>
                      <div className="summary-divider" />
                      <div className="summary-stat">
                        <span className="stat-val" style={{ fontSize: 13, color: "var(--amber)" }}>🥇</span>
                        <span className="stat-label" style={{ maxWidth: 120, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{summary.top_candidate}</span>
                      </div>
                    </>
                  )}
                  <span className="fairness-banner">⚖ Bias-free ranking</span>
                </div>
              )}

              {/* Candidate cards */}
              {candidates.map((c, i) => (
                <CandidateCard key={c.file_name + i} candidate={c} defaultOpen={i === 0} />
              ))}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
