/**
 * @file Home.tsx
 * @description Landing page for ONNX-Flow Explorer. Offers one-click built-in sample
 * workloads, local `.onnx` / `.json` file upload, blank graph creation, and browsing
 * of model files discovered in the server's `--models` directory.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import Select from "react-select";
import {
    fetchActiveSessions,
    getAvailableFiles,
    startBlankSession,
    startFileSession,
    startSampleSession,
    uploadModelSession,
    type ActiveSessionInfo,
    type ServerFileInfo,
} from "@/api/api.ts";
import type { SampleWorkloadInfo } from "@/types/Onnx.ts";
import { reactSelectCustomStyles } from "@/styles/ReactSelectStyle.ts";
import "@/styles/Home.css";

const sortOptions = [
    { label: "Name", value: "name" },
    { label: "Size", value: "size" },
    { label: "Last Modified", value: "lastModified" },
];

function formatBytes(bytes: number): string {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function Home() {
    const navigate = useNavigate();
    const fileInputRef = useRef<HTMLInputElement | null>(null);

    const [onnxFiles, setOnnxFiles] = useState<ServerFileInfo[]>([]);
    const [samples, setSamples] = useState<SampleWorkloadInfo[]>([]);
    const [activeSessions, setActiveSessions] = useState<ActiveSessionInfo[]>([]);
    const [loading, setLoading] = useState<boolean>(true);
    const [busyId, setBusyId] = useState<string | null>(null);
    const [errorMsg, setErrorMsg] = useState<string | null>(null);
    const [sortBy, setSortBy] = useState<string>(sortOptions[0].value);
    const [ascending, setAscending] = useState<boolean>(true);
    const [searchTerm, setSearchTerm] = useState<string>("");

    const loadCatalog = async () => {
        setLoading(true);
        setErrorMsg(null);
        try {
            const [res, sessions] = await Promise.all([
                getAvailableFiles(),
                fetchActiveSessions().catch(() => [] as ActiveSessionInfo[]),
            ]);
            setOnnxFiles(res.files);
            setSamples(res.samples);
            setActiveSessions(sessions);
        } catch (err) {
            setErrorMsg(err instanceof Error ? err.message : String(err));
        } finally {
            setLoading(false);
        }
    };

    useEffect(() => {
        void loadCatalog();
    }, []);

    const displayedFiles = useMemo(() => {
        const sorted = [...onnxFiles].sort((a, b) => {
            let result = 0;
            if (sortBy === "name") {
                result = a.name.localeCompare(b.name, undefined, {
                    sensitivity: "base",
                    numeric: true,
                });
            } else if (sortBy === "size") {
                result = a.size - b.size;
            } else if (sortBy === "lastModified") {
                result = new Date(a.lastModified).getTime() - new Date(b.lastModified).getTime();
            }
            return ascending ? result : -result;
        });

        const q = searchTerm.trim().toLowerCase();
        if (!q) return sorted;
        return sorted.filter((f) => f.name.toLowerCase().includes(q));
    }, [onnxFiles, sortBy, ascending, searchTerm]);

    const handleLaunchSample = async (sampleId: string) => {
        setBusyId(sampleId);
        setErrorMsg(null);
        try {
            const res = await startSampleSession(sampleId);
            navigate(`/app/${encodeURIComponent(res.sessionId)}`);
        } catch (err) {
            setErrorMsg(err instanceof Error ? err.message : String(err));
        } finally {
            setBusyId(null);
        }
    };

    const handleLaunchFile = async (filename: string) => {
        setBusyId(filename);
        setErrorMsg(null);
        try {
            const res = await startFileSession(filename);
            navigate(`/app/${encodeURIComponent(res.sessionId)}`);
        } catch (err) {
            setErrorMsg(err instanceof Error ? err.message : String(err));
        } finally {
            setBusyId(null);
        }
    };

    const handleLaunchBlank = async () => {
        setBusyId("__blank__");
        setErrorMsg(null);
        try {
            const res = await startBlankSession();
            navigate(`/app/${encodeURIComponent(res.sessionId)}`);
        } catch (err) {
            setErrorMsg(err instanceof Error ? err.message : String(err));
        } finally {
            setBusyId(null);
        }
    };

    const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
        const file = e.target.files?.[0];
        if (!file) return;
        setBusyId("__upload__");
        setErrorMsg(null);
        try {
            const res = await uploadModelSession(file);
            navigate(`/app/${encodeURIComponent(res.sessionId)}`);
        } catch (err) {
            setErrorMsg(err instanceof Error ? err.message : String(err));
        } finally {
            setBusyId(null);
            if (fileInputRef.current) fileInputRef.current.value = "";
        }
    };

    return (
        <div className="home-container">
            <header className="home-header">
                <div className="home-header-content">
                    <div className="home-brand">
                        <div className="home-logo-badge">ONNX-FLOW</div>
                        <div className="home-title-group">
                            <h1>ONNX-Flow Explorer</h1>
                            <p>Interactive Compiler, Hardware Lowering &amp; Graph Inspector</p>
                        </div>
                    </div>

                    <div className="home-header-stats">
                        <div className="stat-pill">
                            <span className="stat-pill-label">Samples</span>
                            <span className="stat-pill-value">{samples.length}</span>
                        </div>
                        <div className="stat-pill">
                            <span className="stat-pill-label">Local Models</span>
                            <span className="stat-pill-value">{onnxFiles.length}</span>
                        </div>
                        <input
                            ref={fileInputRef}
                            type="file"
                            accept=".onnx,.json"
                            style={{ display: "none" }}
                            onChange={handleFileUpload}
                        />
                        <button
                            className="home-btn home-btn-primary"
                            disabled={busyId !== null}
                            onClick={() => fileInputRef.current?.click()}
                        >
                            {busyId === "__upload__" ? "Uploading..." : "Upload .onnx / .json"}
                        </button>
                        <button
                            className="home-btn"
                            disabled={busyId !== null}
                            onClick={handleLaunchBlank}
                        >
                            {busyId === "__blank__" ? "Creating..." : "+ Blank Graph"}
                        </button>
                    </div>
                </div>
            </header>

            <main className="home-main">
                {errorMsg && (
                    <div
                        style={{
                            background: "rgba(255, 77, 79, 0.14)",
                            border: "1px solid #ff4d4f",
                            borderRadius: "10px",
                            padding: "12px 16px",
                            color: "#ff9c9e",
                            fontSize: "13px",
                        }}
                    >
                        {errorMsg}
                    </div>
                )}

                {activeSessions.length > 0 && (
                    <section>
                        <h2 style={{ fontSize: "16px", marginBottom: "10px", color: "#87e8de" }}>
                            Active Sessions ({activeSessions.length})
                        </h2>
                        <div className="home-list">
                            {activeSessions.map((s) => (
                                <div key={s.sessionId} className="model-list-item">
                                    <div className="model-list-primary">
                                        <div className="model-card-icon">🟢</div>
                                        <div>
                                            <div className="model-card-name">{s.name}</div>
                                            <div className="model-list-meta" style={{ marginTop: "2px" }}>
                                                <span className="meta-val">{s.sessionId}</span>
                                                <span className="meta-label">
                                                    {s.historyCount} history steps
                                                </span>
                                            </div>
                                        </div>
                                    </div>
                                    <button
                                        className="home-btn home-btn-primary"
                                        onClick={() =>
                                            navigate(`/app/${encodeURIComponent(s.sessionId)}`)
                                        }
                                    >
                                        Resume Session
                                    </button>
                                </div>
                            ))}
                        </div>
                    </section>
                )}

                <section>
                    <h2 style={{ fontSize: "16px", marginBottom: "12px", color: "#d3adf7" }}>
                        Built-in Sample Workloads
                    </h2>
                    <div className="home-grid">
                        {samples.map((sample) => (
                            <div key={sample.id} className="model-card">
                                <div>
                                    <div className="model-card-header">
                                        <div className="model-card-icon" aria-hidden="true">
                                            <svg
                                                width="20"
                                                height="20"
                                                viewBox="0 0 24 24"
                                                fill="none"
                                                stroke="currentColor"
                                                strokeWidth="2"
                                                strokeLinecap="round"
                                                strokeLinejoin="round"
                                            >
                                                <circle cx="5" cy="12" r="2.5" />
                                                <circle cx="19" cy="6" r="2.5" />
                                                <circle cx="19" cy="18" r="2.5" />
                                                <circle cx="12" cy="12" r="2.5" />
                                                <line x1="7.5" y1="12" x2="9.5" y2="12" />
                                                <line x1="14.2" y1="10.7" x2="16.8" y2="7.3" />
                                                <line x1="14.2" y1="13.3" x2="16.8" y2="16.7" />
                                            </svg>
                                        </div>
                                        <div className="model-card-info">
                                            <h3 className="model-card-name">{sample.name}</h3>
                                            <div style={{ display: "flex", flexWrap: "wrap", gap: "4px" }}>
                                                {sample.tags.map((tag) => (
                                                    <span key={tag} className="model-card-tag">
                                                        {tag}
                                                    </span>
                                                ))}
                                            </div>
                                        </div>
                                    </div>
                                    <p style={{ fontSize: "12px", color: "#b5b3bd", marginTop: "10px" }}>
                                        {sample.description}
                                    </p>
                                </div>
                                <div className="model-card-actions">
                                    <button
                                        className="home-btn home-btn-primary model-card-btn"
                                        disabled={busyId !== null}
                                        onClick={() => handleLaunchSample(sample.id)}
                                    >
                                        {busyId === sample.id ? "Opening..." : "Open Sample"}
                                    </button>
                                </div>
                            </div>
                        ))}
                    </div>
                </section>

                <section>
                    <div className="home-toolbar">
                        <div className="home-search-box">
                            <span className="home-search-icon">🔍</span>
                            <input
                                type="text"
                                className="home-search-input"
                                placeholder="Filter local model files..."
                                value={searchTerm}
                                onChange={(e) => setSearchTerm(e.target.value)}
                            />
                            {searchTerm && (
                                <button
                                    className="home-search-clear"
                                    onClick={() => setSearchTerm("")}
                                    title="Clear search"
                                >
                                    ×
                                </button>
                            )}
                        </div>

                        <div className="home-controls-group">
                            <div className="home-select-wrapper">
                                <Select
                                    options={sortOptions}
                                    value={sortOptions.find((o) => o.value === sortBy)}
                                    styles={reactSelectCustomStyles}
                                    onChange={(opt) => opt && setSortBy(opt.value)}
                                />
                            </div>
                            <button
                                className="home-btn"
                                onClick={() => setAscending((prev) => !prev)}
                            >
                                {ascending ? "↑ Asc" : "↓ Desc"}
                            </button>
                            <button
                                className="home-btn"
                                disabled={loading}
                                onClick={() => void loadCatalog()}
                            >
                                {loading ? "Loading..." : "↻ Refresh"}
                            </button>
                        </div>
                    </div>

                    <div style={{ marginTop: "16px" }}>
                        {loading ? (
                            <div className="home-state-box">
                                <div className="state-title">Loading model catalog...</div>
                            </div>
                        ) : displayedFiles.length === 0 ? (
                            <div className="home-state-box">
                                <div className="state-title">No local model files found</div>
                                <p className="state-desc">
                                    Launch one of the built-in sample workloads above, upload a local{" "}
                                    <code>.onnx</code> / <code>.json</code> file, or start Explorer with{" "}
                                    <code>--models &lt;dir&gt;</code>.
                                </p>
                            </div>
                        ) : (
                            <div className="home-list">
                                {displayedFiles.map((file) => (
                                    <div key={file.name} className="model-list-item">
                                        <div className="model-list-primary">
                                            <div className="model-card-icon">📦</div>
                                            <div>
                                                <div className="model-card-name">{file.name}</div>
                                                <div className="model-list-meta" style={{ marginTop: "4px" }}>
                                                    <span className="meta-val">
                                                        {formatBytes(file.size)}
                                                    </span>
                                                    <span className="meta-label">
                                                        {new Date(file.lastModified).toLocaleString()}
                                                    </span>
                                                </div>
                                            </div>
                                        </div>
                                        <button
                                            className="home-btn home-btn-primary"
                                            disabled={busyId !== null}
                                            onClick={() => handleLaunchFile(file.name)}
                                        >
                                            {busyId === file.name ? "Opening..." : "Open File"}
                                        </button>
                                    </div>
                                ))}
                            </div>
                        )}
                    </div>
                </section>
            </main>
        </div>
    );
}
