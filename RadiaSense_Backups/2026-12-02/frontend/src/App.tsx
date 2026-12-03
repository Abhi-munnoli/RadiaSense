import { Navigate, Route, Routes, useNavigate } from "react-router-dom";
import { useEffect, useState } from "react";
import {
  Activity, Archive, BarChart3, Database, FileText, FolderClock, LayoutDashboard,
  LogOut, ScanLine, Settings, ShieldCheck, Upload, Users, Brain, Boxes,
} from "lucide-react";
import { api } from "./services/api";

const xrayLabels = [
  "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
  "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
  "Pleural Thickening", "Hernia",
] as const;
const mriLabels = ["Glioma", "Meningioma", "Pituitary tumor", "No tumor"] as const;

type PredictionLabel = typeof xrayLabels[number] | typeof mriLabels[number];
type Prediction = {
  label: PredictionLabel;
  probability: number | null;
  threshold: number | null;
  positive: boolean;
};
type AnalysisResponse = {
  status: string;
  detail: string;
  predictions: Prediction[];
  demo_mode: boolean;
  model_name: string;
  model_version: string;
};

const nav = [
  ["/", "Dashboard", LayoutDashboard],
  ["/new", "New Scan", Upload],
  ["/xray", "X-Ray Analysis", ScanLine],
  ["/mri", "MRI Analysis", Brain],
  ["/segmentation", "Segmentation", Boxes],
  ["/explainability", "Explainable AI", Activity],
  ["/reports", "Medical Reports", FileText],
  ["/history", "Scan History", FolderClock],
  ["/training", "Model Training", BarChart3],
  ["/evaluation", "Model Evaluation", ShieldCheck],
  ["/datasets", "Dataset Management", Database],
  ["/users", "User Management", Users],
  ["/audit", "Audit Logs", Archive],
  ["/settings", "Settings", Settings],
] as const;

function Login() {
  const navigate = useNavigate();
  const [email, setEmail] = useState("admin@radiasense.example");
  const [password, setPassword] = useState("Admin123!");
  const [error, setError] = useState("");
  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setError("");
    try {
      const { data } = await api.post("/auth/login", { email, password });
      localStorage.setItem("radiasense_token", data.access_token);
      window.location.href = "/";
    } catch (e: any) {
      setError(e.response?.data?.detail || "Login failed");
    }
  };
  return (
    <main className="login-shell">
      <form className="login-card" onSubmit={submit}>
        <div className="brand"><span className="brand-mark"><Activity /></span> RadiaSense</div>
        <p className="eyebrow">Clinical research workspace</p>
        <h1>Welcome back</h1>
        {error && <div className="error">{error}</div>}
        <label>Email<input type="email" value={email} onChange={(e) => setEmail(e.target.value)} required /></label>
        <label>Password<input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required /></label>
        <button className="primary" type="submit">Sign in</button>
        <small>Local demo account is preconfigured for initial evaluation.</small>
      </form>
    </main>
  );
}

function Shell() {
  const navigate = useNavigate();
  const [mobile, setMobile] = useState(false);
  const logout = () => {
    api.post("/auth/logout").catch(() => {});
    localStorage.removeItem("radiasense_token");
    navigate("/login");
  };
  return (
    <div className="app-shell">
      <aside className={mobile ? "sidebar open" : "sidebar"}>
        <div className="brand"><span className="brand-mark"><Activity /></span> RadiaSense</div>
        <nav>
          {nav.map(([path, label, Icon]) => (
            <a href={path} key={path} onClick={(e) => { e.preventDefault(); setMobile(false); navigate(path); }}>
              <Icon size={18} /> <span>{label}</span>
            </a>
          ))}
        </nav>
        <button className="logout" onClick={logout}><LogOut size={18} /> Sign out</button>
      </aside>
      <section className="workspace">
        <header>
          <button className="menu" onClick={() => setMobile(!mobile)}>Menu</button>
          <div className="status"><span /> System operational</div>
        </header>
        <main className="content"><Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/new" element={<NewScan />} />
          <Route path="/history" element={<History />} />
          <Route path="/reports" element={<Reports />} />
          <Route path="/xray" element={<Workflow kind="xray" />} />
          <Route path="/mri" element={<Workflow kind="mri" />} />
          <Route path="/segmentation" element={<Generic title="Segmentation" endpoint="/segmentation" />} />
          <Route path="/explainability" element={<Explainability />} />
          <Route path="/training" element={<Training />} />
          <Route path="/evaluation" element={<Generic title="Model Evaluation" endpoint="/models/metrics" />} />
          <Route path="/datasets" element={<Datasets />} />
          <Route path="/users" element={<Generic title="User Management" endpoint="/auth/me" />} />
          <Route path="/audit" element={<Generic title="Audit Logs" />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/" />} />
        </Routes></main>
      </section>
    </div>
  );
}

function PageTitle({ title, subtitle }: { title: string; subtitle?: string }) {
  return <div className="page-title"><div><p className="eyebrow">RadiaSense workspace</p><h1>{title}</h1></div>{subtitle && <span>{subtitle}</span>}</div>;
}

function Dashboard() {
  const [data, setData] = useState<any>(null);
  const [activity, setActivity] = useState<any[]>([]);
  useEffect(() => {
    api.get("/dashboard/summary").then((r) => setData(r.data)).catch(() => {});
    api.get("/dashboard/activity").then((r) => setActivity(r.data)).catch(() => {});
  }, []);
  const cards = [
    ["Total scans", data?.totalScans ?? 0],
    ["X-Ray scans", data?.xrayScans ?? 0],
    ["MRI scans", data?.mriScans ?? 0],
    ["Pending reviews", data?.pendingReviews ?? 0],
  ];
  return <>
    <PageTitle title="Overview" subtitle={data?.demoMode ? "Demo mode" : "Inference mode"} />
    {data?.demoMode && <div className="notice">Demo mode: dashboard values come from database records; no model prediction is claimed.</div>}
    <div className="metric-grid">{cards.map(([label, value]) => <div className="card metric" key={String(label)}><span>{label}</span><strong>{value}</strong></div>)}</div>
    <div className="grid-2">
      <div className="card"><h3>Recent scan activity</h3><table><thead><tr><th>Scan</th><th>Modality</th><th>Status</th></tr></thead><tbody>
        {activity.map((row) => <tr key={row.scanId}><td>{row.scanId}</td><td>{row.modality}</td><td><span className="badge">{row.status}</span></td></tr>)}
        {!activity.length && <tr><td colSpan={3} className="empty">No scans recorded yet</td></tr>}
      </tbody></table></div>
      <div className="card"><h3>Modality distribution</h3><div className="distribution">
        <div><span>X-Ray</span><div className="bar"><i style={{ width: `${data?.totalScans ? data.xrayScans / data.totalScans * 100 : 0}%` }} /></div><b>{data?.xrayScans ?? 0}</b></div>
        <div><span>MRI</span><div className="bar"><i style={{ width: `${data?.totalScans ? data.mriScans / data.totalScans * 100 : 0}%` }} /></div><b>{data?.mriScans ?? 0}</b></div>
      </div></div>
    </div>
  </>;
}

function NewScan() {
  const [modality, setModality] = useState("xray");
  const [patientRef, setPatientRef] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!file) return setMessage("Select an image or DICOM file.");
    setBusy(true); setMessage("");
    const form = new FormData();
    form.append("file", file); form.append("modality", modality); form.append("patientRef", patientRef || `PS-${crypto.randomUUID().slice(0,8)}`);
    try {
      const { data } = await api.post("/scans/upload", form);
      setMessage(`Uploaded ${data.scanId}. Status: ${data.status}.`);
    } catch (e: any) { setMessage(e.response?.data?.detail || "Upload failed"); }
    setBusy(false);
  };
  return <>
    <PageTitle title="New Scan" subtitle="PNG, JPEG or DICOM" />
    <form className="card upload-card" onSubmit={submit}>
      <div className="dropzone" onDragOver={(e) => e.preventDefault()}>
        <Upload size={30} /><strong>{file ? file.name : "Choose a medical image"}</strong>
        <span>Maximum 100 MB</span><input type="file" accept=".png,.jpg,.jpeg,.dcm" onChange={(e) => setFile(e.target.files?.[0] || null)} />
      </div>
      <div className="form-grid">
        <label>Modality<select value={modality} onChange={(e) => setModality(e.target.value)}><option value="xray">Chest X-Ray</option><option value="mri">Brain MRI</option></select></label>
        <label>Pseudonymous patient reference<input value={patientRef} onChange={(e) => setPatientRef(e.target.value)} placeholder="Generated if blank" /></label>
      </div>
      {message && <div className="notice">{message}</div>}
      <button className="primary" disabled={busy}>{busy ? "Uploading..." : "Upload scan"}</button>
    </form>
  </>;
}

function History() {
  const [rows, setRows] = useState<any[]>([]);
  const [search, setSearch] = useState("");
  const [modality, setModality] = useState("");
  const load = () => api.get("/scans", { params: { search, modality } }).then((r) => setRows(r.data)).catch(() => {});
  useEffect(() => { void load(); }, []);
  return <>
    <PageTitle title="Scan History" />
    <div className="toolbar"><input placeholder="Search scan ID" value={search} onChange={(e) => setSearch(e.target.value)} /><select value={modality} onChange={(e) => setModality(e.target.value)}><option value="">All modalities</option><option value="xray">X-Ray</option><option value="mri">MRI</option></select><button onClick={load}>Filter</button></div>
    <div className="card"><table><thead><tr><th>Scan ID</th><th>Modality</th><th>Status</th><th>Review</th><th>Uploaded</th></tr></thead><tbody>
      {rows.map((r) => <tr key={r.scanId}><td>{r.scanId}</td><td>{r.modality}</td><td>{r.status}</td><td>{r.reviewStatus}</td><td>{r.uploadedAt.slice(0, 10)}</td></tr>)}
      {!rows.length && <tr><td colSpan={5} className="empty">No scans match this view</td></tr>}
    </tbody></table></div>
  </>;
}

function Workflow({ kind }: { kind: "xray" | "mri" }) {
  const [scanId, setScanId] = useState("");
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [error, setError] = useState("");
  const run = async () => {
    setError(""); setResult(null);
    try { const { data } = await api.post<AnalysisResponse>(`/analysis/${kind}/${scanId}`); setResult(data); }
    catch (e: any) { setError(e.response?.data?.detail || "Analysis failed"); }
  };
  return <>
    <PageTitle title={kind === "xray" ? "X-Ray Analysis" : "MRI Analysis"} />
    <div className="card workflow"><div className="toolbar"><input placeholder="Scan ID, for example RS-..." value={scanId} onChange={(e) => setScanId(e.target.value)} /><button className="primary" onClick={run}>Run analysis</button></div>
      {error && <div className="error">{error}</div>}
      {result?.demo_mode && <div className="notice">{result.detail}</div>}
      {result && <><p>{result.model_name} · {result.model_version}</p><table><thead><tr><th>Finding</th><th>Probability</th><th>Status</th></tr></thead><tbody>{result.predictions.map((prediction) => <tr key={prediction.label}><td>{prediction.label}</td><td>{prediction.probability === null ? "Unavailable" : prediction.probability}</td><td>{prediction.positive ? "Above threshold" : "No positive threshold"}</td></tr>)}</tbody></table></>}
    </div>
  </>;
}

function Reports() {
  const [reports, setReports] = useState<any[]>([]);
  const [scanId, setScanId] = useState("");
  const [message, setMessage] = useState("");
  const load = () => api.get("/reports").then((r) => setReports(r.data)).catch(() => {});
  useEffect(() => { void load(); }, []);
  const generate = async () => {
    setMessage("");
    try { await api.post(`/reports/${scanId}/generate`); setMessage("Report generated."); load(); }
    catch (e: any) { setMessage(e.response?.data?.detail || "Report generation failed"); }
  };
  const download = async (reportId: string) => {
    const response = await api.get(`/reports/${reportId}/download`, { responseType: "blob" });
    const url = URL.createObjectURL(response.data);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${reportId}.pdf`;
    anchor.click();
    URL.revokeObjectURL(url);
  };
  return <>
    <PageTitle title="Medical Reports" />
    <div className="card"><div className="toolbar"><input placeholder="Scan ID" value={scanId} onChange={(e) => setScanId(e.target.value)} /><button className="primary" onClick={generate}>Generate PDF</button></div>{message && <div className="notice">{message}</div>}
      <table><thead><tr><th>Report ID</th><th>Scan ID</th><th>Created</th><th></th></tr></thead><tbody>{reports.map((r) => <tr key={r.reportId}><td>{r.reportId}</td><td>{r.scanId}</td><td>{r.createdAt.slice(0, 10)}</td><td><button onClick={() => download(r.reportId)}>Download</button></td></tr>)}{!reports.length && <tr><td colSpan={4} className="empty">No reports generated</td></tr>}</tbody></table>
    </div>
  </>;
}

function Explainability() {
  const [scanId, setScanId] = useState("");
  const [message, setMessage] = useState("");
  const [image, setImage] = useState("");
  const run = async () => {
    setMessage("");
    try {
      const { data } = await api.post(`/explainability/${scanId}`);
      const imageResponse = await api.get(`/explainability/${scanId}/heatmap`, { responseType: "blob" });
      setImage(URL.createObjectURL(imageResponse.data));
      setMessage(data.detail);
    }
    catch (e: any) { setMessage(e.response?.data?.detail || "Explainability failed"); }
  };
  return <>
    <PageTitle title="Explainable AI" />
    <div className="card"><div className="toolbar"><input placeholder="Scan ID" value={scanId} onChange={(e) => setScanId(e.target.value)} /><button className="primary" onClick={run}>Generate view</button></div>
      {message && <div className="notice">{message}</div>}
      {image && <div className="image-placeholder"><img src={image} alt="Generated explainability overlay" /><p>Research visualization only. Highlighted activation does not prove a medical abnormality.</p></div>}
    </div>
  </>;
}

function Generic({ title, endpoint }: { title: string; endpoint?: string }) {
  const [data, setData] = useState<any>(null);
  useEffect(() => { if (endpoint) api.get(endpoint).then((r) => setData(r.data)).catch(() => {}); }, [endpoint]);
  return <><PageTitle title={title} /><div className="card">{data ? <pre>{JSON.stringify(data, null, 2)}</pre> : <div className="empty">No records or no specialized view has been configured.</div>}</div></>;
}

function SegmentationPlaceholder() { return null; }

function Datasets() {
  const [name, setName] = useState("");
  const [path, setPath] = useState("");
  const [rows, setRows] = useState<any[]>([]);
  const [message, setMessage] = useState("");
  const load = () => api.get("/datasets").then((r) => setRows(r.data)).catch(() => {});
  useEffect(() => { void load(); }, []);
  const validate = async () => {
    try { await api.post("/datasets/validate", { name, path }); setMessage("Dataset validation recorded."); load(); }
    catch (e: any) { setMessage(e.response?.data?.detail || "Validation failed"); }
  };
  return <><PageTitle title="Dataset Management" /><div className="card"><div className="form-grid"><label>Dataset name<input value={name} onChange={(e) => setName(e.target.value)} /></label><label>Local dataset path<input value={path} onChange={(e) => setPath(e.target.value)} /></label></div><button className="primary" onClick={validate}>Validate directory</button>{message && <div className="notice">{message}</div>}<table><thead><tr><th>Name</th><th>Path</th><th>Status</th></tr></thead><tbody>{rows.map((r) => <tr key={r.id}><td>{r.name}</td><td>{r.path}</td><td>{r.status}</td></tr>)}</tbody></table></div></>;
}

function Training() {
  const [modality, setModality] = useState("xray");
  const [datasetPath, setDatasetPath] = useState("");
  const [message, setMessage] = useState("");
  const start = async () => {
    try { const { data } = await api.post("/models/train", { modality, datasetPath }); setMessage(JSON.stringify(data)); }
    catch (e: any) { setMessage(e.response?.data?.detail || "Training request failed"); }
  };
  return <><PageTitle title="Model Training" /><div className="card"><div className="notice">No datasets or model weights are downloaded automatically. Training does not begin until a validated local dataset is supplied.</div><div className="form-grid"><label>Modality<select value={modality} onChange={(e) => setModality(e.target.value)}><option value="xray">Chest X-Ray</option><option value="mri">Brain MRI</option><option value="segmentation">Segmentation</option></select></label><label>Local dataset path<input value={datasetPath} onChange={(e) => setDatasetPath(e.target.value)} /></label></div><button className="primary" onClick={start}>Validate and request training</button>{message && <div className="notice">{message}</div>}</div></>;
}

function SettingsPage() {
  return <><PageTitle title="Settings" /><div className="card"><h3>Research prototype configuration</h3><p>Demo mode is enabled until a validated compatible checkpoint is registered. Configure secrets in <code>.env</code>; never place real credentials in source code.</p></div></>;
}

export default function App() {
  const [authenticated, setAuthenticated] = useState(Boolean(localStorage.getItem("radiasense_token")));
  useEffect(() => setAuthenticated(Boolean(localStorage.getItem("radiasense_token"))), []);
  if (!authenticated) {
    return <Routes><Route path="*" element={<Login />} /></Routes>;
  }
  return <Shell />;
}
