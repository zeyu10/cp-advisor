import { useCallback, useEffect, useState } from "react";

const API_BASE = "/api";
const TAG_OPTIONS = [
  ["Dynamic Programming", "dp"], ["Greedy", "greedy"], ["Graphs", "graphs"],
  ["Binary Search", "binary search"], ["Data Structures", "data structures"],
  ["Implementation", "implementation"], ["Math", "math"], ["Trees", "trees"],
  ["Strings", "strings"], ["Number Theory", "number theory"], ["Bitmasks", "bitmasks"],
  ["Two Pointers", "two pointers"], ["DSU / Union Find", "dsu"],
  ["DFS and Similar", "dfs and similar"], ["Shortest Paths", "shortest paths"],
  ["Sortings", "sortings"], ["Brute Force", "brute force"],
  ["Constructive Algorithms", "constructive algorithms"], ["Combinatorics", "combinatorics"],
  ["Geometry", "geometry"], ["Divide and Conquer", "divide and conquer"],
  ["Games", "games"], ["Hashing", "hashing"], ["Flows", "flows"], ["Probabilities", "probabilities"],
];
const SAMPLE_QUESTIONS = [
  "How should states be defined in dynamic programming?",
  "What is the typical time complexity of interval DP?",
  "What are common causes of array out-of-bounds errors in competitive programming?",
  "What types of graphs is Dijkstra's algorithm suitable for?",
  "When should I use binary search on the answer?",
];
const NAV_ITEMS = [
  { id: "advisor", icon: "✦", label: "Study advisor", group: "Workspace" },
  { id: "knowledge", icon: "⌕", label: "Knowledge base", group: "Workspace" },
  { id: "predict", icon: "◉", label: "Problem predictor", group: "Workspace" },
  { id: "history", icon: "▤", label: "Plans & history", group: "Library" },
  { id: "insights", icon: "▥", label: "Model insights", group: "Library" },
  { id: "about", icon: "ⓘ", label: "About & API", group: "Library" },
];

async function api(path, options = {}) {
  const { params, ...requestOptions } = options;
  const url = new URL(`${API_BASE}${path}`, window.location.origin);
  if (params) Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== "") url.searchParams.set(key, value);
  });
  let response;
  try {
    response = await fetch(url, {
      ...requestOptions,
      headers: { ...(requestOptions.body ? { "Content-Type": "application/json" } : {}), ...requestOptions.headers },
    });
  } catch (error) {
    throw new Error(`Cannot reach the backend. ${error.message}`);
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = body.detail || detail;
      if (Array.isArray(detail)) detail = detail.map((item) => item.msg || String(item)).join("; ");
    } catch { /* Keep the HTTP status when the response is not JSON. */ }
    throw new Error(`HTTP ${response.status}: ${detail}`);
  }
  return response.json();
}

const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body) });
const get = (path, params) => api(path, { params });
const tagLabel = (code) => TAG_OPTIONS.find(([, value]) => value === code)?.[0] || code || "—";
const formatDate = (value) => value ? new Date(value).toLocaleString() : "—";
const percent = (value) => Number.isFinite(Number(value)) ? `${(Number(value) * 100).toFixed(0)}%` : "—";

function App() {
  const [page, setPage] = useState("advisor");
  const [visitedPages, setVisitedPages] = useState(() => new Set(["advisor"]));
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");

  function navigateTo(id) {
    setPage(id);
    setVisitedPages((visited) => {
      if (visited.has(id)) return visited;
      const next = new Set(visited);
      next.add(id);
      return next;
    });
  }

  const refreshHealth = useCallback(async () => {
    try {
      const data = await get("/health");
      setHealth(data);
      setHealthError("");
    } catch (error) {
      setHealth(null);
      setHealthError(error.message);
    }
  }, []);

  useEffect(() => {
    refreshHealth();
    const timer = window.setInterval(refreshHealth, 30000);
    return () => window.clearInterval(timer);
  }, [refreshHealth]);

  const selected = NAV_ITEMS.find((item) => item.id === page);
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <button className="brand" onClick={() => navigateTo("advisor")} aria-label="CP Advisor home">
          <img className="brand-logo" src="/favicon.svg" alt="" aria-hidden="true" />
          <span className="brand-copy"><b>CP Advisor</b><small>An intelligent study companion</small></span>
        </button>
        {["Workspace", "Library"].map((group) => (
          <nav className="nav-group" key={group} aria-label={group}>
            <div className="nav-label">{group}</div>
            {NAV_ITEMS.filter((item) => item.group === group).map((item) => (
              <button key={item.id} aria-label={item.label} title={item.label} className={`nav-item ${page === item.id ? "active" : ""}`} onClick={() => navigateTo(item.id)}>
                <span className="nav-icon">{item.icon}</span><span>{item.label}</span>
                {page === item.id && <span className="nav-active-dot" />}
              </button>
            ))}
          </nav>
        ))}
        <div className="sidebar-bottom">
          <div className="connection-card">
            <div className="connection-top"><span className={`status-dot ${health ? "online" : "offline"}`} />
              <b>{health ? "Systems online" : "Backend offline"}</b></div>
            {health ? <>
              <div className="connection-tags">
                <span>{health.components?.llm?.mode === "gemini" ? "Gemini" : "Offline AI"}</span>
                <span>{health.components?.vector_store?.chunks || 0} chunks</span>
              </div>
            </> : <small title={healthError}>Check backend at /health</small>}
          </div>
          <a className="docs-link" href={`${API_BASE}/docs`} target="_blank" rel="noreferrer">↗ &nbsp;API documentation</a>
          <div className="user-chip"><span className="avatar">C</span><span><b>CP Learner</b><small>Personal study space</small></span><span className="more-icon">···</span></div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb"><span>CP Advisor</span><span className="crumb-slash">/</span><b>{selected?.label}</b></div>
          <div className="topbar-right">
            <button className="icon-button" onClick={refreshHealth} title="Refresh backend status">↻</button>
            <a className="top-avatar" href="https://codeforces.com" target="_blank" rel="noreferrer" title="Codeforces">CF</a>
          </div>
        </header>
        <div className="page-content">
          {NAV_ITEMS.filter(({ id }) => visitedPages.has(id)).map(({ id }) => (
            <div className="page-view" key={id} hidden={page !== id}>
              {id === "advisor" && <Advisor />}
              {id === "knowledge" && <Knowledge />}
              {id === "predict" && <Predict />}
              {id === "history" && <History />}
              {id === "insights" && <Insights />}
              {id === "about" && <About />}
            </div>
          ))}
        </div>
      </main>
    </div>
  );
}

function PageHeading({ eyebrow, title, description, action }) {
  return <div className="page-heading">
    <div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>
    {action && <div className="heading-action">{action}</div>}
  </div>;
}

function Card({ children, className = "" }) {
  return <section className={`card ${className}`}>{children}</section>;
}

function CardTitle({ eyebrow, title, aside }) {
  return <div className="card-title-row"><div>{eyebrow && <div className="card-eyebrow">{eyebrow}</div>}<h2>{title}</h2></div>{aside}</div>;
}

function Badge({ children, tone = "neutral" }) {
  return <span className={`badge ${tone}`}>{children}</span>;
}

function Button({ children, onClick, variant = "primary", disabled = false, type = "button", className = "" }) {
  return <button type={type} onClick={onClick} disabled={disabled} className={`button ${variant} ${className}`}>{children}</button>;
}

function Field({ label, hint, children, className = "" }) {
  return <label className={`field ${className}`}><span className="field-label">{label}</span>{children}{hint && <small className="field-hint">{hint}</small>}</label>;
}

function TextInput(props) {
  return <input className="input" {...props} />;
}

function Select({ value, onChange, options, ...props }) {
  return <select className="input select" value={value} onChange={(event) => onChange(event.target.value)} {...props}>
    {options.map(([label, optionValue]) => <option value={optionValue} key={optionValue}>{label}</option>)}
  </select>;
}

function Loading({ children = "Working on it…" }) {
  return <div className="loading"><span className="spinner" />{children}</div>;
}

function Notice({ tone = "error", children, onDismiss }) {
  return <div className={`notice ${tone}`} role={tone === "error" ? "alert" : "status"}><span>{children}</span>{onDismiss && <button onClick={onDismiss} aria-label="Dismiss">×</button>}</div>;
}

function EmptyState({ icon = "✧", title, children }) {
  return <div className="empty-state"><span className="empty-icon">{icon}</span><b>{title}</b><p>{children}</p></div>;
}

function TagSelect({ value, onChange, optional = false }) {
  const options = optional ? [["No tag filter", ""], ...TAG_OPTIONS] : TAG_OPTIONS;
  return <Select value={value} onChange={onChange} options={options} />;
}

function ProgressBar({ value }) {
  const safe = Math.max(0, Math.min(100, Number(value || 0) * 100));
  const tone = safe >= 65 ? "green" : safe >= 40 ? "amber" : "red";
  return <div className="progress-track"><div className={`progress-fill ${tone}`} style={{ width: `${safe}%` }} /></div>;
}

function DataTable({ columns, rows, empty = "Nothing to show yet." }) {
  if (!rows?.length) return <EmptyState title={empty} />;
  return <div className="table-scroll"><table><thead><tr>{columns.map((column) => <th key={column.label}>{column.label}</th>)}</tr></thead>
    <tbody>{rows.map((row, i) => <tr key={row.id || i}>{columns.map((column) => <td key={column.label}>{column.render ? column.render(row) : (row[column.key] ?? "—")}</td>)}</tr>)}</tbody>
  </table></div>;
}

function StatusPill({ children, tone = "neutral" }) {
  return <span className={`status-pill ${tone}`}><i />{children}</span>;
}

function Advisor() {
  const [form, setForm] = useState({
    handle: "tourist", rating: 1800, tag: "dp", min: 1800, max: 2100, daily: 3, topK: 5,
    goal: "Prepare for the next Div. 2 contest and strengthen interval DP",
    message: "Target tag: dynamic programming. Please recommend practice problems with explanations.",
    save: true, report: true, llm: true,
  });
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [profileNote, setProfileNote] = useState("");
  const [tab, setTab] = useState("recommendations");
  const update = (key, value) => setForm((current) => ({ ...current, [key]: value }));

  async function loadProfile() {
    if (!form.handle.trim()) return setProfileNote("Enter a Codeforces handle first.");
    setProfileNote("");
    try {
      const profile = await get(`/users/${encodeURIComponent(form.handle.trim())}`);
      if (profile.rating) update("rating", profile.rating);
      setProfileNote(`Profile loaded · rating ${profile.rating ?? "—"} · ${profile.problems_solved ?? 0} solved`);
    } catch (e) {
      setProfileNote(`No stored profile found. The supplied rating will be used. (${e.message})`);
    }
  }

  async function generate(event) {
    event.preventDefault();
    setBusy(true); setError("");
    try {
      const data = await post("/agent/chat", {
        handle: form.handle.trim() || null, target_tag: form.tag, user_rating: Number(form.rating),
        difficulty_min: Number(form.min), difficulty_max: Number(form.max),
        daily_problems: Number(form.daily), top_k: Math.max(Number(form.topK), Number(form.daily)),
        goal: form.goal || null, message: form.message || null,
        save_plan: form.save, generate_report: form.report, use_llm: form.llm,
      });
      setResult(data); setTab("recommendations");
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  const recommendations = result?.recommendations || [];
  return <>
    <PageHeading eyebrow="PERSONALIZED PRACTICE" title="Study advisor" description="A focused practice plan, powered by your goals, model predictions and grounded algorithm guidance." />
    <div className="advisor-layout">
      <div className="advisor-form-column">
        <Card className="form-card">
          <CardTitle eyebrow="LET'S BUILD YOUR SESSION" title="Your study brief" aside={<span className="step-count">01 <i>/</i> 02</span>} />
          <p className="card-intro">Tell us what you are working toward. We'll match your level to the right challenges.</p>
          <form onSubmit={generate}>
            <div className="field-row">
              <Field label="Codeforces handle" hint="Optional · loads stored profile">
                <div className="input-action"><TextInput value={form.handle} onChange={(e) => update("handle", e.target.value)} placeholder="e.g. tourist" />
                  <button type="button" className="inline-button" onClick={loadProfile}>Load</button></div>
              </Field>
              <Field label="Current rating"><TextInput type="number" min="0" max="4500" step="50" value={form.rating} onChange={(e) => update("rating", e.target.value)} /></Field>
            </div>
            {profileNote && <div className="inline-note">{profileNote}</div>}
            <div className="field-row">
              <Field label="Focus topic"><TagSelect value={form.tag} onChange={(v) => update("tag", v)} /></Field>
              <Field label="Difficulty band" hint="Problem rating">
                <div className="range-fields"><TextInput aria-label="Minimum difficulty" type="number" min="800" max="3500" step="50" value={form.min} onChange={(e) => update("min", e.target.value)} />
                  <span>to</span><TextInput aria-label="Maximum difficulty" type="number" min="800" max="3500" step="50" value={form.max} onChange={(e) => update("max", e.target.value)} /></div>
              </Field>
            </div>
            <Field label="Learning goal"><TextInput value={form.goal} onChange={(e) => update("goal", e.target.value)} placeholder="What are you preparing for?" /></Field>
            <Field label="Anything else we should know?"><textarea className="input textarea" rows="3" value={form.message} onChange={(e) => update("message", e.target.value)} placeholder="Add context or ask a question…" /></Field>
            <div className="field-row compact-row">
              <Field label="Problems per day"><TextInput type="number" min="1" max="6" value={form.daily} onChange={(e) => update("daily", e.target.value)} /></Field>
              <Field label="Recommendations"><TextInput type="number" min="3" max="10" value={form.topK} onChange={(e) => update("topK", e.target.value)} /></Field>
            </div>
            <div className="option-row">
              <label className="check-option"><input type="checkbox" checked={form.save} onChange={(e) => update("save", e.target.checked)} /><span>Save plan</span></label>
              <label className="check-option"><input type="checkbox" checked={form.report} onChange={(e) => update("report", e.target.checked)} /><span>Practice report</span></label>
              <label className="check-option"><input type="checkbox" checked={form.llm} onChange={(e) => update("llm", e.target.checked)} /><span>Gemini AI</span></label>
            </div>
            {error && <Notice>{error}</Notice>}
            <Button type="submit" disabled={busy} className="full-button">{busy ? <><span className="spinner light" /> Building your session…</> : <>Generate my study plan <span>→</span></>}</Button>
          </form>
        </Card>
        <div className="helper-card"><span className="helper-icon">✧</span><div><b>Made for steady progress</b><p>Recommendations balance challenge and confidence, not just rating.</p></div></div>
      </div>

      <div className="advisor-results">
        {!result && !busy && <div className="welcome-panel">
          <div className="welcome-art"><span className="orbit orbit-one" /><span className="orbit orbit-two" /><span className="art-spark">✦</span><span className="art-core">CP</span><span className="art-dot dot-one" /><span className="art-dot dot-two" /></div>
          <h2>Your next breakthrough<br />starts with a good problem.</h2>
          <p>Share your focus and we'll find practice that meets you where you are — and helps you grow from there.</p>
          <div className="welcome-points"><span>◉ Personalized difficulty</span><span>⌕ Grounded guidance</span><span>↗ Actionable plan</span></div>
        </div>}
        {busy && <Card className="busy-card"><Loading>Planning your session and ranking problems…</Loading><p>The advisor is consulting the prediction model and knowledge base.</p></Card>}
        {result && <>
          <div className="result-welcome"><div><div className="eyebrow">YOUR SESSION IS READY</div><h2>A good next step, selected for you.</h2></div><Badge tone={result.llm_mode === "gemini" ? "green" : "amber"}>{result.llm_mode === "gemini" ? "Gemini powered" : "Offline mode"}</Badge></div>
          <div className="metric-grid">
            <div className="metric-card"><span>TOP MATCH</span><b>{recommendations[0]?.name || "—"}</b><small>Best-fit problem</small></div>
            <div className="metric-card"><span>SUCCESS LIKELIHOOD</span><b className="metric-highlight">{percent(recommendations[0]?.success_probability)}</b><small>For your current profile</small></div>
            <div className="metric-card"><span>PROBLEMS FOUND</span><b>{recommendations.length}</b><small>Across {tagLabel(result.user_context?.target_tag)}</small></div>
            <div className="metric-card"><span>TIME TO PLAN</span><b>{(Number(result.latency_ms || 0) / 1000).toFixed(1)}<small className="metric-unit">s</small></b><small>{result.tool_calls?.length || 0} advisor steps</small></div>
          </div>
          {result.warnings?.map((warning) => <Notice key={warning} tone="warning">{warning}</Notice>)}
          <Card className="result-card">
            <div className="tabs-line">{[
              ["recommendations", "Recommended problems"], ["plan", "Study plan"], ["knowledge", "Knowledge"], ["trace", "Advisor steps"], ["report", "Practice report"], ["answer", "Summary"], ["raw", "Raw response"],
            ].map(([id, label]) => <button key={id} className={tab === id ? "tab active" : "tab"} onClick={() => setTab(id)}>{label}</button>)}</div>
            {tab === "recommendations" && <div className="recommendation-list">{recommendations.length ? recommendations.map((item) => <Recommendation key={item.problem_key} item={item} />) : <EmptyState title="No problems found">Try a wider difficulty band or another topic.</EmptyState>}</div>}
            {tab === "plan" && <StudyPlan plan={result.study_plan} />}
            {tab === "knowledge" && <KnowledgeSummary knowledge={result.knowledge} />}
            {tab === "trace" && <Trace steps={result.plan_steps} calls={result.tool_calls} />}
            {tab === "report" && <Report report={result.report} />}
            {tab === "answer" && <MarkdownText text={result.answer} />}
            {tab === "raw" && <pre className="json-response">{JSON.stringify(result, null, 2)}</pre>}
          </Card>
          <div className="run-meta">Run {result.run_id} <span>·</span> {formatDate(result.created_at)} <span>·</span> {result.user_context?.user_rating ?? "—"} rating</div>
        </>}
      </div>
    </div>
  </>;
}

function Recommendation({ item }) {
  const p = Number(item.success_probability || 0);
  const tone = p >= .65 ? "green" : p >= .4 ? "amber" : "red";
  const recommendationTone = item.recommendation === "Suitable" ? "green" : item.recommendation === "Challenging" ? "amber" : item.recommendation === "Too Difficult" ? "red" : "blue";
  return <article className="recommendation">
    <div className="recommend-rank">{String(item.rank).padStart(2, "0")}</div>
    <div className="recommend-main"><div className="recommend-heading"><a href={item.url} target="_blank" rel="noreferrer">{item.name} ↗</a><Badge tone={recommendationTone}>{item.recommendation}</Badge>{item.in_study_plan && <Badge tone="purple">In your plan</Badge>}</div>
      <div className="recommend-detail">{item.problem_key} <span>·</span> Rating {item.rating ?? "—"} <span>·</span> {item.confidence} confidence</div>
      <p>{item.reason}</p><div className="tag-row">{(item.tags || []).slice(0, 5).map((tag) => <span className="topic-chip" key={tag}>{tag}</span>)}</div>
    </div>
    <div className="probability"><b className={tone}>{percent(p)}</b><span>solve chance</span><ProgressBar value={p} /></div>
  </article>;
}

function StudyPlan({ plan }) {
  if (!plan) return <EmptyState title="No plan was saved">Enable “Save plan” before generating the next session.</EmptyState>;
  return <div className="tab-content"><div className="plan-heading"><div><div className="card-eyebrow">YOUR 7-DAY ROADMAP</div><h3>{plan.title}</h3><p>{plan.daily_problems} problems per day · {plan.days} days · {tagLabel(plan.target_tag)}</p></div><Badge tone="green">Saved</Badge></div>
    {plan.schedule?.length > 0 && <div className="schedule-grid">{plan.schedule.map((day, i) => <div className="schedule-day" key={i}><span>DAY {day.day ?? i + 1}</span><b>{day.focus || day.title || "Practice"}</b><small>{day.problem_keys?.join(", ") || day.problems?.join(", ") || ""}</small></div>)}</div>}
    <DataTable columns={[{ label: "#", key: "rank" }, { label: "Problem", key: "name" }, { label: "Rating", key: "rating" }, { label: "Chance", render: (row) => percent(row.success_probability) }, { label: "Open", render: (row) => row.url ? <a href={row.url} target="_blank" rel="noreferrer">View ↗</a> : "—" }]} rows={plan.items} />
  </div>;
}

function KnowledgeSummary({ knowledge }) {
  if (!knowledge) return <EmptyState title="No knowledge lookup">The advisor did not need additional reference material for this request.</EmptyState>;
  return <div className="tab-content"><div className="answer-box"><div className="card-eyebrow">QUESTION</div><p>{knowledge.question}</p></div><MarkdownText text={knowledge.answer} /><Citations citations={knowledge.citations} /></div>;
}

function Trace({ steps = [], calls = [] }) {
  return <div className="tab-content">
    {steps.length > 0 && <><div className="card-eyebrow">PLANNED BY THE ADVISOR</div><div className="timeline">{steps.map((step, i) => <div className="timeline-item" key={`${step.tool}-${i}`}><span className="timeline-number">{i + 1}</span><div><b>{step.title || step.tool}</b><small>{step.reason || step.tool}</small></div></div>)}</div></>}
    <div className="card-eyebrow trace-label">EXECUTED STEPS</div>
    <DataTable columns={[{ label: "Step", key: "step" }, { label: "Tool", key: "tool" }, { label: "Input", key: "input_summary" }, { label: "Outcome", key: "output_summary" }, { label: "Status", render: (row) => <Badge tone={row.status === "ok" ? "green" : "red"}>{row.status}</Badge> }, { label: "Time", render: (row) => `${row.duration_ms ?? 0} ms` }]} rows={calls} empty="No tool calls were recorded." />
  </div>;
}

function Report({ report }) {
  if (!report) return <EmptyState title="No report generated">Enable “Practice report” when generating a session.</EmptyState>;
  return <div className="tab-content"><div className="report-actions"><div><div className="card-eyebrow">PRACTICE NOTES</div><h3>{report.title}</h3></div><a className="button secondary" href={`data:text/markdown;charset=utf-8,${encodeURIComponent(report.markdown || "")}`} download={`practice_report_${report.report_id}.md`}>↓ Download Markdown</a></div><MarkdownText text={report.markdown} /></div>;
}

function MarkdownText({ text }) {
  return <div className="markdown-text">{text || "No summary is available."}</div>;
}

function Citations({ citations = [] }) {
  if (!citations.length) return <p className="muted">No citations returned.</p>;
  return <div className="citation-list"><div className="card-eyebrow">SOURCES</div>{citations.map((citation) => <a className="citation-item" key={citation.index} href={citation.source_url} target="_blank" rel="noreferrer"><span className="citation-index">[{citation.index}]</span><span><b>{citation.title}</b><small>{citation.section} · {citation.license || "Source"} · relevance {Number(citation.score || 0).toFixed(2)}</small></span><span className="external-arrow">↗</span></a>)}</div>;
}

function Knowledge() {
  const [question, setQuestion] = useState(SAMPLE_QUESTIONS[0]);
  const [tag, setTag] = useState("");
  const [topK, setTopK] = useState(5);
  const [useLlm, setUseLlm] = useState(true);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const loadHistory = useCallback(async () => {
    try { setHistory((await get("/rag/history", { limit: 8 })).items || []); } catch { setHistory([]); }
  }, []);
  useEffect(() => { loadHistory(); }, [loadHistory]);

  async function ask(event) {
    event.preventDefault();
    setBusy(true); setError("");
    try {
      setResult(await post("/rag/query", { question, top_k: Number(topK), tag: tag || null, use_llm: useLlm }));
      loadHistory();
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  return <>
    <PageHeading eyebrow="GROUNDED ALGORITHM KNOWLEDGE" title="Ask the knowledge base" description="Get focused explanations grounded in CP-Algorithms and curated competitive programming guides." />
    <div className="knowledge-layout">
      <div className="knowledge-main">
        <Card className="question-card">
          <CardTitle eyebrow="YOUR QUESTION" title="What are you working through?" />
          <div className="sample-questions">{SAMPLE_QUESTIONS.map((sample, i) => <button key={sample} onClick={() => setQuestion(sample)} className={question === sample ? "sample-chip selected" : "sample-chip"}><span>0{i + 1}</span>{sample}</button>)}</div>
          <form onSubmit={ask}><Field label="Ask a question"><textarea className="input textarea question-input" rows="4" value={question} onChange={(e) => setQuestion(e.target.value)} minLength="3" maxLength="2000" placeholder="For example: When is Dijkstra's algorithm appropriate?" /></Field>
            <div className="field-row knowledge-options"><Field label="Topic boost"><TagSelect optional value={tag} onChange={setTag} /></Field><Field label={`Sources to retrieve · ${topK}`}><input className="range-input" type="range" min="1" max="8" value={topK} onChange={(e) => setTopK(e.target.value)} /></Field>
              <label className="check-option llm-option"><input type="checkbox" checked={useLlm} onChange={(e) => setUseLlm(e.target.checked)} /><span>Use Gemini</span></label></div>
            {error && <Notice>{error}</Notice>}
            <Button type="submit" disabled={busy || question.trim().length < 3}>{busy ? <><span className="spinner light" /> Searching sources…</> : <>Search and explain <span>→</span></>}</Button>
          </form>
        </Card>
        {busy && <Card><Loading>Retrieving relevant passages…</Loading></Card>}
        {result && <Card className="answer-card"><div className="answer-top"><CardTitle eyebrow="GROUNDED ANSWER" title="Here's the idea" /><div className="answer-badges"><Badge tone={result.grounded ? "green" : "red"}>{result.grounded ? "Grounded" : "Not grounded"}</Badge><Badge tone={result.llm_mode === "gemini" ? "blue" : "amber"}>{result.llm_mode}</Badge><Badge>{result.latency_ms} ms</Badge></div></div>
          {result.abstained && <Notice tone="warning">This question is outside the indexed knowledge. The answer may be limited.</Notice>}
          <MarkdownText text={result.answer} /><Citations citations={result.citations} />
          {result.retrieved?.length > 0 && <details className="retrieved-details"><summary>Retrieved passages ({result.retrieved.length})</summary><div className="passage-list">{result.retrieved.map((passage, i) => <article className="passage" key={passage.chunk_id}><b>{i + 1}. {passage.title} <small>· {passage.section} · {Number(passage.score).toFixed(2)}</small></b><p>{passage.text}</p><a href={passage.source_url} target="_blank" rel="noreferrer">Open source ↗</a></article>)}</div></details>}
          <details className="raw-details"><summary>Raw JSON response</summary><pre>{JSON.stringify(result, null, 2)}</pre></details>
        </Card>}
      </div>
      <aside className="knowledge-aside"><Card><CardTitle eyebrow="YOUR LIBRARY" title="Recent questions" aside={<button className="text-button" onClick={loadHistory}>↻</button>} />
        {history.length ? <div className="recent-list">{history.map((item) => <button className="recent-item" key={item.query_id} onClick={() => setQuestion(item.question)}><span className="recent-icon">⌕</span><span><b>{item.question}</b><small>{formatDate(item.created_at)}</small></span><span>›</span></button>)}</div> : <EmptyState icon="⌕" title="A clean slate">Your recent questions will appear here.</EmptyState>}
      </Card><div className="source-note"><span>✧</span><b>Answers with receipts.</b><p>Each response links to source passages so you can keep learning beyond the summary.</p></div></aside>
    </div>
  </>;
}

function Predict() {
  const [form, setForm] = useState({ userRating: 1800, problemRating: 1900, tag: "dp", tagRate: .42, attempts: 35, overallRate: .61, handle: "", persist: true });
  const [result, setResult] = useState(null);
  const [recent, setRecent] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const update = (key, value) => setForm((current) => ({ ...current, [key]: value }));
  const loadRecent = useCallback(async () => {
    try { setRecent((await get("/predictions", { limit: 10 })).items || []); } catch { setRecent([]); }
  }, []);
  useEffect(() => { loadRecent(); }, [loadRecent]);

  async function predict(event) {
    event.preventDefault(); setBusy(true); setError("");
    try {
      const data = await post("/predict", {
        user_rating: Number(form.userRating), problem_rating: Number(form.problemRating), tag: form.tag,
        user_tag_acceptance_rate: Number(form.tagRate), user_tag_attempt_count: Number(form.attempts),
        user_overall_acceptance_rate: Number(form.overallRate), handle: form.handle.trim() || null,
        persist: form.persist, source: "frontend",
      });
      setResult(data); loadRecent();
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }
  const probability = Number(result?.success_probability || 0);
  const recommendTone = result?.recommendation === "Suitable" ? "green" : result?.recommendation === "Challenging" ? "amber" : result?.recommendation === "Too Difficult" ? "red" : "blue";

  return <>
    <PageHeading eyebrow="MODEL-POWERED DIFFICULTY MATCH" title="Problem predictor" description="Estimate your chance of solving a problem before you commit to it. Tune the learner and problem context below." />
    <div className="predict-layout">
      <Card className="predict-form-card"><CardTitle eyebrow="PREDICTION INPUTS" title="Set the context" />
        <form onSubmit={predict}>
          <div className="field-row"><Field label="Your Codeforces rating"><TextInput type="number" min="0" max="4500" step="50" value={form.userRating} onChange={(e) => update("userRating", e.target.value)} /></Field><Field label="Problem rating"><TextInput type="number" min="0" max="4500" step="50" value={form.problemRating} onChange={(e) => update("problemRating", e.target.value)} /></Field></div>
          <Field label="Algorithm topic"><TagSelect value={form.tag} onChange={(v) => update("tag", v)} /></Field>
          <div className="range-field-wrap"><label className="range-label"><span>Acceptance on this topic</span><b>{Number(form.tagRate).toFixed(2)}</b></label><input className="range-input" type="range" min="0" max="1" step=".01" value={form.tagRate} onChange={(e) => update("tagRate", e.target.value)} /></div>
          <Field label="Attempts on this topic"><TextInput type="number" min="0" max="5000" value={form.attempts} onChange={(e) => update("attempts", e.target.value)} /></Field>
          <div className="range-field-wrap"><label className="range-label"><span>Overall acceptance rate</span><b>{Number(form.overallRate).toFixed(2)}</b></label><input className="range-input" type="range" min="0" max="1" step=".01" value={form.overallRate} onChange={(e) => update("overallRate", e.target.value)} /></div>
          <Field label="Codeforces handle" hint="Optional · enriches with stored learner profile"><TextInput value={form.handle} onChange={(e) => update("handle", e.target.value)} placeholder="e.g. tourist" /></Field>
          <label className="check-option"><input type="checkbox" checked={form.persist} onChange={(e) => update("persist", e.target.checked)} /><span>Save prediction to history</span></label>
          {error && <Notice>{error}</Notice>}<Button type="submit" disabled={busy} className="full-button">{busy ? "Scoring…" : "Estimate solve probability →"}</Button>
        </form>
      </Card>
      <div className="predict-result-column">
        <Card className={`prediction-result ${result ? "has-result" : ""}`}>
          <div className="result-orb"><span>YOUR ESTIMATED CHANCE</span><b>{result ? percent(probability) : "—"}</b><ProgressBar value={probability} /></div>
          {result ? <><div className="result-verdict"><Badge tone={recommendTone}>{result.recommendation}</Badge><Badge tone={result.confidence === "High" ? "green" : result.confidence === "Medium" ? "amber" : "red"}>{result.confidence} confidence</Badge></div>
            <p className="result-explainer">{probability >= .65 ? "This looks like a strong fit for your current level." : probability >= .4 ? "A worthwhile stretch — expect to learn from the attempt." : "This one may be a steep climb right now. Consider building up first."}</p>
            <div className="result-meta-grid"><div><span>MODEL VERSION</span><b>{result.model_version}</b></div><div><span>COLD START</span><b>{result.cold_start ? "Yes" : "No"}</b></div></div>
            {result.warnings?.map((warning) => <Notice tone="warning" key={warning}>{warning}</Notice>)}
            <details className="raw-details"><summary>Features and full response</summary><pre>{JSON.stringify(result, null, 2)}</pre></details>
          </> : <div className="result-placeholder"><span>◉</span><b>Your model result will appear here.</b><p>Predictions are estimates from historical data, not guarantees.</p></div>}
        </Card>
        <Card className="recent-predictions"><CardTitle eyebrow="PREDICTION HISTORY" title="Recent estimates" aside={<button className="text-button" onClick={loadRecent}>↻</button>} />
          <DataTable columns={[{ label: "When", render: (row) => formatDate(row.created_at) }, { label: "Problem", render: (row) => `${row.input?.problem_rating ?? "—"} · ${row.input?.tag ?? "—"}` }, { label: "Chance", render: (row) => percent(row.result?.success_probability) }, { label: "Fit", render: (row) => row.result?.recommendation || "—" }]} rows={recent} empty="Saved predictions will show up here." />
        </Card>
      </div>
    </div>
  </>;
}

function History() {
  const [tab, setTab] = useState("runs");
  const [runs, setRuns] = useState([]);
  const [plans, setPlans] = useState(null);
  const [plansUser, setPlansUser] = useState("tourist");
  const [reports, setReports] = useState([]);
  const [selectedReport, setSelectedReport] = useState(null);
  const [feedback, setFeedback] = useState([]);
  const [detail, setDetail] = useState(null);
  const [feedbackForm, setFeedbackForm] = useState({ user_id: "tourist", plan_id: "", rating: 4, comment: "" });
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  const loadRuns = useCallback(async () => { try { setRuns((await get("/history", { limit: 30 })).runs || []); } catch (e) { setError(e.message); } }, []);
  const loadReports = useCallback(async () => { try { const data = await get("/reports", { limit: 30 }); setReports(data.reports || []); } catch (e) { setError(e.message); } }, []);
  const loadFeedback = useCallback(async () => { try { setFeedback((await get("/feedback", { limit: 20 })).items || []); } catch (e) { setError(e.message); } }, []);
  useEffect(() => {
    if (tab === "runs") loadRuns();
    if (tab === "reports") loadReports();
    if (tab === "feedback") loadFeedback();
  }, [tab, loadRuns, loadReports, loadFeedback]);

  async function loadPlans(event) {
    event?.preventDefault(); setError("");
    try { setPlans(await get(`/plans/${encodeURIComponent(plansUser.trim() || "guest")}`)); }
    catch (e) { setError(e.message); }
  }
  async function inspectRun(runId) {
    setError(""); setDetail(null);
    try { setDetail(await get(`/history/${encodeURIComponent(runId)}`)); }
    catch (e) { setError(e.message); }
  }
  async function inspectReport(reportId) {
    setError(""); setSelectedReport(null);
    try { setSelectedReport(await get(`/reports/${encodeURIComponent(reportId)}`)); }
    catch (e) { setError(e.message); }
  }
  async function submitFeedback(event) {
    event.preventDefault(); setError(""); setSuccess("");
    try {
      const data = await post("/feedback", { ...feedbackForm, user_id: feedbackForm.user_id.trim() || "guest", plan_id: feedbackForm.plan_id.trim() || null, rating: Number(feedbackForm.rating), comment: feedbackForm.comment || null });
      setSuccess(`Feedback saved · ${data.feedback_id}`); loadFeedback();
    } catch (e) { setError(e.message); }
  }

  return <>
    <PageHeading eyebrow="YOUR LEARNING HISTORY" title="Plans & history" description="Pick up where you left off. Review previous sessions, saved plans, practice reports and feedback." />
    <div className="tabs-line page-tabs">{[["runs", "Advisor sessions"], ["plans", "Study plans"], ["reports", "Practice reports"], ["feedback", "Feedback"]].map(([id, label]) => <button key={id} className={tab === id ? "tab active" : "tab"} onClick={() => { setTab(id); setError(""); }}>{label}</button>)}</div>
    {error && <Notice>{error}</Notice>}{success && <Notice tone="success">{success}</Notice>}
    {tab === "runs" && <Card><CardTitle eyebrow="RECENT ACTIVITY" title="Advisor sessions" aside={<button className="text-button" onClick={loadRuns}>↻ Refresh</button>} />
      <DataTable columns={[{ label: "Date", render: (row) => formatDate(row.created_at) }, { label: "Learner", key: "user_id" }, { label: "Focus", render: (row) => tagLabel(row.target_tag) }, { label: "Rating", key: "rating" }, { label: "Top match", key: "top_recommendation" }, { label: "Chance", render: (row) => percent(row.top_probability) }, { label: "Mode", key: "llm_mode" }, { label: "", render: (row) => <button className="table-action" onClick={() => inspectRun(row.run_id)}>Inspect ↗</button> }]} rows={runs} empty="No advisor sessions yet. Generate a study plan to get started." />
      {detail && <div className="detail-panel"><div className="detail-heading"><div><div className="card-eyebrow">SESSION DETAIL</div><h3>{detail.user_context?.display_tag || tagLabel(detail.user_context?.target_tag)} · {detail.run_id}</h3></div><button className="text-button" onClick={() => setDetail(null)}>Close ×</button></div><MarkdownText text={detail.answer} /><Trace steps={detail.plan_steps} calls={detail.tool_calls} /><details className="raw-details"><summary>Full stored session</summary><pre>{JSON.stringify(detail, null, 2)}</pre></details></div>}
    </Card>}
    {tab === "plans" && <Card><CardTitle eyebrow="SAVED BY YOUR ADVISOR" title="Study plans" />
      <form className="plans-search" onSubmit={loadPlans}><Field label="User ID or Codeforces handle"><TextInput value={plansUser} onChange={(e) => setPlansUser(e.target.value)} placeholder="e.g. tourist" /></Field><Button type="submit">Load plans →</Button></form>
      {plans && <>{plans.plans?.length ? <><div className="inline-note">{plans.count} plan(s) for {plans.user_id}</div><div className="plan-list">{plans.plans.map((plan) => <details className="saved-plan" key={plan.plan_id}><summary><span><b>{plan.title}</b><small>{formatDate(plan.created_at)} · {tagLabel(plan.target_tag)}</small></span><Badge tone="blue">{plan.daily_problems} / day</Badge></summary><pre>{JSON.stringify(plan, null, 2)}</pre></details>)}</div></> : <EmptyState title="No saved plans for this learner">Try another user ID or generate a new plan.</EmptyState>}</>}
    </Card>}
    {tab === "reports" && <Card><CardTitle eyebrow="YOUR PRACTICE NOTES" title="Practice reports" />
      {reports.length ? <div className="report-library"><div className="report-picker">{reports.map((report) => <button key={report.report_id} onClick={() => inspectReport(report.report_id)} className={selectedReport?.report_id === report.report_id ? "report-item selected" : "report-item"}><span className="report-icon">▤</span><span><b>{report.title}</b><small>{formatDate(report.created_at)}</small></span><span>›</span></button>)}</div>
        <div className="report-preview">{selectedReport ? <Report report={selectedReport} /> : <EmptyState title="Choose a report">Select a report to read or download it.</EmptyState>}</div></div> : <EmptyState title="No reports yet">Enable report generation when building your next study plan.</EmptyState>}
    </Card>}
    {tab === "feedback" && <div className="feedback-layout"><Card><CardTitle eyebrow="HELP US GET BETTER" title="Share feedback" /><form onSubmit={submitFeedback}>
      <Field label="User ID"><TextInput value={feedbackForm.user_id} onChange={(e) => setFeedbackForm({ ...feedbackForm, user_id: e.target.value })} /></Field>
      <Field label="Plan ID (optional)"><TextInput value={feedbackForm.plan_id} onChange={(e) => setFeedbackForm({ ...feedbackForm, plan_id: e.target.value })} placeholder="Link feedback to a plan" /></Field>
      <Field label={`Your rating · ${feedbackForm.rating} / 5`}><input className="range-input" type="range" min="1" max="5" value={feedbackForm.rating} onChange={(e) => setFeedbackForm({ ...feedbackForm, rating: e.target.value })} /></Field>
      <Field label="What worked, or what could be better?"><textarea className="input textarea" rows="4" maxLength="2000" value={feedbackForm.comment} onChange={(e) => setFeedbackForm({ ...feedbackForm, comment: e.target.value })} /></Field><Button type="submit">Send feedback →</Button>
    </form></Card><Card><CardTitle eyebrow="RECENT NOTES" title="Learner feedback" aside={<button className="text-button" onClick={loadFeedback}>↻</button>} /><DataTable columns={[{ label: "Date", render: (item) => formatDate(item.created_at) }, { label: "Learner", key: "user_id" }, { label: "Rating", render: (item) => "★".repeat(item.rating || 0) }, { label: "Comment", key: "comment" }]} rows={feedback} empty="Feedback entries will appear here." /></Card></div>}
  </>;
}

function Insights() {
  const [summary, setSummary] = useState(null);
  const [evaluation, setEvaluation] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    let alive = true;
    Promise.all([get("/insights/summary"), get("/rag/evaluation"), get("/rag/documents")])
      .then(([insights, evalData, docs]) => { if (alive) { setSummary(insights); setEvaluation(evalData); setDocuments(docs.documents || []); } })
      .catch((e) => { if (alive) setError(e.message); })
      .finally(() => { if (alive) setLoading(false); });
    return () => { alive = false; };
  }, []);
  if (loading) return <><PageHeading eyebrow="THE NUMBERS BEHIND THE PRACTICE" title="Model insights" description="A clear view of the dataset, model selection and knowledge-base evaluation." /><Card><Loading>Loading project insights…</Loading></Card></>;
  const dataset = summary?.dataset || {};
  const model = summary?.chosen_model || {};
  const evaluationColumns = [
    { label: "ID", key: "id" },
    {
      label: "Question",
      render: (row) => <span className="eval-question">{row.question}<small>{row.type} · {tagLabel(row.tag)}</small></span>,
    },
    {
      label: "Source documents",
      render: (row) => <span className="eval-sources"><span><b>Expected</b>{(row.expected_docs || []).join(", ") || "—"}</span><span><b>Retrieved</b>{(row.retrieved_top3_docs || []).join(", ") || "—"}</span></span>,
    },
    { label: "P@3", render: (row) => percent(row.precision_at_3) },
    {
      label: "Result",
      render: (row) => <span className="eval-outcome"><Badge tone={row.hit_at_3 ? "green" : "red"}>{row.hit_at_3 ? "Hit" : "Miss"}</Badge><small>{row.abstained ? "Abstained" : row.grounded ? "Grounded" : "Not grounded"}</small></span>,
    },
  ];
  return <>
    <PageHeading eyebrow="THE NUMBERS BEHIND THE PRACTICE" title="Model insights" description="A clear view of the dataset, model selection and knowledge-base evaluation." />
    {error && <Notice>{error}</Notice>}
    {!summary?.available ? <Card><EmptyState icon="▥" title="Insights aren't available yet">{summary?.message || "Generate the analysis artifacts to see model insights."}</EmptyState></Card> : <>
      <div className="metric-grid insights-metrics">
        <Metric label="TRAINING RECORDS" value={Number(dataset.records || 0).toLocaleString()} note="Curated learner–problem pairs" />
        <Metric label="LEARNERS" value={Number(dataset.users || 0).toLocaleString()} note="Competitive programming profiles" />
        <Metric label="PROBLEMS" value={Number(dataset.problems || 0).toLocaleString()} note="Rated problems in the catalog" />
        <Metric label="KNOWLEDGE CHUNKS" value={Number(summary.rag?.chunks || 0).toLocaleString()} note="Indexed reference passages" />
      </div>
      <div className="insights-grid">
        <Card className="model-card"><CardTitle eyebrow="MODEL SELECTION" title="Chosen model" /><div className="model-name">{model.model_name || "Not available"}</div><p className="muted">{model.selection_rule}</p>
          {model.test_metrics && <div className="model-metrics">{Object.entries(model.test_metrics).map(([key, value]) => <div key={key}><span>{key.replaceAll("_", " ")}</span><b>{typeof value === "number" ? value.toFixed(3) : value}</b></div>)}</div>}
          {model.best_params && <details className="raw-details"><summary>Best parameters</summary><pre>{JSON.stringify(model.best_params, null, 2)}</pre></details>}
        </Card>
        <Card className="comparison-card"><CardTitle eyebrow="MODEL COMPARISON" title="Validation results" /><DataTable columns={(summary.model_comparison?.[0] ? Object.keys(summary.model_comparison[0]).map((key) => ({ label: key.replaceAll("_", " "), key })) : [])} rows={summary.model_comparison} empty="No comparison results found." /></Card>
      </div>
      <Card className="figures-card"><CardTitle eyebrow="EXPLORATORY ANALYSIS" title="A closer look at the data" /><div className="figure-grid">{(summary.figures || []).map((figure) => <figure key={figure.file}><img src={`${API_BASE}/insights/figures/${encodeURIComponent(figure.file)}`} alt={figure.caption || figure.file} loading="lazy" /><figcaption>{figure.caption || figure.file}</figcaption></figure>)}</div></Card>
      <div className="insights-grid insights-stack">
        <Card className="rag-evaluation-card"><CardTitle eyebrow="RETRIEVAL QUALITY" title="RAG evaluation" />{evaluation?.available ? <><div className="eval-stats">{Object.entries(evaluation).filter(([key, value]) => key !== "available" && key !== "per_question" && typeof value !== "object").map(([key, value]) => <div key={key}><span>{key.replaceAll("_", " ")}</span><b>{typeof value === "number" ? (value <= 1 ? percent(value) : value) : String(value)}</b></div>)}</div>{evaluation.per_question && <DataTable columns={evaluationColumns} rows={evaluation.per_question} empty="No per-question evaluation data." />}</> : <EmptyState title="No evaluation available">{evaluation?.message || "Run the RAG evaluation to see retrieval results."}</EmptyState>}</Card>
        <Card><CardTitle eyebrow="REFERENCE COLLECTION" title="Knowledge documents" /><DataTable columns={[{ label: "Document", key: "title" }, { label: "Chunks", key: "chunks" }, { label: "License", key: "license" }, { label: "Source", render: (doc) => <a href={doc.source_url} target="_blank" rel="noreferrer">Open ↗</a> }]} rows={documents} empty="No indexed documents found." /></Card>
      </div>
    </>}
  </>;
}

function Metric({ label, value, note }) {
  return <div className="metric-card"><span>{label}</span><b>{value}</b><small>{note}</small></div>;
}

function About() {
  const endpoints = [
    ["GET", "/health", "Service and dependency status"], ["POST", "/predict", "Predict solve probability"],
    ["POST", "/rag/query", "Grounded algorithm Q&A"], ["POST", "/agent/chat", "Run the study advisor"],
    ["GET", "/history", "Browse previous advisor runs"], ["GET", "/plans/{user_id}", "Load saved study plans"],
    ["POST", "/feedback", "Send learner feedback"], ["GET", "/insights/summary", "Explore model insights"],
  ];
  return <>
    <PageHeading eyebrow="ABOUT THIS PROJECT" title="A better way to practice." description="CP Advisor combines machine learning, retrieval-augmented generation and a tool-using agent to help competitive programmers make each practice session count." />
    <div className="about-hero"><div><h2>Practice with purpose.<br /><span>Improve with evidence.</span></h2><p>Recommendations are matched to your current profile. Explanations stay connected to trusted algorithm references, so every session has a clear next step.</p></div><div className="about-graphic"><span className="about-ring ring-a" /><span className="about-ring ring-b" /><b>CP</b><i>✦</i><small>LEARN · SOLVE · GROW</small></div></div>
    <div className="feature-grid">
      {[["01", "Prediction model", "Estimates solve probability for each learner–problem pair using historical competitive programming data."], ["02", "Knowledge retrieval", "Finds relevant passages from CP-Algorithms and curated guides, with citations you can follow."], ["03", "Study agent", "Plans its work, predicts candidate difficulty, retrieves guidance and can save a weekly practice plan."], ["04", "Learning history", "Keeps plans, reports and feedback together so progress is easy to review."]].map(([number, title, description]) => <Card className="feature-card" key={number}><span className="feature-number">{number}</span><h3>{title}</h3><p>{description}</p></Card>)}
    </div>
    <Card className="api-card"><CardTitle eyebrow="FOR DEVELOPERS" title="Backend API" aside={<a className="button secondary" href={`${API_BASE}/docs`} target="_blank" rel="noreferrer">Open Swagger ↗</a>} /><p className="muted">FastAPI powers the app. Explore the interactive API documentation or call these core endpoints.</p>
      <div className="endpoint-list">{endpoints.map(([method, path, description]) => <div className="endpoint-row" key={path}><code className={`method ${method.toLowerCase()}`}>{method}</code><code className="endpoint-path">{path}</code><span>{description}</span></div>)}</div>
    </Card>
  </>;
}

export default App;
