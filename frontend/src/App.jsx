import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity, ArrowUpRight, BarChart3, Bot, CheckCircle2, CircleAlert,
  Clock3, FileVideo, Gauge, Goal, LoaderCircle, Send, ShieldCheck,
  Sparkles, UploadCloud, Users, Video, X
} from 'lucide-react';
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer,
  Tooltip, XAxis, YAxis
} from 'recharts';

const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '');
const TEAM_COLORS = { 0: '#57c7ff', 1: '#ff6ea8' };

async function api(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.detail || `Request failed (${response.status})`);
  return payload;
}
const fmt = (value, digits = 1) => value == null || Number.isNaN(Number(value)) ? '—' : Number(value).toLocaleString(undefined, { maximumFractionDigits: digits });
const seconds = (value) => `${fmt(value, 1)}s`;

function Pill({ children, tone = 'neutral' }) { return <span className={`pill pill-${tone}`}>{children}</span>; }
function MetricCard({ label, value, detail, icon: Icon, accent = 'cyan' }) {
  return <div className="metric-card">
    <div className={`metric-icon ${accent}`}><Icon size={18} /></div>
    <div className="metric-copy"><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>
  </div>;
}

function PitchHeatmap({ teamData, teamId }) {
  const heat = teamData?.heatmap;
  if (!heat?.counts?.length) return <div className="empty-state">Heatmap unavailable.</div>;
  const rows = heat.rows, cols = heat.columns;
  const values = heat.counts.flat();
  const max = Math.max(1, ...values);
  const palette = TEAM_COLORS[teamId];
  const pitchW = 720, pitchH = 410, padding = 22;
  const cellW = (pitchW - padding * 2) / cols;
  const cellH = (pitchH - padding * 2) / rows;
  return <div className="pitch-frame">
    <svg viewBox={`0 0 ${pitchW} ${pitchH}`} role="img" aria-label={`Team ${teamId} player observation heatmap`}>
      <defs><linearGradient id={`grass-${teamId}`} x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stopColor="#103d35"/><stop offset="100%" stopColor="#0c302c"/></linearGradient></defs>
      <rect x="0" y="0" width={pitchW} height={pitchH} rx="12" fill={`url(#grass-${teamId})`} />
      {Array.from({length: 6}, (_, i) => <rect key={`stripe-${i}`} x={padding + i * ((pitchW - 2*padding)/6)} y={padding} width={(pitchW - 2*padding)/12} height={pitchH-2*padding} fill="#ffffff" opacity=".025" />)}
      <rect x={padding} y={padding} width={pitchW-2*padding} height={pitchH-2*padding} fill="none" stroke="#b4d7c9" strokeWidth="2" opacity=".9" />
      <line x1={pitchW/2} y1={padding} x2={pitchW/2} y2={pitchH-padding} stroke="#b4d7c9" strokeWidth="1.5" opacity=".7" />
      <circle cx={pitchW/2} cy={pitchH/2} r="50" fill="none" stroke="#b4d7c9" strokeWidth="1.5" opacity=".7" />
      <rect x={padding} y={pitchH*.27} width="87" height={pitchH*.46} fill="none" stroke="#b4d7c9" opacity=".55" />
      <rect x={pitchW-padding-87} y={pitchH*.27} width="87" height={pitchH*.46} fill="none" stroke="#b4d7c9" opacity=".55" />
      {heat.counts.map((row, r) => row.map((value, c) => {
        const alpha = value === 0 ? 0 : .08 + .76 * Math.sqrt(value/max);
        return <rect key={`${r}-${c}`} x={padding+c*cellW+1} y={padding+r*cellH+1} width={cellW-2} height={cellH-2} rx="3" fill={palette} opacity={alpha}><title>{`Row ${r+1}, column ${c+1}: ${value} observations`}</title></rect>;
      }))}
    </svg>
    <div className="pitch-caption"><span><i style={{background: palette}} /> Higher observation count</span><span>{rows} × {cols} zones · raw observations</span></div>
  </div>;
}

function UploadPanel({ onJobCreated, busy, recentJobs = [], onSelectJob }) {
  const [file, setFile] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState('');
  const inputRef = useRef(null);
  async function upload() {
    if (!file || busy) return;
    setError('');
    try {
      const form = new FormData(); form.append('file', file);
      const job = await api('/api/jobs', { method: 'POST', body: form });
      onJobCreated(job.job_id);
    } catch (e) { setError(e.message); }
  }
  function choose(f) {
    if (!f) return;
    setError('');
    const allowed = /\.(mp4|mov|avi|mkv|webm|m4v)$/i.test(f.name);
    if (!allowed) { setFile(null); setError('Choose an MP4, MOV, AVI, MKV, WEBM, or M4V video.'); return; }
    setFile(f);
  }
  return <section className="upload-shell">
    <div className="section-kicker"><span className="live-dot" /> ANALYSE A CLIP</div>
    <h1>Turn match footage into <em>football intelligence.</em></h1>
    <p className="hero-sub">Upload a clip or match half. Long videos use a lower sampling rate to keep local processing feasible. Your computer-vision pipeline tracks players and the ball, maps positions to the pitch, and builds structured match data for your analytics dashboard and AI assistant.</p>
    <div className={`dropzone ${dragging ? 'dropzone-active' : ''}`} onDragOver={e => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={e => { e.preventDefault(); setDragging(false); choose(e.dataTransfer.files?.[0]); }}>
      <div className="upload-emblem"><UploadCloud size={28} /></div>
      <strong>{file ? file.name : 'Drop your football clip here'}</strong>
      <span>{file ? `${(file.size/1024/1024).toFixed(1)} MB · ready to process` : 'or browse files from your device'}</span>
      <button className="button-secondary" onClick={() => inputRef.current?.click()} type="button">Browse video</button>
      <input ref={inputRef} hidden type="file" accept="video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm,.m4v" onChange={e => choose(e.target.files?.[0])} />
    </div>
    <div className="upload-meta"><span><Clock3 size={14} /> Up to 90 minutes · adaptive sampling</span><span><ShieldCheck size={14} /> SQLite job history</span><span><FileVideo size={14} /> Structured JSON exports</span></div>
    {error && <div className="error-note"><CircleAlert size={16}/>{error}</div>}
    <button className="button-primary upload-submit" disabled={!file || busy} onClick={upload}>{busy ? <><LoaderCircle className="spin" size={17}/> Uploading…</> : <>Analyse video <ArrowUpRight size={17}/></>}</button>
    <div className="pipeline-preview">
      <div><span className="step-number">01</span><strong>Perception</strong><small>Roboflow models · ByteTrack · team clustering</small></div>
      <div><span className="step-number">02</span><strong>Pitch mapping</strong><small>Keypoints · homography · track history</small></div>
      <div><span className="step-number">03</span><strong>Insights</strong><small>Shape · possession estimates · event candidates</small></div>
    </div>
    {recentJobs.length > 0 && <section className="recent-analyses"><div className="mini-heading">Recent analyses</div>{recentJobs.slice(0,6).map(item => <button className="recent-analysis" key={item.job_id} onClick={() => onSelectJob?.(item.job_id)}><span className="recent-analysis-icon"><FileVideo size={16}/></span><span className="recent-analysis-copy"><b>{item.original_filename || item.job_id.slice(0,8)}</b><small>{item.status} · {new Date(item.created_at).toLocaleString()}</small></span><span className={`recent-dot ${item.status}`} /></button>)}</section>}
  </section>;
}

function ProcessingPanel({ job }) {
  return <div className="processing-screen">
    <div className="processing-orbit"><Activity size={34}/></div>
    <Pill tone="cyan">{job?.status === 'queued' ? 'Queued' : 'Processing'}</Pill>
    <h2>{job?.message || 'Preparing your clip…'}</h2>
    <p className="muted">The pipeline samples frames in chronological order, batches team embeddings, reuses track labels and periodically refreshes pitch mapping. Long matches use a lower sampling rate; a 45-minute half can still take a long time on a laptop GPU.</p>
    <div className="progress-wrap"><div className="progress-head"><span>{job?.stage?.replaceAll('_', ' ') || 'starting'}</span><b>{job?.progress ?? 0}%</b></div><div className="progress-track"><span style={{width: `${job?.progress ?? 0}%`}} /></div></div>
    <div className="processing-stages">
      {[['training_teams','Train team classifier'],['analyse_frames','Analyze sampled frames'],['extracting_json','Save structured JSON'],['postprocessing','Normalize tracks & metrics'],['analytics','Build dashboard analytics']].map(([key,label],i) => {
        const active = job?.stage === key;
        const done = (job?.progress ?? 0) >= [23,50,54,75,95][i];
        return <div className={`processing-step ${active ? 'active' : ''} ${done ? 'done' : ''}`} key={key}><span>{done ? <CheckCircle2 size={16}/> : i+1}</span>{label}</div>;
      })}
    </div>
  </div>;
}

function TeamPanel({ analytics, teamId, setTeamId }) {
  const team = analytics.teams?.[`team_${teamId}`];
  const zones = (team?.most_occupied_zones || []).map(item => ({ name: item.zone.replaceAll('_',' '), value: item.observations }));
  return <div className="panel">
    <div className="panel-head"><div><div className="panel-eyebrow">SPATIAL ANALYSIS</div><h3>Team positioning</h3></div><div className="segmented"><button className={teamId===0?'selected':''} onClick={() => setTeamId(0)}>Team 0</button><button className={teamId===1?'selected':''} onClick={() => setTeamId(1)}>Team 1</button></div></div>
    <PitchHeatmap teamData={team} teamId={teamId}/>
    <div className="team-facts">
      <div><span>Assigned tracks</span><strong>{fmt(team?.player_tracks,0)}</strong></div>
      <div><span>Observations</span><strong>{fmt(team?.player_observations,0)}</strong></div>
      <div><span>Mean centre · X</span><strong>{fmt(team?.average_team_position?.x_percent_of_pitch)}%</strong></div>
      <div><span>Mean centre · Y</span><strong>{fmt(team?.average_team_position?.y_percent_of_pitch)}%</strong></div>
    </div>
    <div className="zone-list"><div className="mini-heading">Most observed pitch zones</div>{zones.map((z,i)=><div className="zone-row" key={z.name}><span>{String(i+1).padStart(2,'0')}</span><label>{z.name}</label><div className="zone-bar"><i style={{width:`${Math.max(3, z.value/Math.max(1,...zones.map(x=>x.value))*100)}%`,background:TEAM_COLORS[teamId]}} /></div><b>{fmt(z.value,0)}</b></div>)}</div>
    <p className="chart-footnote">Heatmap intensity counts player observations; it is not time-normalized and does not prove possession or dominance.</p>
  </div>;
}

function TimelinePanel({ analytics }) {
  const data = (analytics.timeline || []).map(t => ({
    time: `${fmt(t.start_seconds,0)}s`,
    team0: t.team_0?.average_position?.x_percent_of_pitch ?? null,
    team1: t.team_1?.average_position?.x_percent_of_pitch ?? null,
  }));
  return <div className="panel">
    <div className="panel-head"><div><div className="panel-eyebrow">MATCH FLOW</div><h3>Team position timeline</h3></div><Pill>5-second windows</Pill></div>
    <div className="chart-box"><ResponsiveContainer width="100%" height={245}><LineChart data={data} margin={{top:10,right:16,left:0,bottom:0}}><CartesianGrid strokeDasharray="3 3" stroke="#253247"/><XAxis dataKey="time" stroke="#8292ab" tickLine={false} axisLine={false}/><YAxis domain={[0,100]} stroke="#8292ab" tickLine={false} axisLine={false} tickFormatter={v=>`${v}%`}/><Tooltip contentStyle={{background:'#101a2a',border:'1px solid #2c3b50',borderRadius:12,color:'#f6f8fb'}}/><Legend/><Line type="monotone" dataKey="team0" name="Team 0 X position" stroke={TEAM_COLORS[0]} strokeWidth={2.5} dot={{r:3}} connectNulls/><Line type="monotone" dataKey="team1" name="Team 1 X position" stroke={TEAM_COLORS[1]} strokeWidth={2.5} dot={{r:3}} connectNulls/></LineChart></ResponsiveContainer></div>
    <p className="chart-footnote">X position is a coordinate percentage, not an attack-direction metric. Pitch orientation has not been validated.</p>
  </div>;
}

function BallPanel({ analytics }) {
  const ball = analytics.ball_analytics || {};
  const data = (ball.trajectory || []).map(p => ({time: p.timestamp, x:p.x, y:p.y, confidence:p.confidence}));
  return <div className="panel">
    <div className="panel-head"><div><div className="panel-eyebrow">BALL TRACKING</div><h3>Ball trajectory</h3></div><Pill tone="amber">Scale unverified</Pill></div>
    <div className="ball-stats"><div><span>Detected frames</span><strong>{fmt(ball.detected_frames,0)}</strong></div><div><span>Missing frames</span><strong>{fmt(ball.missing_frames,0)}</strong></div><div><span>Mean confidence</span><strong>{fmt(ball.mean_confidence,3)}</strong></div></div>
    <div className="chart-box"><ResponsiveContainer width="100%" height={218}><LineChart data={data} margin={{top:8,right:16,left:0,bottom:0}}><CartesianGrid strokeDasharray="3 3" stroke="#253247"/><XAxis dataKey="time" type="number" domain={['dataMin','dataMax']} stroke="#8292ab" tickLine={false} axisLine={false} tickFormatter={v=>`${v}s`}/><YAxis stroke="#8292ab" tickLine={false} axisLine={false}/><Tooltip labelFormatter={v=>`Timestamp ${v}s`} contentStyle={{background:'#101a2a',border:'1px solid #2c3b50',borderRadius:12,color:'#f6f8fb'}}/><Legend/><Line type="monotone" dataKey="x" name="Ball X coordinate" stroke="#82e2b7" strokeWidth={2} dot={false} connectNulls={false}/><Line type="monotone" dataKey="y" name="Ball Y coordinate" stroke="#ffcb6b" strokeWidth={2} dot={false} connectNulls={false}/></LineChart></ResponsiveContainer></div>
    <p className="chart-footnote">The chart shows source pitch-coordinate units. Missing detections create gaps; this is not a physical speed or distance chart.</p>
  </div>;
}

function PlayerTable({ analytics }) {
  const [teamFilter, setTeamFilter] = useState('all');
  const [search, setSearch] = useState('');
  const [sort, setSort] = useState('observations');
  const rows = useMemo(() => (analytics.players || []).filter(p => teamFilter==='all' || String(p.team)===teamFilter || (teamFilter==='unassigned' && p.team == null)).filter(p => String(p.track_id).includes(search.trim())).sort((a,b) => Number(b[sort] ?? b.valid_coordinate_observations ?? 0)-Number(a[sort] ?? a.valid_coordinate_observations ?? 0)), [analytics,teamFilter,search,sort]);
  return <div className="panel">
    <div className="panel-head"><div><div className="panel-eyebrow">TRACK-LEVEL DETAILS</div><h3>Player tracker</h3></div><span className="count-chip">{rows.length} tracks</span></div>
    <div className="table-tools"><div className="search-wrap"><input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Find track ID…" aria-label="Find track ID"/></div><select value={teamFilter} onChange={e=>setTeamFilter(e.target.value)} aria-label="Filter by team"><option value="all">All teams</option><option value="0">Team 0</option><option value="1">Team 1</option><option value="unassigned">Unassigned</option></select><select value={sort} onChange={e=>setSort(e.target.value)} aria-label="Sort players"><option value="observations">Sort: observations</option><option value="track_span_seconds">Sort: time visible</option><option value="valid_coordinate_observations">Sort: valid points</option></select></div>
    <div className="table-scroll"><table><thead><tr><th>Track</th><th>Team</th><th>Observations</th><th>Visible</th><th>Average pitch position</th><th>Movement proxy*</th></tr></thead><tbody>
      {rows.map(p=><tr key={p.track_id}><td><b>#{p.track_id}</b></td><td><span className={`team-label ${p.team===0?'team-blue':p.team===1?'team-pink':'team-muted'}`}>{p.team===0?'Team 0':p.team===1?'Team 1':'Unassigned'}</span></td><td>{fmt(p.observations,0)}</td><td>{seconds(p.track_span_seconds)}</td><td>{p.average_position ? `${fmt(p.average_position.x_percent_of_pitch)}%, ${fmt(p.average_position.y_percent_of_pitch)}%` : '—'}</td><td>{fmt(p.movement_proxy?.observed_path_length_coordinate_units,0)} units</td></tr>)}
      {!rows.length && <tr><td colSpan="6" className="no-rows">No tracks match your filter.</td></tr>}
    </tbody></table></div>
    {analytics.tracking_quality && <p className="chart-footnote">Tracking quality: {fmt(analytics.tracking_quality.tracks_under_1_second,0)} IDs under 1 second ({fmt(analytics.tracking_quality.tracks_under_1_second_pct,1)}%). This is a fragmentation proxy, not a measured identity-switch count.</p>}
    <p className="chart-footnote">*Movement proxy is an experimental coordinate-unit value. Do not interpret it as metres or verified distance covered.</p>
  </div>;
}

function ChatPanel({ jobId }) {
  const [messages, setMessages] = useState([{role:'assistant',content:'I can answer questions about the processed clip, tracked players, team positions, heatmaps and ball-detection quality. I will flag metrics the current pipeline cannot reliably calculate.'}]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [mode, setMode] = useState(null);
  const endRef = useRef(null);
  useEffect(()=>{endRef.current?.scrollIntoView({behavior:'smooth',block:'end'});},[messages,loading]);
  async function send(text = input) {
    const question = text.trim(); if (!question || loading) return;
    const next = [...messages,{role:'user',content:question}]; setMessages(next); setInput(''); setLoading(true);
    try {
      const data = await api(`/api/jobs/${jobId}/chat`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,history:next.slice(0,-1).slice(-8)})});
      setMode(data.mode); setMessages(m=>[...m,{role:'assistant',content:data.answer}]);
    } catch(e) { setMessages(m=>[...m,{role:'assistant',content:`I couldn't answer that: ${e.message}`}]); }
    finally { setLoading(false); }
  }
  return <div className="panel chat-panel">
    <div className="panel-head"><div><div className="panel-eyebrow">MATCH Q&A</div><h3><Bot size={19}/> Ask the analyst</h3></div><Pill tone={mode==='groq'?'green':'cyan'}>{mode==='groq'?'Groq AI enabled':'Data-grounded'}</Pill></div>
    <div className="chat-suggestions">{['Summarise this clip','Compare Team 0 and Team 1','How reliable is ball tracking?'].map(s=><button key={s} onClick={()=>send(s)} disabled={loading}>{s}</button>)}</div>
    <div className="chat-messages">{messages.map((m,i)=><div key={i} className={`chat-message ${m.role}`}><div className="chat-avatar">{m.role==='assistant'?<Sparkles size={14}/>:<Users size={14}/>}</div><div className="chat-bubble">{m.content}</div></div>)}{loading&&<div className="chat-message assistant"><div className="chat-avatar"><Bot size={14}/></div><div className="chat-bubble typing"><i/><i/><i/></div></div>}<div ref={endRef}/></div>
    {mode==='metrics_fallback' && <div className="chat-mode-note">Metrics-only mode. Add GROQ_API_KEY to backend/.env for flexible natural-language answers.</div>}
    <form className="chat-input-row" onSubmit={e=>{e.preventDefault();send();}}><input value={input} onChange={e=>setInput(e.target.value)} placeholder="Ask about this match…" maxLength={2000}/><button className="send-button" type="submit" disabled={!input.trim()||loading}><Send size={17}/></button></form>
  </div>;
}

function AdvancedPanel({ analytics }) {
  const advanced = analytics.advanced || {};
  const possession = advanced.possession || {};
  const events = advanced.events || {};
  const spatial = advanced.spatial_control_proxy || {};
  const pressure = advanced.pressure_proximity_proxy || {};
  const physical = advanced.physical_movement || {};
  const shape = advanced.team_shape_timeline || [];
  const physicalPlayers = physical.players || [];
  const passEvents = events.candidate_passes || [];
  const turnoverEvents = events.candidate_turnovers || [];
  const shotEvents = events.shots_and_xg || {};
  const playerControl = advanced.player_control_time || [];
  const ballCarries = advanced.ball_carries || {};
  const ballZones = advanced.ball_zone_occupancy || {};
  const playerZoneTransitions = advanced.player_zone_transitions || {};
  const passingNetwork = events.passing_network_edges || [];
  const transitions = events.transitions || {};
  const ballMotion = advanced.ball_motion || {};
  const zoneOccupancy = advanced.team_zone_occupancy || {};
  const metricStatus = advanced.status_manifest || [];
  return <div className="advanced-page">
    <div className="advanced-intro"><div><div className="panel-eyebrow">ADVANCED METRICS</div><h2>Football insights beyond tracking</h2><p>Estimates use {fmt(analytics.source?.processing_fps, 1)} sampled FPS and unverified pitch coordinates, so rapid events may occur between observations.</p></div><Pill tone="amber">Experimental estimates</Pill></div>
    <div className="metrics-grid advanced-metrics-grid">
      <MetricCard label="Team 0 estimated control" value={possession.team_0_possession_pct_of_assigned_time == null ? '—' : `${fmt(possession.team_0_possession_pct_of_assigned_time)}%`} detail={`${fmt(possession.team_0_controlled_seconds_estimate)}s estimated control`} icon={Activity} accent="cyan" />
      <MetricCard label="Team 1 estimated control" value={possession.team_1_possession_pct_of_assigned_time == null ? '—' : `${fmt(possession.team_1_possession_pct_of_assigned_time)}%`} detail={`${fmt(possession.team_1_controlled_seconds_estimate)}s estimated control`} icon={Activity} accent="pink" />
      <MetricCard label="Pass candidates" value={fmt(events.candidate_pass_count,0)} detail="Not confirmed passes" icon={Users} accent="green" />
      <MetricCard label="Shot-like candidates" value={fmt(shotEvents.candidate_shot_count,0)} detail="Not confirmed shots" icon={Goal} accent="amber" />
    </div>
    <div className="content-grid two-col">
      <div className="panel"><div className="panel-head"><div><div className="panel-eyebrow">POSSESSION ESTIMATE</div><h3>Ball-to-player proximity</h3></div><Pill tone="amber">Heuristic</Pill></div>
        <div className="possession-bars">
          <div className="possession-row"><span>Team 0</span><div className="possession-track"><i className="team0-fill" style={{width:`${Math.max(0,Math.min(100,possession.team_0_possession_pct_of_assigned_time||0))}%`}} /></div><b>{possession.team_0_possession_pct_of_assigned_time == null ? '—' : `${fmt(possession.team_0_possession_pct_of_assigned_time)}%`}</b></div>
          <div className="possession-row"><span>Team 1</span><div className="possession-track"><i className="team1-fill" style={{width:`${Math.max(0,Math.min(100,possession.team_1_possession_pct_of_assigned_time||0))}%`}} /></div><b>{possession.team_1_possession_pct_of_assigned_time == null ? '—' : `${fmt(possession.team_1_possession_pct_of_assigned_time)}%`}</b></div>
        </div>
        <div className="advanced-facts"><div><span>Unknown time</span><b>{fmt(possession.unknown_or_unassigned_seconds_estimate)}s</b></div><div><span>Ownership sample coverage</span><b>{fmt(advanced.quality?.possession_estimate_coverage_pct)}%</b></div><div><span>Ball detected samples</span><b>{fmt(possession.observations_with_ball_detected,0)}</b></div></div>
        {possession.status === 'insufficient_coverage' && <p className="chart-footnote">Percentage withheld because ball detection or assigned-control coverage is insufficient. Estimated controlled seconds are not ground-truth possession.</p>}
        <p className="chart-footnote">{possession.caveat || 'Proximity is not proof of possession. Adjust POSSESSION_DISTANCE_UNITS only after calibrating the pitch.'}</p>
      </div>
      <div className="panel"><div className="panel-head"><div><div className="panel-eyebrow">SPATIAL CONTROL</div><h3>Geometric reach estimate</h3></div><Pill tone="amber">Not possession</Pill></div>
        <div className="control-score-grid"><div><span className="control-dot team0-dot"/><small>Team 0 grid share</small><strong>{spatial.team_0_area_share_pct == null ? '—' : `${fmt(spatial.team_0_area_share_pct)}%`}</strong></div><div><span className="control-dot team1-dot"/><small>Team 1 grid share</small><strong>{spatial.team_1_area_share_pct == null ? '—' : `${fmt(spatial.team_1_area_share_pct)}%`}</strong></div></div>
        <div className="advanced-facts"><div><span>Geometry samples</span><b>{fmt(spatial.sampled_frames,0)}</b></div><div><span>Near-opponent samples</span><b>{fmt(pressure.samples_with_opponent_within_threshold,0)}</b></div><div><span>Mean nearest opponent</span><b>{fmt(pressure.mean_nearest_opponent_distance_units,0)} units</b></div></div>
        <p className="chart-footnote">Area share comes from a coarse nearest-player grid. Proximity is not proof of pressing or tactical dominance.</p>
      </div>
    </div>
    <div className="content-grid two-col">
      <div className="panel"><div className="panel-head"><div><div className="panel-eyebrow">EVENT CANDIDATES</div><h3>Passes, turnovers & shots</h3></div><Pill tone="amber">Needs validation</Pill></div>
        <div className="advanced-facts"><div><span>Potential passes</span><b>{fmt(events.candidate_pass_count,0)}</b></div><div><span>Potential turnovers</span><b>{fmt(events.candidate_turnover_count,0)}</b></div><div><span>Confirmed goals</span><b>Not available</b></div><div><span>xG</span><b>Needs trained model</b></div></div>
        {passEvents.length > 0 ? <div className="event-list">{passEvents.slice(0,8).map((e,i)=><div className="event-row" key={`p-${i}`}><span>{seconds(e.timestamp_seconds)}</span><b>Team {e.team}</b><span>Track {e.from_track_id} → {e.to_track_id}</span><Pill tone="neutral">Low confidence</Pill></div>)}</div> : <p className="empty-inline">No pass candidates met the current distance/time heuristics.</p>}
        {(shotEvents.candidate_shots || []).slice(0,4).map((e,i)=><div className="event-row" key={`s-${i}`}><span>{seconds(e.timestamp_seconds)}</span><b>Shot-like motion</b><span>{e.reason}</span></div>)}
        <p className="chart-footnote">These are motion/proximity candidates only. Use manually labelled clips to train and evaluate confirmed pass, shot, goal and xG models.</p>
      </div>
      <div className="panel"><div className="panel-head"><div><div className="panel-eyebrow">PLAYER LOAD</div><h3>Movement and sprint distance</h3></div><Pill tone={physical.pitch_scale_validated ? 'green' : 'amber'}>{physical.pitch_scale_validated ? 'Calibrated flag enabled' : 'Calibration required'}</Pill></div>
        {!physical.pitch_scale_validated ? <div className="calibration-notice"><Gauge size={24}/><div><b>Physical metrics are disabled by default</b><p>{physical.reason || 'Validate pitch homography against known field dimensions first.'}</p><code>PITCH_SCALE_VALIDATED=true</code></div></div> : <><div className="advanced-facts"><div><span>Pitch length</span><b>{fmt(physical.pitch_length_meters)} m</b></div><div><span>Pitch width</span><b>{fmt(physical.pitch_width_meters)} m</b></div></div><div className="event-list">{physicalPlayers.slice().sort((a,b)=>(b.observed_distance_m||0)-(a.observed_distance_m||0)).slice(0,8).map((p,i)=><div className="event-row" key={p.track_id}><span>#{p.track_id}</span><b>Team {p.team ?? '?'}</b><span>{fmt(p.observed_distance_m)} m · sprint {fmt(p.sprint_distance_m_proxy)} m</span></div>)}</div></>}
        <p className="chart-footnote">Even with calibration enabled, movement estimates remain sensitive to identity switches, jitter and missing detections.</p>
      </div>
    </div>
    <div className="panel"><div className="panel-head"><div><div className="panel-eyebrow">TEAM SHAPE</div><h3>Five-second shape timeline</h3></div><Pill>Shape descriptors, not formation labels</Pill></div>
      <div className="table-wrap"><table className="advanced-table"><thead><tr><th>Window</th><th>Team</th><th>Distinct track IDs</th><th>Position observations</th><th>Mean detections / sample</th><th>Length spread</th><th>Width spread</th><th>Compactness</th><th>Hull area</th><th>Mean track IDs by X third</th></tr></thead><tbody>{shape.flatMap((w,i)=>[0,1].map(teamId=>{const s=w[`team_${teamId}`]||{};return <tr key={`${i}-${teamId}`}><td>{fmt(w.start_seconds,0)}–{fmt(w.end_seconds,0)}s</td><td><span className={`table-team-dot team${teamId}-dot`}/>Team {teamId}</td><td>{fmt(s.distinct_track_ids_observed,0)}</td><td>{fmt(s.player_observations,0)}</td><td>{fmt(s.mean_players_per_sample,1)}</td><td>{fmt(s.longitudinal_span_pct)}%</td><td>{fmt(s.lateral_span_pct)}%</td><td>{fmt(s.compactness_index_0_100)}</td><td>{fmt(s.convex_hull_area_pct)}%</td><td>{(s.players_by_longitudinal_third||[]).join(' / ')}</td></tr>;}))}</tbody></table></div>
      <p className="chart-footnote">Pitch axis orientation is not calibrated to attacking direction; formation labels are intentionally omitted.</p>
    </div>
    <div className="content-grid two-col">
      <div className="panel"><div className="panel-head"><div><div className="panel-eyebrow">BALL MOTION</div><h3>Trajectory movement proxies</h3></div><Pill tone="amber">Coordinate units</Pill></div>
        <div className="advanced-facts"><div><span>Trajectory points</span><b>{fmt(ballMotion.trajectory_points,0)}</b></div><div><span>Accepted segments</span><b>{fmt(ballMotion.accepted_segments,0)}</b></div><div><span>Skipped gaps</span><b>{fmt(ballMotion.skipped_segments_due_to_gap_or_time,0)}</b></div><div><span>Direction-change candidates</span><b>{fmt(ballMotion.direction_change_candidates_45deg,0)}</b></div><div><span>Path length</span><b>{fmt(ballMotion.path_length_coordinate_units,0)} units</b></div><div><span>Max normalized pitch rate</span><b>{fmt(ballMotion.max_normalized_pitch_rate_per_second,4)}/s</b></div></div>
        <p className="chart-footnote">Rates are normalized by the pitch-coordinate dimensions. They are not physical ball speed, metres, confirmed passes or proof of attack direction.</p>
      </div>
      <div className="panel"><div className="panel-head"><div><div className="panel-eyebrow">PLAYER CONTROL ESTIMATE</div><h3>Estimated on-ball time</h3></div><Pill tone="amber">Proximity heuristic</Pill></div>
        {playerControl.length ? <div className="table-wrap"><table className="advanced-table"><thead><tr><th>Track</th><th>Team</th><th>Estimated seconds</th><th>Share of assigned time</th></tr></thead><tbody>{playerControl.slice(0,12).map(p=><tr key={p.track_id}><td>#{p.track_id}</td><td>Team {p.team ?? '?'}</td><td>{fmt(p.estimated_control_seconds)}s</td><td>{fmt(p.share_of_assigned_control_pct)}%</td></tr>)}</tbody></table></div> : <p className="empty-inline">No player ownership estimates were produced. Check ball detection coverage and the possession distance threshold.</p>}
        <p className="chart-footnote">Nearest-player-to-ball estimates only; the system does not verify actual ball contact.</p>
      </div>
    </div>
    <div className="content-grid two-col">
      {[0,1].map(teamId=>{const z=(zoneOccupancy[`team_${teamId}`]||{}).zones||[];return <div className="panel" key={teamId}><div className="panel-head"><div><div className="panel-eyebrow">ZONE OCCUPANCY</div><h3>Team {teamId} observation zones</h3></div><Pill>Spatial counts</Pill></div>{z.slice(0,8).map((item,i)=><div className="zone-count-row" key={item.zone}><span>{item.zone.replaceAll('_',' ')}</span><div className="mini-track"><i style={{width:`${Math.min(100,item.observation_share_pct||0)}%`,background:TEAM_COLORS[teamId]}}/></div><b>{fmt(item.observation_share_pct)}%</b><small>{fmt(item.observations,0)} obs · {fmt(item.distinct_sample_timestamps,0)} sample times</small></div>)}<p className="chart-footnote">Frequency of observed player positions only; not possession or territory control.</p></div>;})}
    </div>
    <div className="content-grid two-col">
      <div className="panel"><div className="panel-head"><div><div className="panel-eyebrow">PASSING NETWORK</div><h3>Most repeated candidate links</h3></div><Pill tone="amber">Unconfirmed</Pill></div>
        {passingNetwork.length ? <div className="table-wrap"><table className="advanced-table"><thead><tr><th>From</th><th>To</th><th>Team</th><th>Candidate count</th></tr></thead><tbody>{passingNetwork.slice(0,12).map((edge,i)=><tr key={`${edge.from_track_id}-${edge.to_track_id}-${i}`}><td>#{edge.from_track_id}</td><td>#{edge.to_track_id}</td><td>Team {edge.team}</td><td>{fmt(edge.candidate_pass_count,0)}</td></tr>)}</tbody></table></div> : <p className="empty-inline">No repeated candidate links. Sampling gaps and missed ball detections can hide links.</p>}
        <p className="chart-footnote">These links come from heuristic ownership changes and ball displacement, not a confirmed pass classifier.</p>
      </div>
      <div className="panel"><div className="panel-head"><div><div className="panel-eyebrow">TRANSITION CANDIDATES</div><h3>Possible possession changes</h3></div><Pill tone="amber">Heuristic</Pill></div>
        <div className="advanced-facts"><div><span>Candidate transitions</span><b>{fmt(transitions.candidate_transition_count,0)}</b></div><div><span>Team 0 → Team 1</span><b>{fmt(transitions.by_team_change?.team_0_to_team_1,0)}</b></div><div><span>Team 1 → Team 0</span><b>{fmt(transitions.by_team_change?.team_1_to_team_0,0)}</b></div><div><span>Mean ball displacement</span><b>{fmt(transitions.mean_ball_displacement_units,0)} units</b></div></div>
        <p className="chart-footnote">Do not interpret these as verified turnovers, counter-attacks or defensive actions.</p>
      </div>
    </div>
    <div className="content-grid two-col">
      <div className="panel"><div className="panel-head"><div><div className="panel-eyebrow">BALL CARRY CANDIDATES</div><h3>Possible sustained on-ball movement</h3></div><Pill tone="amber">Low confidence</Pill></div>
        <div className="advanced-facts"><div><span>Candidate carries</span><b>{fmt(ballCarries.candidate_carry_count,0)}</b></div><div><span>Dribble metric</span><b>Not classified separately</b></div></div>
        {(ballCarries.candidate_carries || []).slice(0,8).map((item,i)=><div className="event-row" key={`carry-${i}`}><span>{seconds(item.timestamp_start_seconds)}–{seconds(item.timestamp_end_seconds)}</span><b>Track #{item.track_id}</b><span>Team {item.team} · {fmt(item.ball_displacement_units,0)} units</span></div>)}
        {!(ballCarries.candidate_carries || []).length && <p className="empty-inline">No carries met the coordinate-displacement heuristic in this clip.</p>}
        <p className="chart-footnote">This tracks same-player nearest-ball estimates across consecutive samples. It does not confirm contact or dribbling skill.</p>
      </div>
      <div className="panel"><div className="panel-head"><div><div className="panel-eyebrow">BALL ZONES</div><h3>Where the ball was observed</h3></div><Pill>Detected samples only</Pill></div>
        <div className="advanced-facts"><div><span>Observed ball points</span><b>{fmt(ballZones.observed_ball_points,0)}</b></div><div><span>X-third crossings</span><b>{fmt(ballZones.x_third_crossing_candidates,0)}</b></div></div>
        {(ballZones.zones || []).slice(0,8).map((item,i)=><div className="zone-count-row" key={item.zone}><span>{item.zone.replaceAll('_',' ')}</span><div className="mini-track"><i style={{width:`${Math.min(100,item.share_of_observed_ball_points_pct||0)}%`,background:'#f6c967'}}/></div><b>{fmt(item.share_of_observed_ball_points_pct)}%</b><small>{fmt(item.observations,0)} detections</small></div>)}
        <p className="chart-footnote">Missing ball detections bias this chart. Zone changes do not tell us which team attacked toward which goal.</p>
      </div>
    </div>
    <div className="content-grid two-col">
      {[0,1].map(teamId=>{const t=(playerZoneTransitions.teams||{})[`team_${teamId}`]||{};return <div className="panel" key={`zone-transitions-${teamId}`}><div className="panel-head"><div><div className="panel-eyebrow">PLAYER ZONE TRANSITIONS</div><h3>Team {teamId} movement between zones</h3></div><Pill>Track-derived</Pill></div><div className="advanced-facts"><div><span>Transition candidates</span><b>{fmt(t.total_zone_transition_candidates,0)}</b></div><div><span>Sample gaps skipped</span><b>{fmt(playerZoneTransitions.skipped_track_segments_due_to_time_gap,0)}</b></div></div>{(t.top_transitions||[]).slice(0,6).map((item,i)=><div className="zone-count-row" key={`${item.from_zone}-${item.to_zone}`}><span>{item.from_zone.replaceAll('_',' ')} → {item.to_zone.replaceAll('_',' ')}</span><div className="mini-track"><i style={{width:`${Math.min(100,(item.count/Math.max(1,t.total_zone_transition_candidates))*100)}%`,background:TEAM_COLORS[teamId]}}/></div><b>{fmt(item.count,0)}</b></div>)}<p className="chart-footnote">Counts positional grid-cell changes in player trajectories, not passes or tactical intent.</p></div>;})}
    </div>
    <div className="panel"><div className="panel-head"><div><div className="panel-eyebrow">METRIC CATALOG</div><h3>What is and isn't supported</h3></div><Pill>Explicit status</Pill></div>
      <div className="metric-status-grid">{metricStatus.map((item)=><div className="metric-status-card" key={item.key}><div><b>{item.label}</b><Pill tone={item.status==='disabled_until_calibrated'||item.status==='requires_trained_event_model'?'amber':item.status==='candidate_only'||item.status==='experimental'||item.status==='proximity_proxy'||item.status==='geometric_proxy'?'amber':'green'}>{item.status.replaceAll('_',' ')}</Pill></div><p>{item.note}</p></div>)}</div>
      <p className="chart-footnote">Confirmed pass/shot/goal detection, xG and standard formation labels need labelled data and trained/evaluated models. This bundle reports candidates, not fabricated ground truth.</p>
    </div>
  </div>;
}

function PerformancePanel({ diagnostics }) {
  if (!diagnostics) return <div className="panel"><div className="panel-head"><div><div className="panel-eyebrow">RUNTIME DIAGNOSTICS</div><h3>GPU and processing profile</h3></div><Pill>Not available</Pill></div><p className="empty-inline">Diagnostics were not generated for this older job.</p></div>;
  const device = diagnostics.device || {};
  const phase = diagnostics.phase_timings_seconds || {};
  const profile = diagnostics.sampled_pipeline_profile || {};
  const gpuLabel = device.torch_cuda_available ? (device.gpu_name || 'CUDA device available') : 'PyTorch CUDA not active';
  return <div className="panel performance-panel"><div className="panel-head"><div><div className="panel-eyebrow">RUNTIME DIAGNOSTICS</div><h3>GPU and processing profile</h3></div><Pill tone={device.torch_cuda_available ? 'green' : 'amber'}>{device.effective_device || 'Unknown device'}</Pill></div>
    <div className="advanced-facts"><div><span>PyTorch CUDA</span><b>{device.torch_cuda_available ? 'Available' : 'Not active'}</b></div><div><span>GPU name</span><b>{device.gpu_name || 'Not detected'}</b></div><div><span>VRAM total</span><b>{device.gpu_memory_total_mb ? `${fmt(device.gpu_memory_total_mb,0)} MB` : '—'}</b></div><div><span>ONNX providers</span><b>{(device.onnxruntime_providers||[]).join(', ') || 'Unknown'}</b></div><div><span>Detector calls</span><b>{fmt(profile.detection_calls,0)}</b></div><div><span>Average detector time</span><b>{fmt(profile.mean_detection_seconds_per_call,3)}s</b></div><div><span>Team embedding time</span><b>{fmt(profile.team_predict_seconds,2)}s</b></div><div><span>Pitch keypoint calls</span><b>{fmt(profile.field_keypoint_calls,0)}</b></div><div><span>Sampled inference</span><b>{fmt(phase.sampled_detection_and_json_seconds,1)}s</b></div><div><span>Meaningful JSON</span><b>{fmt(phase.meaningful_json_seconds,1)}s</b></div><div><span>Analytics generation</span><b>{fmt(phase.analytics_generation_seconds,1)}s</b></div><div><span>Team-cluster training</span><b>{fmt(phase.team_classifier_training_seconds,1)}s</b></div></div>
    {device.warnings?.length > 0 && <div className="warning-list">{device.warnings.map((w,i)=><div key={i}><CircleAlert size={15}/><span>{w}</span></div>)}</div>}
    <p className="chart-footnote">PyTorch CUDA availability proves the classifier can use CUDA, not necessarily that every detector uses it. Check ONNX providers and benchmark the detection timings on your own machine.</p>
  </div>;
}

function Dashboard({ jobId, analytics, status, diagnostics }) {
  const [teamId, setTeamId] = useState(0);
  const [activeTab, setActiveTab] = useState('overview');
  const overview = analytics.overview || {};
  const warnings = analytics.data_quality?.warnings || [];
  const quality = overview.ball_detection_rate_percent >= 90 ? 'good' : overview.ball_detection_rate_percent >= 75 ? 'fair' : 'low';
  return <div className="dashboard-view">
    <header className="dashboard-topbar"><div className="breadcrumbs"><span>Workspace</span><span>/</span><b>Match analysis</b></div><div className="topbar-right"><Pill tone="green"><CheckCircle2 size={12}/> Analysis complete</Pill><Pill tone={diagnostics?.device?.torch_cuda_available ? 'green' : 'amber'}>{diagnostics?.device?.torch_cuda_available ? `GPU: ${diagnostics.device.gpu_name || 'CUDA'}` : 'CPU / GPU not verified'}</Pill><span className="job-id">JOB {jobId.slice(0,8).toUpperCase()}</span></div></header>
    <section className="match-heading"><div><div className="section-kicker"><span className="live-dot"/> MATCH REPORT</div><h1>{status?.original_filename || analytics.source?.video || 'Football clip'}</h1><p>Automated tracking report · {fmt(overview.duration_seconds,1)} seconds · {fmt(analytics.source?.processing_fps,1)} sampled FPS</p></div><div className="heading-actions"><a className="button-secondary link-button" href={`${API_BASE}/api/jobs/${jobId}/files/analytics.json`} download>Export analytics JSON <ArrowUpRight size={15}/></a><a className="button-secondary link-button" href={`${API_BASE}/api/jobs/${jobId}/files/meaningful_match.json`} download>Meaningful data <ArrowUpRight size={15}/></a></div></section>
    <nav className="dashboard-tabs">{[['overview','Overview'],['advanced','Advanced metrics'],['players','Player tracker'],['assistant','AI assistant']].map(([key,label])=><button key={key} className={activeTab===key?'active':''} onClick={()=>setActiveTab(key)}>{label}</button>)}</nav>
    <div className={activeTab==='overview'?'':'hidden-panel'}>
      <div className="metrics-grid">
        <MetricCard label="Player tracks" value={fmt(overview.unique_player_tracks,0)} detail={`${fmt(overview.player_observations,0)} observations`} icon={Users}/>
        <MetricCard label="Team allocation" value={`${fmt(overview.team_0_player_tracks,0)} : ${fmt(overview.team_1_player_tracks,0)}`} detail={`${fmt(overview.unassigned_player_tracks,0)} unassigned tracks`} icon={Activity} accent="pink"/>
        <MetricCard label="Ball detection" value={`${fmt(overview.ball_detection_rate_percent,1)}%`} detail={`${fmt(analytics.ball_analytics?.missing_frames,0)} missing sampled frames`} icon={Goal} accent="amber"/>
        <MetricCard label="Sampled frames" value={fmt(overview.frames_processed,0)} detail={`${fmt(overview.mean_players_per_sampled_frame,1)} players / sampled frame`} icon={Gauge} accent="green"/>
      </div>
      <div className="content-grid two-col"><TeamPanel analytics={analytics} teamId={teamId} setTeamId={setTeamId}/><TimelinePanel analytics={analytics}/></div>
      <div className="content-grid two-col"><BallPanel analytics={analytics}/><div className="panel quality-panel"><div className="panel-head"><div><div className="panel-eyebrow">TRUST & QUALITY</div><h3>Data quality notes</h3></div><Pill tone={quality==='good'?'green':quality==='fair'?'amber':'red'}>{quality==='good'?'Good detection':quality==='fair'?'Review needed':'Low detection'}</Pill></div><div className="quality-score"><div className="quality-score-num">{fmt(overview.ball_detection_rate_percent,1)}<span>%</span></div><div><strong>Ball detection coverage</strong><p>Detection quality affects trajectory continuity and any future possession/event estimates.</p></div></div><div className="warning-list">{warnings.map((w,i)=><div key={i}><CircleAlert size={15}/><span>{w}</span></div>)}</div><div className="quality-foot"><ShieldCheck size={16}/> Possession/pass/shot figures are heuristic candidates. Physical units require validated pitch calibration; xG requires a trained model.</div></div></div>
      <PerformancePanel diagnostics={diagnostics}/>
      <PlayerTable analytics={analytics}/>
    </div>
    {activeTab==='advanced'&&<AdvancedPanel analytics={analytics}/> }
    {activeTab==='players'&&<><PlayerTable analytics={analytics}/><TeamPanel analytics={analytics} teamId={teamId} setTeamId={setTeamId}/></>}
    {activeTab==='assistant'&&<ChatPanel jobId={jobId}/>}
    <footer className="dashboard-footer"><span><span className="live-dot"/> Processed with the notebook's computer-vision pipeline</span><span>Coordinate scale unverified · Treat movement values as experimental</span></footer>
  </div>;
}

export default function App() {
  const [jobId, setJobId] = useState(() => localStorage.getItem('pitchiq.currentJobId') || null);
  const [recentJobs, setRecentJobs] = useState([]);
  const [job, setJob] = useState(null);
  const [analytics, setAnalytics] = useState(null);
  const [diagnostics, setDiagnostics] = useState(null);
  const [globalError, setGlobalError] = useState('');
  const [loadingResult, setLoadingResult] = useState(false);
  const busy = !!job && ['queued','processing'].includes(job.status);
  function selectJob(id) { localStorage.setItem('pitchiq.currentJobId', id); setJobId(id); setJob(null); setAnalytics(null); setDiagnostics(null); setGlobalError(''); }
  function reset() { localStorage.removeItem('pitchiq.currentJobId'); setJobId(null); setJob(null); setAnalytics(null); setDiagnostics(null); setGlobalError(''); }
  useEffect(() => {
    let active = true;
    async function refreshJobs() {
      try { const payload = await api('/api/jobs?limit=30'); if (active) setRecentJobs(payload.jobs || []); }
      catch (e) { /* recent history is a convenience; keep upload usable if it is unavailable */ }
    }
    refreshJobs();
    const event = () => refreshJobs();
    window.addEventListener('focus', event);
    return () => { active = false; window.removeEventListener('focus', event); };
  }, [job?.status]);
  useEffect(() => {
    if (!jobId) return;
    let active = true; let timer;
    async function poll() {
      try {
        const current = await api(`/api/jobs/${jobId}`);
        if (!active) return;
        setJob(current);
        if (current.status === 'completed') {
          setLoadingResult(true);
          const [a,d] = await Promise.all([
            api(`/api/jobs/${jobId}/analytics`),
            api(`/api/jobs/${jobId}/diagnostics`).catch(() => null),
          ]);
          if (active) { setAnalytics(a); setDiagnostics(d); setLoadingResult(false); }
          return;
        }
        if (current.status === 'failed') return;
        timer = setTimeout(poll, 1800);
      } catch(e) { if (active) { setGlobalError(e.message); timer=setTimeout(poll,3000); } }
    }
    poll();
    return () => { active=false; clearTimeout(timer); };
  }, [jobId]);
  return <div className="app-shell">
    <aside className="sidebar"><div className="brand"><div className="brand-mark"><Activity size={21}/></div><div><b>PitchIQ</b><small>SPORTS INTELLIGENCE</small></div></div><div className="sidebar-label">WORKSPACE</div><button className={`side-link ${!jobId?'side-active':''}`} onClick={reset}><BarChart3 size={17}/> New analysis</button><button className="side-link" onClick={()=>jobId&&selectJob(jobId)}><Video size={17}/> Current match</button>{recentJobs.length>0 && <><div className="sidebar-label recent-sidebar-label">RECENT ANALYSES</div>{recentJobs.slice(0,5).map(item=><button key={item.job_id} className={`side-link recent-side-link ${jobId===item.job_id?'side-active':''}`} title={item.original_filename || item.job_id} onClick={()=>selectJob(item.job_id)}><FileVideo size={15}/><span>{(item.original_filename || item.job_id).slice(0,20)}</span><i className={`recent-dot ${item.status}`} /></button>)}</>}<div className="sidebar-bottom"><div className="sidebar-avatar">IA</div><div><b>Intelligent Sports</b><small>Analytics assistant</small></div></div></aside>
    <main className="main-content">
      {globalError && <div className="global-error"><CircleAlert size={17}/>{globalError}<button onClick={()=>setGlobalError('')}><X size={15}/></button></div>}
      {!jobId && <UploadPanel recentJobs={recentJobs} onSelectJob={selectJob} onJobCreated={id=>{selectJob(id);setGlobalError('');}} busy={false}/>}
      {jobId && !job && <ProcessingPanel job={{status:'queued', progress:0, message:'Restoring your saved analysis…'}}/>}
      {jobId && busy && <ProcessingPanel job={job}/>}
      {jobId && job?.status==='failed' && <div className="failed-screen"><div className="failure-icon"><CircleAlert size={28}/></div><Pill tone="red">Processing failed</Pill><h2>We couldn't finish this analysis.</h2><p>{job.error || job.message}</p><p className="muted">Check the backend terminal for the full traceback. Common causes are a missing Roboflow key, unavailable model dependencies, unsupported codec, or model API error.</p><button className="button-primary" onClick={reset}>Try another clip</button></div>}
      {jobId && job?.status==='completed' && loadingResult && <ProcessingPanel job={{...job, message:'Loading your dashboard…', progress:98}}/>}
      {jobId && job?.status==='completed' && analytics && !loadingResult && <Dashboard jobId={jobId} analytics={analytics} status={job} diagnostics={diagnostics}/>}
    </main>
  </div>;
}
