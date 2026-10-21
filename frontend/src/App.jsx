import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity, ArrowUpRight, BarChart3, Bot, CheckCircle2, ChevronDown, ChevronRight,
  Clock3, Compass, Eye, FastForward, FileVideo, Flame, Gauge, Goal, Layers,
  LoaderCircle, Play, Pause, RotateCcw, Send, Shield, Sparkles, Target, UploadCloud, Users, Video, X, Zap
} from 'lucide-react';
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer,
  Tooltip, XAxis, YAxis
} from 'recharts';

const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '');
const TEAM_COLORS = { 0: '#57c7ff', 1: '#ff6ea8' };
const PITCH_W = 12000;
const PITCH_H = 7000;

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
  return (
    <div className="metric-card">
      <div className={`metric-icon ${accent}`}><Icon size={18} /></div>
      <div className="metric-copy">
        <span>{label}</span>
        <strong>{value}</strong>
        <small>{detail}</small>
      </div>
    </div>
  );
}

// Draw standard SVG football pitch
function PitchBackground({ width = 720, height = 420, padding = 20, children }) {
  return (
    <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
      <defs>
        <linearGradient id="tactical-pitch-grad" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#0d261e" />
          <stop offset="100%" stopColor="#081a14" />
        </linearGradient>
      </defs>
      <rect x="0" y="0" width={width} height={height} rx="12" fill="url(#tactical-pitch-grad)" />
      {/* Grass stripes */}
      {Array.from({ length: 6 }, (_, i) => (
        <rect
          key={`stripe-${i}`}
          x={padding + i * ((width - 2 * padding) / 6)}
          y={padding}
          width={(width - 2 * padding) / 12}
          height={height - 2 * padding}
          fill="#ffffff"
          opacity="0.02"
        />
      ))}
      {/* Outer boundary */}
      <rect x={padding} y={padding} width={width - 2 * padding} height={height - 2 * padding} fill="none" stroke="#2e5a48" strokeWidth="2" />
      {/* Halfway line & Center circle */}
      <line x1={width / 2} y1={padding} x2={width / 2} y2={height - padding} stroke="#2e5a48" strokeWidth="1.5" />
      <circle cx={width / 2} cy={height / 2} r={height * 0.18} fill="none" stroke="#2e5a48" strokeWidth="1.5" />
      <circle cx={width / 2} cy={height / 2} r="3" fill="#2e5a48" />
      {/* Left penalty box & goal area */}
      <rect x={padding} y={height * 0.23} width={width * 0.15} height={height * 0.54} fill="none" stroke="#2e5a48" strokeWidth="1.5" />
      <rect x={padding} y={height * 0.36} width={width * 0.055} height={height * 0.28} fill="none" stroke="#2e5a48" strokeWidth="1.5" />
      <circle cx={padding + width * 0.1} cy={height / 2} r="2.5" fill="#2e5a48" />
      {/* Right penalty box & goal area */}
      <rect x={width - padding - width * 0.15} y={height * 0.23} width={width * 0.15} height={height * 0.54} fill="none" stroke="#2e5a48" strokeWidth="1.5" />
      <rect x={width - padding - width * 0.055} y={height * 0.36} width={width * 0.055} height={height * 0.28} fill="none" stroke="#2e5a48" strokeWidth="1.5" />
      <circle cx={width - padding - width * 0.1} cy={height / 2} r="2.5" fill="#2e5a48" />
      {children}
    </svg>
  );
}

// Interactive Pitch Replay component
function PitchReplay({ matchData, ballTrajectory = [], duration = 30, currentTimestamp, onTimestampChange }) {
  const [isPlaying, setIsPlaying] = useState(false);
  const [time, setTime] = useState(currentTimestamp || 0);
  const animRef = useRef(null);
  const lastTimeRef = useRef(null);

  useEffect(() => {
    if (currentTimestamp != null) {
      setTime(currentTimestamp);
    }
  }, [currentTimestamp]);

  useEffect(() => {
    if (!isPlaying) {
      if (animRef.current) cancelAnimationFrame(animRef.current);
      lastTimeRef.current = null;
      return;
    }

    const step = (now) => {
      if (lastTimeRef.current == null) lastTimeRef.current = now;
      const delta = (now - lastTimeRef.current) / 1000;
      lastTimeRef.current = now;

      setTime((prev) => {
        const next = prev + delta;
        if (next >= duration) {
          setIsPlaying(false);
          return duration;
        }
        onTimestampChange?.(next);
        return next;
      });

      animRef.current = requestAnimationFrame(step);
    };

    animRef.current = requestAnimationFrame(step);
    return () => {
      if (animRef.current) cancelAnimationFrame(animRef.current);
    };
  }, [isPlaying, duration, onTimestampChange]);

  // Find players visible closest to `time` (within window)
  const visiblePlayers = useMemo(() => {
    if (!matchData?.players) return [];
    const windowSec = 0.25;
    const result = [];

    for (const player of matchData.players) {
      if (!player.trajectory?.length) continue;
      let closestPt = null;
      let minDiff = Infinity;
      for (const pt of player.trajectory) {
        const diff = Math.abs(pt.timestamp - time);
        if (diff < minDiff && diff <= windowSec) {
          minDiff = diff;
          closestPt = pt;
        }
      }
      if (closestPt) {
        result.push({
          trackId: player.track_id,
          team: closestPt.team ?? player.team,
          x: closestPt.x,
          y: closestPt.y,
        });
      }
    }
    return result;
  }, [matchData, time]);

  // Find ball position at `time`
  const ballPos = useMemo(() => {
    if (!ballTrajectory?.length) return null;
    let closest = null;
    let minDiff = Infinity;
    for (const pt of ballTrajectory) {
      const diff = Math.abs(pt.timestamp - time);
      if (diff < minDiff && diff <= 0.35) {
        minDiff = diff;
        closest = pt;
      }
    }
    return closest;
  }, [ballTrajectory, time]);

  const pitchW = 740;
  const pitchH = 430;
  const pad = 24;

  const toSvgX = (x) => pad + (x / PITCH_W) * (pitchW - 2 * pad);
  const toSvgY = (y) => pad + (y / PITCH_H) * (pitchH - 2 * pad);

  return (
    <div className="pitch-replay">
      <PitchBackground width={pitchW} height={pitchH} padding={pad}>
        {/* Render visible players */}
        {visiblePlayers.map((p) => {
          const cx = toSvgX(p.x);
          const cy = toSvgY(p.y);
          const color = p.team === 0 ? TEAM_COLORS[0] : p.team === 1 ? TEAM_COLORS[1] : '#9ab';
          return (
            <g key={p.trackId} className="player-dot">
              <circle cx={cx} cy={cy} r="7.5" fill={color} stroke="#07120e" strokeWidth="2" opacity="0.95" />
              <text x={cx} y={cy + 3} textAnchor="middle" fill="#06121d" fontSize="7" fontWeight="bold">
                {p.trackId}
              </text>
            </g>
          );
        })}

        {/* Render ball */}
        {ballPos && (
          <g className="ball-marker">
            <circle cx={toSvgX(ballPos.x)} cy={toSvgY(ballPos.y)} r="6" fill="#f6c967" stroke="#ffffff" strokeWidth="2" />
            <circle cx={toSvgX(ballPos.x)} cy={toSvgY(ballPos.y)} r="12" fill="none" stroke="#f6c967" strokeWidth="1" strokeDasharray="2 2" opacity="0.6" />
          </g>
        )}
      </PitchBackground>

      <div className="replay-controls">
        <button
          type="button"
          onClick={() => {
            if (time >= duration) setTime(0);
            setIsPlaying(!isPlaying);
          }}
          title={isPlaying ? 'Pause' : 'Play'}
        >
          {isPlaying ? <Pause size={15} /> : <Play size={15} />}
        </button>
        <button
          type="button"
          onClick={() => {
            setTime(0);
            setIsPlaying(false);
            onTimestampChange?.(0);
          }}
          title="Restart"
        >
          <RotateCcw size={14} />
        </button>
        <input
          type="range"
          min="0"
          max={duration || 30}
          step="0.05"
          value={time}
          onChange={(e) => {
            const val = parseFloat(e.target.value);
            setTime(val);
            onTimestampChange?.(val);
          }}
        />
        <span>{time.toFixed(1)}s / {duration.toFixed(1)}s</span>
      </div>

      <div className="replay-legend">
        <span><i style={{ background: TEAM_COLORS[0] }} /> Team 0 ({visiblePlayers.filter((p) => p.team === 0).length})</span>
        <span><i style={{ background: TEAM_COLORS[1] }} /> Team 1 ({visiblePlayers.filter((p) => p.team === 1).length})</span>
        <span><span className="ball-dot" /> Ball {ballPos ? 'Active' : 'Unobserved'}</span>
      </div>
    </div>
  );
}

// 3x3 Territorial Dominance Grid
function TerritorialGrid({ occupancy, possession }) {
  const t0Zones = occupancy?.team_0?.zones || [];
  const t1Zones = occupancy?.team_1?.zones || [];

  const getZoneObs = (list, name) => list.find((z) => z.zone === name)?.observation_share_pct || 0;

  const zoneNames = [
    ['defensive_third_left', 'defensive_third_center', 'defensive_third_right'],
    ['middle_third_left', 'middle_third_center', 'middle_third_right'],
    ['attacking_third_left', 'attacking_third_center', 'attacking_third_right'],
  ];

  const gridData = [0, 1].map((teamId) => {
    const list = teamId === 0 ? t0Zones : t1Zones;
    return zoneNames.map((row) =>
      row.map((z) => ({
        zone: z,
        val: getZoneObs(list, z),
      }))
    );
  });

  return (
    <div className="territorial-wrapper">
      {[0, 1].map((teamId) => (
        <div key={teamId} className="territorial-grid">
          <div className="tg-title">
            <i style={{ width: 8, height: 8, borderRadius: '50%', background: TEAM_COLORS[teamId], display: 'inline-block' }} />
            Team {teamId} Spatial Dominance (3×3)
          </div>
          <div className="tg-cells">
            {gridData[teamId].flat().map((cell, idx) => {
              const alpha = Math.min(0.85, 0.12 + (cell.val / 25) * 0.73);
              const label = cell.zone.replace('_third', '').replace('_', ' ');
              return (
                <div
                  key={idx}
                  className="tg-cell"
                  style={{
                    background: TEAM_COLORS[teamId],
                    opacity: alpha,
                    color: '#071420',
                  }}
                  title={`${cell.zone}: ${cell.val.toFixed(1)}% share`}
                >
                  <span>{cell.val.toFixed(1)}%</span>
                  <small>{label}</small>
                </div>
              );
            })}
          </div>
          <div className="tg-zone-labels">
            <span>← DEFENSE</span>
            <span>MIDFIELD</span>
            <span>ATTACK →</span>
          </div>
        </div>
      ))}
    </div>
  );
}

// Single Player Trajectory & Heatmap Pitch
function SinglePlayerPitch({ player, pitchW = 720, pitchH = 410, padding = 20 }) {
  if (!player?.trajectory?.length) {
    return (
      <div className="empty-state" style={{ padding: '60px 20px' }}>
        No trajectory coordinates available for Track #{player?.track_id}.
      </div>
    );
  }

  const traj = player.trajectory;
  const toSvgX = (x) => padding + (x / PITCH_W) * (pitchW - 2 * padding);
  const toSvgY = (y) => padding + (y / PITCH_H) * (pitchH - 2 * padding);

  const pathD = traj.reduce((acc, pt, i) => {
    const sx = toSvgX(pt.x);
    const sy = toSvgY(pt.y);
    return i === 0 ? `M ${sx} ${sy}` : `${acc} L ${sx} ${sy}`;
  }, '');

  const startPt = traj[0];
  const endPt = traj[traj.length - 1];
  const teamColor = TEAM_COLORS[player.team] || '#57c7ff';

  return (
    <div className="pitch-frame">
      <PitchBackground width={pitchW} height={pitchH} padding={padding}>
        {/* Trajectory line */}
        <path d={pathD} fill="none" stroke={teamColor} strokeWidth="2.5" strokeOpacity="0.45" strokeDasharray="3 3" />

        {/* Heat dots */}
        {traj.map((pt, i) => (
          <circle
            key={i}
            cx={toSvgX(pt.x)}
            cy={toSvgY(pt.y)}
            r="5"
            fill={teamColor}
            opacity="0.25"
          />
        ))}

        {/* Start Point */}
        <circle cx={toSvgX(startPt.x)} cy={toSvgY(startPt.y)} r="7" fill="#82e2b7" stroke="#061a12" strokeWidth="2" />
        {/* End Point */}
        <circle cx={toSvgX(endPt.x)} cy={toSvgY(endPt.y)} r="7" fill="#ff6e83" stroke="#1f0910" strokeWidth="2" />
      </PitchBackground>
      <div className="pitch-caption">
        <span><i style={{ background: '#82e2b7' }} /> Start: {startPt.timestamp.toFixed(1)}s</span>
        <span><i style={{ background: '#ff6e83' }} /> Finish: {endPt.timestamp.toFixed(1)}s</span>
        <span>{traj.length} observed samples</span>
      </div>
    </div>
  );
}

// Passing Network Pitch
function PassingNetworkPitch({ passingNetwork = [] }) {
  if (!passingNetwork.length) {
    return <div className="empty-state">No candidate passing links recorded.</div>;
  }

  return (
    <div className="passing-network">
      <div className="table-wrap">
        <table className="advanced-table">
          <thead>
            <tr>
              <th>From Track</th>
              <th>To Track</th>
              <th>Team</th>
              <th>Candidate Count</th>
              <th>Connection Type</th>
            </tr>
          </thead>
          <tbody>
            {passingNetwork.slice(0, 15).map((edge, i) => (
              <tr key={i}>
                <td><b>#{edge.from_track_id}</b></td>
                <td><b>#{edge.to_track_id}</b></td>
                <td>
                  <span className={`team-label ${edge.team === 0 ? 'team-blue' : 'team-pink'}`}>
                    Team {edge.team}
                  </span>
                </td>
                <td><b>{edge.candidate_pass_count}</b></td>
                <td>{edge.candidate_pass_count > 2 ? 'Key Link' : 'Support Link'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// Upload Panel
function UploadPanel({ onJobCreated, busy, recentJobs = [], onSelectJob }) {
  const [file, setFile] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState('');
  const inputRef = useRef(null);

  async function upload() {
    if (!file || busy) return;
    setError('');
    try {
      const form = new FormData();
      form.append('file', file);
      const job = await api('/api/jobs', { method: 'POST', body: form });
      onJobCreated(job.job_id);
    } catch (e) {
      setError(e.message);
    }
  }

  function choose(f) {
    if (!f) return;
    setError('');
    const allowed = /\.(mp4|mov|avi|mkv|webm|m4v)$/i.test(f.name);
    if (!allowed) {
      setFile(null);
      setError('Choose an MP4, MOV, AVI, MKV, WEBM, or M4V video.');
      return;
    }
    setFile(f);
  }

  return (
    <section className="upload-shell">
      <div className="section-kicker"><span className="live-dot" /> PRO TACTICAL SUITE</div>
      <h1>Turn match coordinates into <em>tactical intelligence.</em></h1>
      <p className="hero-sub">
        Upload footage to generate coach-level tactical analytics: team compactness, line heights, territorial dominance, pressing intensity, player heatmaps, and automatic key moments detection.
      </p>
      <div
        className={`dropzone ${dragging ? 'dropzone-active' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); choose(e.dataTransfer.files?.[0]); }}
      >
        <div className="upload-emblem"><UploadCloud size={28} /></div>
        <strong>{file ? file.name : 'Drop your match video here'}</strong>
        <span>{file ? `${(file.size / 1024 / 1024).toFixed(1)} MB · ready to process` : 'or browse from your device'}</span>
        <button className="button-secondary" onClick={() => inputRef.current?.click()} type="button">Browse video</button>
        <input ref={inputRef} hidden type="file" accept="video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm,.m4v" onChange={(e) => choose(e.target.files?.[0])} />
      </div>
      <div className="upload-meta">
        <span><Clock3 size={14} /> Full tactical extraction</span>
        <span><Compass size={14} /> Spatial & shape modeling</span>
        <span><Flame size={14} /> High-speed tracking</span>
      </div>
      {error && <div className="global-error" style={{ position: 'static', margin: '14px 0' }}><CircleAlert size={16} />{error}</div>}
      <button className="button-primary upload-submit" disabled={!file || busy} onClick={upload}>
        {busy ? <><LoaderCircle className="spin" size={17} /> Uploading…</> : <>Analyse match <ArrowUpRight size={17} /></>}
      </button>

      {recentJobs.length > 0 && (
        <section className="recent-analyses">
          <div className="mini-heading">Recent match analyses</div>
          {recentJobs.slice(0, 6).map((item) => (
            <button className="recent-analysis" key={item.job_id} onClick={() => onSelectJob?.(item.job_id)}>
              <span className="recent-analysis-icon"><FileVideo size={16} /></span>
              <span className="recent-analysis-copy">
                <b>{item.original_filename || item.job_id.slice(0, 8)}</b>
                <small>{item.status} · {new Date(item.created_at).toLocaleString()}</small>
              </span>
              <span className={`recent-dot ${item.status}`} />
            </button>
          ))}
        </section>
      )}
    </section>
  );
}

// Processing Panel
function ProcessingPanel({ job }) {
  return (
    <div className="processing-screen">
      <div className="processing-orbit"><Activity size={34} /></div>
      <Pill tone="cyan">{job?.status === 'queued' ? 'Queued' : 'Processing'}</Pill>
      <h2>{job?.message || 'Processing match clip…'}</h2>
      <p className="muted">
        Detecting players, ball trajectory, team classification, pitch mapping, and deriving tactical shape and transition matrices.
      </p>
      <div className="progress-wrap">
        <div className="progress-head">
          <span>{job?.stage?.replaceAll('_', ' ') || 'running'}</span>
          <b>{job?.progress ?? 0}%</b>
        </div>
        <div className="progress-track">
          <span style={{ width: `${job?.progress ?? 0}%` }} />
        </div>
      </div>
      <div className="processing-stages">
        {[
          ['training_teams', 'Train team classifier'],
          ['analyse_frames', 'Track players & ball coordinates'],
          ['extracting_json', 'Save pitch mapped coordinates'],
          ['postprocessing', 'Build trajectory & shape matrix'],
          ['analytics', 'Generate tactical analytics'],
        ].map(([key, label], i) => {
          const active = job?.stage === key;
          const done = (job?.progress ?? 0) >= [23, 50, 54, 75, 95][i];
          return (
            <div className={`processing-step ${active ? 'active' : ''} ${done ? 'done' : ''}`} key={key}>
              <span>{done ? <CheckCircle2 size={16} /> : i + 1}</span>
              {label}
            </div>
          );
        })}
      </div>
    </div>
  );
}

// Chat Assistant Panel
function ChatPanel({ jobId }) {
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      content: 'Hello Coach! I can analyze team shape, compactness, pressing intensity, ball progression, individual player positioning, and match flow. What would you like to explore?',
    },
  ]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [mode, setMode] = useState(null);
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, loading]);

  async function send(text = input) {
    const question = text.trim();
    if (!question || loading) return;
    const next = [...messages, { role: 'user', content: question }];
    setMessages(next);
    setInput('');
    setLoading(true);
    try {
      const data = await api(`/api/jobs/${jobId}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, history: next.slice(0, -1).slice(-8) }),
      });
      setMode(data.mode);
      setMessages((m) => [...m, { role: 'assistant', content: data.answer }]);
    } catch (e) {
      setMessages((m) => [...m, { role: 'assistant', content: `Analyst error: ${e.message}` }]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="panel chat-panel" style={{ maxWidth: '1000px', margin: '0 auto' }}>
      <div className="panel-head">
        <div>
          <div className="panel-eyebrow">AI TACTICAL ADVISOR</div>
          <h3><Bot size={19} /> Coach Assistant</h3>
        </div>
        <Pill tone={mode === 'groq' ? 'green' : 'cyan'}>{mode === 'groq' ? 'Groq LLaMA 3.3 Active' : 'Data-Grounded'}</Pill>
      </div>
      <div className="chat-suggestions">
        {[
          'Which team maintained higher compactness?',
          'Analyze transitions and ball progression',
          'Who was the most influential player?',
          'Where were the key overloads detected?',
        ].map((s) => (
          <button key={s} onClick={() => send(s)} disabled={loading}>{s}</button>
        ))}
      </div>
      <div className="chat-messages" style={{ maxHeight: '440px' }}>
        {messages.map((m, i) => (
          <div key={i} className={`chat-message ${m.role}`}>
            <div className="chat-avatar">{m.role === 'assistant' ? <Sparkles size={14} /> : <Users size={14} />}</div>
            <div className="chat-bubble">{m.content}</div>
          </div>
        ))}
        {loading && (
          <div className="chat-message assistant">
            <div className="chat-avatar"><Bot size={14} /></div>
            <div className="chat-bubble typing"><i /><i /><i /></div>
          </div>
        )}
        <div ref={endRef} />
      </div>
      <form className="chat-input-row" onSubmit={(e) => { e.preventDefault(); send(); }}>
        <input value={input} onChange={(e) => setInput(e.target.value)} placeholder="Ask tactical questions about this match…" maxLength={2000} />
        <button className="send-button" type="submit" disabled={!input.trim() || loading}><Send size={17} /></button>
      </form>
    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════
// TAB 1: MATCH OVERVIEW
// ════════════════════════════════════════════════════════════════════════
function TabOverview({ analytics, matchData, onSelectMoment }) {
  const [replayTime, setReplayTime] = useState(0);
  const overview = analytics.overview || {};
  const advanced = analytics.advanced || {};
  const possession = advanced.possession || {};
  const spatial = advanced.spatial_control_proxy || {};
  const duration = overview.duration_seconds || 30;

  const t0Pct = possession.team_0_possession_pct_of_assigned_time ?? 50;
  const t1Pct = possession.team_1_possession_pct_of_assigned_time ?? 50;
  const unassignedPct = Math.max(0, 100 - (t0Pct + t1Pct));

  const shapeTimeline = advanced.team_shape_timeline || [];
  const avgCompactness0 = shapeTimeline.length
    ? shapeTimeline.reduce((acc, w) => acc + (w.team_0?.compactness_index_0_100 || 0), 0) / shapeTimeline.length
    : 50;
  const avgCompactness1 = shapeTimeline.length
    ? shapeTimeline.reduce((acc, w) => acc + (w.team_1?.compactness_index_0_100 || 0), 0) / shapeTimeline.length
    : 50;

  const timelineData = (analytics.timeline || []).map((t) => ({
    time: `${fmt(t.start_seconds, 0)}s`,
    team0X: t.team_0?.average_position?.x_percent_of_pitch ?? null,
    team1X: t.team_1?.average_position?.x_percent_of_pitch ?? null,
  }));

  return (
    <div className="tab-content">
      {/* KPI Cards */}
      <div className="metrics-grid">
        <MetricCard
          label="Possession Breakdown"
          value={`${fmt(t0Pct, 0)}% : ${fmt(t1Pct, 0)}%`}
          detail={`T0 ${fmt(possession.team_0_controlled_seconds_estimate)}s | T1 ${fmt(possession.team_1_controlled_seconds_estimate)}s`}
          icon={Activity}
          accent="cyan"
        />
        <MetricCard
          label="Territorial Control"
          value={`${fmt(spatial.team_0_area_share_pct ?? 50, 0)}% : ${fmt(spatial.team_1_area_share_pct ?? 50, 0)}%`}
          detail="Voronoi pitch area dominance"
          icon={Compass}
          accent="pink"
        />
        <MetricCard
          label="Team Compactness"
          value={`${fmt(avgCompactness0, 0)} vs ${fmt(avgCompactness1, 0)}`}
          detail="Average shape compactness (0-100)"
          icon={Shield}
          accent="green"
        />
        <MetricCard
          label="Player Movement Proxy"
          value={fmt(analytics.players?.reduce((acc, p) => acc + (p.movement_proxy?.observed_path_length_coordinate_units || 0), 0), 0)}
          detail={`${overview.unique_player_tracks || 0} active tracks tracked`}
          icon={Flame}
          accent="amber"
        />
      </div>

      {/* Possession Split Bar */}
      <div className="panel" style={{ padding: '16px 20px', marginBottom: '17px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div className="panel-eyebrow" style={{ margin: 0 }}>ESTIMATED POSSESSION SPLIT</div>
          <span style={{ fontSize: '11px', color: '#889bb4' }}>Based on ball-to-player proximity</span>
        </div>
        <div className="possession-split">
          <div className="possession-split-seg t0" style={{ width: `${Math.max(5, t0Pct)}%` }}>
            Team 0 ({fmt(t0Pct)}%)
          </div>
          {unassignedPct > 5 && (
            <div className="possession-split-seg un" style={{ width: `${unassignedPct}%` }}>
              Contested ({fmt(unassignedPct)}%)
            </div>
          )}
          <div className="possession-split-seg t1" style={{ width: `${Math.max(5, t1Pct)}%` }}>
            Team 1 ({fmt(t1Pct)}%)
          </div>
        </div>
        <div className="possession-legend">
          <span><i style={{ background: TEAM_COLORS[0] }} /> Team 0 ({fmt(possession.team_0_controlled_seconds_estimate)}s)</span>
          <span><i style={{ background: TEAM_COLORS[1] }} /> Team 1 ({fmt(possession.team_1_controlled_seconds_estimate)}s)</span>
          <span><i style={{ background: '#1d2b3e' }} /> Contested / Loose Ball</span>
        </div>
      </div>

      {/* Main Pitch Replay with Scrubber */}
      <div className="panel">
        <div className="panel-head">
          <div>
            <div className="panel-eyebrow">SPATIAL REPLAY & TRACKING</div>
            <h3><Compass size={18} /> Interactive Pitch Position Scrubber</h3>
          </div>
          <Pill tone="green">Synchronized 2D Coordinates</Pill>
        </div>
        <PitchReplay
          matchData={matchData}
          ballTrajectory={analytics.ball_analytics?.trajectory || []}
          duration={duration}
          currentTimestamp={replayTime}
          onTimestampChange={setReplayTime}
        />
      </div>

      {/* Centroid Timeline & Ball Trajectory Flow */}
      <div className="content-grid two-col">
        <div className="panel">
          <div className="panel-head">
            <div>
              <div className="panel-eyebrow">TEAM FLOW</div>
              <h3>Centroid X-Position Timeline</h3>
            </div>
            <Pill tone="cyan">5-Second Windows</Pill>
          </div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height={230}>
              <LineChart data={timelineData} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#253247" />
                <XAxis dataKey="time" stroke="#8292ab" tickLine={false} axisLine={false} />
                <YAxis domain={[0, 100]} stroke="#8292ab" tickLine={false} axisLine={false} tickFormatter={(v) => `${v}%`} />
                <Tooltip contentStyle={{ background: '#101a2a', border: '1px solid #2c3b50', borderRadius: 12, color: '#f6f8fb' }} />
                <Legend />
                <Line type="monotone" dataKey="team0X" name="Team 0 Centroid" stroke={TEAM_COLORS[0]} strokeWidth={2.5} dot={{ r: 3 }} connectNulls />
                <Line type="monotone" dataKey="team1X" name="Team 1 Centroid" stroke={TEAM_COLORS[1]} strokeWidth={2.5} dot={{ r: 3 }} connectNulls />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Quick Tactical Highlights */}
        <div className="panel">
          <div className="panel-head">
            <div>
              <div className="panel-eyebrow">TACTICAL HIGHLIGHTS</div>
              <h3>Match Pulse & Dynamics</h3>
            </div>
            <Pill tone="amber">Automated</Pill>
          </div>
          <div className="advanced-facts">
            <div>
              <span>Ball Detection Rate</span>
              <b>{fmt(overview.ball_detection_rate_percent)}%</b>
            </div>
            <div>
              <span>Passing Candidates</span>
              <b>{fmt(advanced.events?.candidate_pass_count, 0)}</b>
            </div>
            <div>
              <span>Turnover Transitions</span>
              <b>{fmt(advanced.events?.transitions?.candidate_transition_count, 0)}</b>
            </div>
            <div>
              <span>Direction Changes</span>
              <b>{fmt(advanced.ball_motion?.direction_change_candidates_45deg, 0)}</b>
            </div>
            <div>
              <span>Mean Opponent Distance</span>
              <b>{fmt(advanced.pressure_proximity_proxy?.mean_nearest_opponent_distance_units, 0)} units</b>
            </div>
            <div>
              <span>Observed Ball Distance</span>
              <b>{fmt(advanced.ball_motion?.path_length_coordinate_units, 0)} units</b>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════
// TAB 2: PLAYER ANALYSIS
// ════════════════════════════════════════════════════════════════════════
function TabPlayerAnalysis({ analytics, matchData }) {
  const [selectedTrackId, setSelectedTrackId] = useState(() => {
    return analytics.players?.[0]?.track_id || null;
  });
  const [teamFilter, setTeamFilter] = useState('all');
  const [search, setSearch] = useState('');
  const [sort, setSort] = useState('observations');

  const allPlayers = analytics.players || [];
  const filteredPlayers = useMemo(() => {
    return allPlayers
      .filter((p) => teamFilter === 'all' || String(p.team) === teamFilter)
      .filter((p) => String(p.track_id).includes(search.trim()))
      .sort((a, b) => {
        if (sort === 'observations') return (b.observations || 0) - (a.observations || 0);
        if (sort === 'movement') return (b.movement_proxy?.observed_path_length_coordinate_units || 0) - (a.movement_proxy?.observed_path_length_coordinate_units || 0);
        if (sort === 'time') return (b.track_span_seconds || 0) - (a.track_span_seconds || 0);
        return 0;
      });
  }, [allPlayers, teamFilter, search, sort]);

  const selectedPlayerMeta = useMemo(() => {
    return allPlayers.find((p) => p.track_id === selectedTrackId);
  }, [allPlayers, selectedTrackId]);

  const selectedPlayerTraj = useMemo(() => {
    if (!matchData?.players) return null;
    return matchData.players.find((p) => p.track_id === selectedTrackId);
  }, [matchData, selectedTrackId]);

  const controlTime = useMemo(() => {
    const list = analytics.advanced?.player_control_time || [];
    return list.find((p) => p.track_id === selectedTrackId);
  }, [analytics, selectedTrackId]);

  return (
    <div className="tab-content">
      {/* Player Selector Bar */}
      <div className="panel" style={{ padding: '16px 20px', marginBottom: '17px' }}>
        <div className="table-tools" style={{ marginBottom: '12px' }}>
          <div className="search-wrap">
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search by Track ID…"
            />
          </div>
          <select value={teamFilter} onChange={(e) => setTeamFilter(e.target.value)}>
            <option value="all">All Teams</option>
            <option value="0">Team 0</option>
            <option value="1">Team 1</option>
          </select>
          <select value={sort} onChange={(e) => setSort(e.target.value)}>
            <option value="observations">Sort: Observations</option>
            <option value="movement">Sort: Distance Covered</option>
            <option value="time">Sort: Time Visible</option>
          </select>
        </div>

        {/* Quick chips */}
        <div className="player-selector">
          {filteredPlayers.slice(0, 24).map((p) => {
            const isSel = p.track_id === selectedTrackId;
            const isPink = p.team === 1;
            return (
              <button
                key={p.track_id}
                className={`player-chip ${isSel ? 'active' : ''} ${isPink ? 'pink' : ''}`}
                onClick={() => setSelectedTrackId(p.track_id)}
              >
                <b>#{p.track_id}</b> · {p.team === 0 ? 'T0' : p.team === 1 ? 'T1' : '?'} ({fmt(p.observations, 0)})
              </button>
            );
          })}
        </div>
      </div>

      {/* Selected Player Spotlight */}
      {selectedPlayerMeta && (
        <div className="content-grid two-col" style={{ marginBottom: '17px' }}>
          <div className="panel">
            <div className="panel-head">
              <div>
                <div className="panel-eyebrow">INDIVIDUAL TRAJECTORY & HEATMAP</div>
                <h3>Track #{selectedPlayerMeta.track_id} Movement Map</h3>
              </div>
              <Pill tone={selectedPlayerMeta.team === 0 ? 'cyan' : 'pink'}>
                Team {selectedPlayerMeta.team ?? 'Unknown'}
              </Pill>
            </div>
            <SinglePlayerPitch player={selectedPlayerTraj || selectedPlayerMeta} />
          </div>

          <div className="panel">
            <div className="panel-head">
              <div>
                <div className="panel-eyebrow">PLAYER PROFILE & LOAD</div>
                <h3>Physical & Positional Metrics</h3>
              </div>
              <span className="count-chip">Active {seconds(selectedPlayerMeta.track_span_seconds)}</span>
            </div>

            <div className="player-stats-grid">
              <div className="player-stat-card accent-cyan">
                <div className="stat-label">Movement Proxy</div>
                <div className="stat-value">{fmt(selectedPlayerMeta.movement_proxy?.observed_path_length_coordinate_units, 0)}</div>
                <div className="stat-unit">Coordinate Units</div>
              </div>
              <div className="player-stat-card accent-green">
                <div className="stat-label">Estimated Speed</div>
                <div className="stat-value">
                  {selectedPlayerMeta.track_span_seconds > 0
                    ? fmt((selectedPlayerMeta.movement_proxy?.observed_path_length_coordinate_units || 0) / selectedPlayerMeta.track_span_seconds, 0)
                    : '—'}
                </div>
                <div className="stat-unit">Units / Second</div>
              </div>
              <div className="player-stat-card accent-amber">
                <div className="stat-label">Ball Control Time</div>
                <div className="stat-value">{controlTime ? `${fmt(controlTime.estimated_control_seconds)}s` : '0s'}</div>
                <div className="stat-unit">{controlTime ? `${fmt(controlTime.share_of_assigned_control_pct)}% Share` : 'No control recorded'}</div>
              </div>
            </div>

            <div className="advanced-facts" style={{ marginTop: '16px' }}>
              <div>
                <span>Average X Position</span>
                <b>{fmt(selectedPlayerMeta.average_position?.x_percent_of_pitch)}% of pitch</b>
              </div>
              <div>
                <span>Average Y Position</span>
                <b>{fmt(selectedPlayerMeta.average_position?.y_percent_of_pitch)}% of pitch</b>
              </div>
              <div>
                <span>Total Observations</span>
                <b>{fmt(selectedPlayerMeta.observations, 0)} frames</b>
              </div>
              <div>
                <span>Track Continuity</span>
                <b>{fmt(selectedPlayerMeta.valid_coordinate_observations, 0)} valid points</b>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Full Player Roster Table */}
      <div className="panel">
        <div className="panel-head">
          <div>
            <div className="panel-eyebrow">MATCH ROSTER</div>
            <h3>All Tracked Players ({filteredPlayers.length})</h3>
          </div>
          <span className="count-chip">Click row to inspect</span>
        </div>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Track ID</th>
                <th>Team</th>
                <th>Observations</th>
                <th>Time Active</th>
                <th>Avg Pitch Position (X, Y)</th>
                <th>Movement Proxy</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {filteredPlayers.map((p) => (
                <tr
                  key={p.track_id}
                  onClick={() => setSelectedTrackId(p.track_id)}
                  style={{
                    cursor: 'pointer',
                    background: p.track_id === selectedTrackId ? 'rgba(87,199,255,0.08)' : 'transparent',
                  }}
                >
                  <td><b>#{p.track_id}</b></td>
                  <td>
                    <span className={`team-label ${p.team === 0 ? 'team-blue' : p.team === 1 ? 'team-pink' : 'team-muted'}`}>
                      {p.team === 0 ? 'Team 0' : p.team === 1 ? 'Team 1' : 'Unassigned'}
                    </span>
                  </td>
                  <td>{fmt(p.observations, 0)}</td>
                  <td>{seconds(p.track_span_seconds)}</td>
                  <td>
                    {p.average_position
                      ? `${fmt(p.average_position.x_percent_of_pitch)}%, ${fmt(p.average_position.y_percent_of_pitch)}%`
                      : '—'}
                  </td>
                  <td>{fmt(p.movement_proxy?.observed_path_length_coordinate_units, 0)} units</td>
                  <td>
                    <button
                      className="button-secondary"
                      style={{ padding: '4px 8px', fontSize: '10px' }}
                      onClick={(e) => {
                        e.stopPropagation();
                        setSelectedTrackId(p.track_id);
                      }}
                    >
                      <Eye size={12} /> View
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════
// TAB 3: TACTICAL ANALYSIS
// ════════════════════════════════════════════════════════════════════════
function TabTacticalAnalysis({ analytics }) {
  const advanced = analytics.advanced || {};
  const shapeTimeline = advanced.team_shape_timeline || [];
  const zoneOccupancy = advanced.team_zone_occupancy || {};
  const possession = advanced.possession || {};

  const shapeData = shapeTimeline.map((w) => ({
    time: `${fmt(w.start_seconds, 0)}s`,
    t0Compactness: w.team_0?.compactness_index_0_100 ?? null,
    t1Compactness: w.team_1?.compactness_index_0_100 ?? null,
    t0Width: w.team_0?.lateral_span_pct ?? null,
    t1Width: w.team_1?.lateral_span_pct ?? null,
    t0Length: w.team_0?.longitudinal_span_pct ?? null,
    t1Length: w.team_1?.longitudinal_span_pct ?? null,
    t0CentroidY: w.team_0?.centroid_y_percent ?? null,
    t1CentroidY: w.team_1?.centroid_y_percent ?? null,
  }));

  return (
    <div className="tab-content">
      {/* 3x3 Territorial Dominance Grid */}
      <div className="panel">
        <div className="panel-head">
          <div>
            <div className="panel-eyebrow">TERRITORIAL DOMINANCE</div>
            <h3>3×3 Pitch Zone Occupation Matrix</h3>
          </div>
          <Pill tone="green">Spatial Distribution</Pill>
        </div>
        <TerritorialGrid occupancy={zoneOccupancy} possession={possession} />
      </div>

      {/* Team Compactness & Width Timeline */}
      <div className="content-grid two-col">
        <div className="panel">
          <div className="panel-head">
            <div>
              <div className="panel-eyebrow">TEAM SHAPE COMPACTNESS</div>
              <h3>Team Compactness Index Over Time</h3>
            </div>
            <Pill tone="cyan">Higher = More Compact</Pill>
          </div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height={230}>
              <LineChart data={shapeData} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#253247" />
                <XAxis dataKey="time" stroke="#8292ab" tickLine={false} axisLine={false} />
                <YAxis domain={[0, 100]} stroke="#8292ab" tickLine={false} axisLine={false} />
                <Tooltip contentStyle={{ background: '#101a2a', border: '1px solid #2c3b50', borderRadius: 12, color: '#f6f8fb' }} />
                <Legend />
                <Line type="monotone" dataKey="t0Compactness" name="Team 0 Compactness" stroke={TEAM_COLORS[0]} strokeWidth={2.5} dot={{ r: 3 }} />
                <Line type="monotone" dataKey="t1Compactness" name="Team 1 Compactness" stroke={TEAM_COLORS[1]} strokeWidth={2.5} dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel">
          <div className="panel-head">
            <div>
              <div className="panel-eyebrow">ATTACK WIDTH & SPREAD</div>
              <h3>Lateral Pitch Width Spread (%)</h3>
            </div>
            <Pill tone="pink">Team Stretch</Pill>
          </div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height={230}>
              <LineChart data={shapeData} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#253247" />
                <XAxis dataKey="time" stroke="#8292ab" tickLine={false} axisLine={false} />
                <YAxis domain={[0, 100]} stroke="#8292ab" tickLine={false} axisLine={false} tickFormatter={(v) => `${v}%`} />
                <Tooltip contentStyle={{ background: '#101a2a', border: '1px solid #2c3b50', borderRadius: 12, color: '#f6f8fb' }} />
                <Legend />
                <Line type="monotone" dataKey="t0Width" name="Team 0 Width %" stroke={TEAM_COLORS[0]} strokeWidth={2.5} dot={{ r: 3 }} />
                <Line type="monotone" dataKey="t1Width" name="Team 1 Width %" stroke={TEAM_COLORS[1]} strokeWidth={2.5} dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Longitudinal Spread & Third Occupancy */}
      <div className="panel">
        <div className="panel-head">
          <div>
            <div className="panel-eyebrow">FIVE-SECOND SHAPE EVOLUTION</div>
            <h3>Comprehensive Formation Structure Timeline</h3>
          </div>
          <span className="count-chip">{shapeTimeline.length} Time Windows</span>
        </div>
        <div className="table-wrap">
          <table className="advanced-table">
            <thead>
              <tr>
                <th>Window</th>
                <th>Team</th>
                <th>Active Players</th>
                <th>Width Spread</th>
                <th>Length Spread</th>
                <th>Compactness</th>
                <th>Hull Area</th>
                <th>Players by Third (Def / Mid / Att)</th>
              </tr>
            </thead>
            <tbody>
              {shapeTimeline.flatMap((w, i) =>
                [0, 1].map((teamId) => {
                  const s = w[`team_${teamId}`] || {};
                  return (
                    <tr key={`${i}-${teamId}`}>
                      <td>{fmt(w.start_seconds, 0)}–{fmt(w.end_seconds, 0)}s</td>
                      <td>
                        <span className={`table-team-dot team${teamId}-dot`} /> Team {teamId}
                      </td>
                      <td>{fmt(s.distinct_track_ids_observed, 0)}</td>
                      <td>{fmt(s.lateral_span_pct)}%</td>
                      <td>{fmt(s.longitudinal_span_pct)}%</td>
                      <td><b>{fmt(s.compactness_index_0_100)}</b></td>
                      <td>{fmt(s.convex_hull_area_pct)}%</td>
                      <td>{(s.players_by_longitudinal_third || []).join('  /  ') || '—'}</td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════
// TAB 4: TRANSITIONS & EVENTS
// ════════════════════════════════════════════════════════════════════════
function TabTransitionsEvents({ analytics }) {
  const advanced = analytics.advanced || {};
  const events = advanced.events || {};
  const transitions = events.transitions || {};
  const passingNetwork = events.passing_network_edges || [];
  const candidatePasses = events.candidate_passes || [];
  const candidateTurnovers = events.candidate_turnovers || [];
  const pressure = advanced.pressure_proximity_proxy || {};
  const ballCarries = advanced.ball_carries || {};

  return (
    <div className="tab-content">
      {/* KPI Cards */}
      <div className="metrics-grid">
        <MetricCard
          label="Transition Events"
          value={fmt(transitions.candidate_transition_count, 0)}
          detail={`T0→T1: ${transitions.by_team_change?.team_0_to_team_1 || 0} | T1→T0: ${transitions.by_team_change?.team_1_to_team_0 || 0}`}
          icon={Zap}
          accent="amber"
        />
        <MetricCard
          label="Candidate Passes"
          value={fmt(events.candidate_pass_count, 0)}
          detail={`${passingNetwork.length} passing network links`}
          icon={Users}
          accent="green"
        />
        <MetricCard
          label="Ball Displacement"
          value={fmt(transitions.mean_ball_displacement_units, 0)}
          detail="Mean units during turnover"
          icon={Activity}
          accent="cyan"
        />
        <MetricCard
          label="High Pressure Samples"
          value={fmt(pressure.samples_with_opponent_within_threshold, 0)}
          detail={`Mean distance: ${fmt(pressure.mean_nearest_opponent_distance_units, 0)} units`}
          icon={Shield}
          accent="pink"
        />
      </div>

      {/* Passing Network */}
      <div className="panel">
        <div className="panel-head">
          <div>
            <div className="panel-eyebrow">PASSING NETWORK</div>
            <h3>Candidate Player-to-Player Linkages</h3>
          </div>
          <Pill tone="green">{passingNetwork.length} Detected Links</Pill>
        </div>
        <PassingNetworkPitch passingNetwork={passingNetwork} />
      </div>

      {/* Candidate Passes & Turnovers Lists */}
      <div className="content-grid two-col">
        <div className="panel">
          <div className="panel-head">
            <div>
              <div className="panel-eyebrow">PASS CANDIDATES</div>
              <h3>Sequential Ownership Changes</h3>
            </div>
            <span className="count-chip">{candidatePasses.length}</span>
          </div>
          {candidatePasses.length > 0 ? (
            <div className="event-list">
              {candidatePasses.slice(0, 10).map((p, i) => (
                <div className="event-row" key={i}>
                  <span>{seconds(p.timestamp_seconds)}</span>
                  <b>Team {p.team}</b>
                  <span>Track #{p.from_track_id} → Track #{p.to_track_id}</span>
                  <Pill tone="cyan">Pass</Pill>
                </div>
              ))}
            </div>
          ) : (
            <div className="empty-state">No pass candidates registered.</div>
          )}
        </div>

        <div className="panel">
          <div className="panel-head">
            <div>
              <div className="panel-eyebrow">BALL CARRIES</div>
              <h3>Sustained Progression with Ball</h3>
            </div>
            <span className="count-chip">{(ballCarries.candidate_carries || []).length}</span>
          </div>
          {(ballCarries.candidate_carries || []).length > 0 ? (
            <div className="event-list">
              {(ballCarries.candidate_carries || []).slice(0, 10).map((c, i) => (
                <div className="event-row" key={i}>
                  <span>{seconds(c.timestamp_start_seconds)}–{seconds(c.timestamp_end_seconds)}</span>
                  <b>Track #{c.track_id}</b>
                  <span>Team {c.team} · {fmt(c.ball_displacement_units, 0)} units</span>
                  <Pill tone="amber">Carry</Pill>
                </div>
              ))}
            </div>
          ) : (
            <div className="empty-state">No carry candidates registered.</div>
          )}
        </div>
      </div>
    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════
// TAB 5: KEY MOMENTS
// ════════════════════════════════════════════════════════════════════════
function TabKeyMoments({ analytics, onSelectTimestamp }) {
  const advanced = analytics.advanced || {};
  const events = advanced.events || {};
  const shapeTimeline = advanced.team_shape_timeline || [];
  const candidateTurnovers = events.candidate_turnovers || [];
  const candidateShots = events.shots_and_xg?.candidate_shots || [];
  const candidateCarries = advanced.ball_carries?.candidate_carries || [];

  const keyMoments = useMemo(() => {
    const moments = [];

    candidateShots.forEach((shot, i) => {
      moments.push({
        id: `shot-${i}`,
        timestamp: shot.timestamp_seconds,
        title: 'Potential Goal Attempt / Rapid Shot Motion',
        category: 'Shot Candidate',
        badge: 'danger',
        desc: `High velocity trajectory directed towards goal area. ${shot.reason || ''}`,
        metrics: { Time: `${fmt(shot.timestamp_seconds, 1)}s` },
      });
    });

    shapeTimeline.forEach((w, i) => {
      if ((w.team_0?.compactness_index_0_100 || 100) < 35) {
        moments.push({
          id: `compact-t0-${i}`,
          timestamp: w.start_seconds,
          title: 'Defensive Disorganization · Team 0',
          category: 'Shape Breakdown',
          badge: 'warning',
          desc: `Team 0 shape compactness dropped to ${fmt(w.team_0?.compactness_index_0_100, 0)}. Defending unit was stretched horizontally and longitudinally.`,
          metrics: {
            Window: `${fmt(w.start_seconds, 0)}–${fmt(w.end_seconds, 0)}s`,
            Compactness: fmt(w.team_0?.compactness_index_0_100, 0),
            Width: `${fmt(w.team_0?.lateral_span_pct, 0)}%`,
          },
        });
      }
      if ((w.team_1?.compactness_index_0_100 || 100) < 35) {
        moments.push({
          id: `compact-t1-${i}`,
          timestamp: w.start_seconds,
          title: 'Defensive Disorganization · Team 1',
          category: 'Shape Breakdown',
          badge: 'warning',
          desc: `Team 1 shape compactness dropped to ${fmt(w.team_1?.compactness_index_0_100, 0)}. Large spaces between lines detected.`,
          metrics: {
            Window: `${fmt(w.start_seconds, 0)}–${fmt(w.end_seconds, 0)}s`,
            Compactness: fmt(w.team_1?.compactness_index_0_100, 0),
            Width: `${fmt(w.team_1?.lateral_span_pct, 0)}%`,
          },
        });
      }
    });

    candidateCarries.slice(0, 4).forEach((carry, i) => {
      moments.push({
        id: `carry-${i}`,
        timestamp: carry.timestamp_start_seconds,
        title: `Sustained Breakout Run · Track #${carry.track_id}`,
        category: 'Progression',
        badge: 'positive',
        desc: `Player #${carry.track_id} (Team ${carry.team}) sustained ${fmt(carry.ball_displacement_units, 0)} coordinate units of ball progression.`,
        metrics: {
          Time: `${fmt(carry.timestamp_start_seconds, 1)}s`,
          Displacement: `${fmt(carry.ball_displacement_units, 0)} units`,
        },
      });
    });

    candidateTurnovers.slice(0, 4).forEach((to, i) => {
      moments.push({
        id: `to-${i}`,
        timestamp: to.timestamp_seconds,
        title: 'Turnover in Transition',
        category: 'Possession Change',
        badge: 'info',
        desc: `Rapid possession change from Team ${to.from_team ?? '?'} to Team ${to.to_team ?? '?'}.`,
        metrics: { Time: `${fmt(to.timestamp_seconds, 1)}s` },
      });
    });

    return moments.sort((a, b) => (a.timestamp || 0) - (b.timestamp || 0));
  }, [candidateShots, shapeTimeline, candidateCarries, candidateTurnovers]);

  return (
    <div className="tab-content">
      <div className="section-header">
        <div>
          <h2>Automated Tactical Key Moments</h2>
          <p>
            Algorithmic detection of defensive breakdowns, dangerous runs, counter transitions, and potential shots.
          </p>
        </div>
        <span className="count-chip">{keyMoments.length} Moments Detected</span>
      </div>

      <div className="key-moments-list">
        {keyMoments.map((moment) => (
          <div
            key={moment.id}
            className={`key-moment-card severity-${moment.badge}`}
            onClick={() => onSelectTimestamp(moment.timestamp)}
          >
            <div className="moment-header">
              <h4>{moment.title}</h4>
              <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                <span className={`moment-badge ${moment.badge}`}>{moment.category}</span>
                <span className="moment-time">
                  <Clock3 size={13} /> {fmt(moment.timestamp, 1)}s
                </span>
              </div>
            </div>
            <p className="moment-desc">{moment.desc}</p>
            <div className="moment-metrics">
              {Object.entries(moment.metrics).map(([k, v]) => (
                <div key={k} className="moment-metric">
                  {k}: <b>{v}</b>
                </div>
              ))}
              <div className="moment-metric" style={{ marginLeft: 'auto', color: 'var(--cyan)' }}>
                Click to inspect on Pitch Replay →
              </div>
            </div>
          </div>
        ))}

        {!keyMoments.length && (
          <div className="no-moments">
            <CheckCircle2 size={32} />
            No major tactical anomalies or breakdowns detected in this clip.
          </div>
        )}
      </div>
    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════
// MAIN DASHBOARD COMPONENT
// ════════════════════════════════════════════════════════════════════════
function Dashboard({ jobId, analytics, status, diagnostics, matchData }) {
  const [activeTab, setActiveTab] = useState('overview');
  const [targetTimestamp, setTargetTimestamp] = useState(0);
  const [diagOpen, setDiagOpen] = useState(false);
  const overview = analytics.overview || {};

  function handleSelectMoment(ts) {
    setTargetTimestamp(ts);
    setActiveTab('overview');
    window.scrollTo({ top: 320, behavior: 'smooth' });
  }

  return (
    <div className="dashboard-view">
      {/* Top bar */}
      <header className="dashboard-topbar">
        <div className="breadcrumbs">
          <span>PitchIQ Pro</span>
          <span>/</span>
          <b>Tactical Intelligence Suite</b>
        </div>
        <div className="topbar-right">
          <Pill tone="green"><CheckCircle2 size={12} /> Analytics Ready</Pill>
          <span className="job-id">JOB {jobId.slice(0, 8).toUpperCase()}</span>
        </div>
      </header>

      {/* Match Heading */}
      <section className="match-heading">
        <div>
          <div className="section-kicker"><span className="live-dot" /> TACTICAL DASHBOARD</div>
          <h1>{status?.original_filename || analytics.source?.video || 'Match Tactical Report'}</h1>
          <p>
            Duration: {fmt(overview.duration_seconds, 1)}s · Sampled: {fmt(analytics.source?.processing_fps, 1)} FPS · {overview.unique_player_tracks || 0} tracked players
          </p>
        </div>
        <div className="heading-actions">
          <a className="button-secondary link-button" href={`${API_BASE}/api/jobs/${jobId}/files/analytics.json`} download>
            Export analytics JSON <ArrowUpRight size={14} />
          </a>
          <a className="button-secondary link-button" href={`${API_BASE}/api/jobs/${jobId}/files/meaningful_match.json`} download>
            Match coordinates <ArrowUpRight size={14} />
          </a>
        </div>
      </section>

      {/* 5 Coach-Focused Dashboard Tabs */}
      <nav className="dashboard-tabs">
        {[
          ['overview', 'Match Overview', Activity],
          ['players', 'Player Analysis', Users],
          ['tactical', 'Tactical Analysis', Compass],
          ['transitions', 'Transitions & Events', Zap],
          ['moments', 'Key Moments', Target],
          ['assistant', 'AI Assistant', Bot],
        ].map(([key, label, Icon]) => (
          <button
            key={key}
            className={activeTab === key ? 'active' : ''}
            onClick={() => setActiveTab(key)}
          >
            <Icon size={14} />
            {label}
          </button>
        ))}
      </nav>

      {/* Active Tab Views */}
      {activeTab === 'overview' && (
        <TabOverview
          analytics={analytics}
          matchData={matchData}
          onSelectMoment={handleSelectMoment}
        />
      )}

      {activeTab === 'players' && (
        <TabPlayerAnalysis
          analytics={analytics}
          matchData={matchData}
        />
      )}

      {activeTab === 'tactical' && (
        <TabTacticalAnalysis
          analytics={analytics}
        />
      )}

      {activeTab === 'transitions' && (
        <TabTransitionsEvents
          analytics={analytics}
        />
      )}

      {activeTab === 'moments' && (
        <TabKeyMoments
          analytics={analytics}
          onSelectTimestamp={handleSelectMoment}
        />
      )}

      {activeTab === 'assistant' && (
        <ChatPanel jobId={jobId} />
      )}

      {/* Discrete Collapsible System Diagnostics */}
      {diagnostics && (
        <div style={{ marginTop: '28px' }}>
          <button
            type="button"
            className={`diag-toggle ${diagOpen ? 'open' : ''}`}
            onClick={() => setDiagOpen(!diagOpen)}
          >
            <ChevronDown size={14} />
            <span>Technical System Diagnostics (Hardware Profile & Timings)</span>
          </button>
          <div className={`diag-content ${diagOpen ? 'open' : ''}`}>
            <div className="panel" style={{ marginTop: '8px' }}>
              <div className="advanced-facts">
                <div><span>PyTorch CUDA</span><b>{diagnostics.device?.torch_cuda_available ? 'Available' : 'CPU only'}</b></div>
                <div><span>Device Name</span><b>{diagnostics.device?.gpu_name || 'Host CPU'}</b></div>
                <div><span>VRAM Allocated</span><b>{diagnostics.device?.gpu_memory_total_mb ? `${fmt(diagnostics.device.gpu_memory_total_mb, 0)} MB` : '—'}</b></div>
                <div><span>Detector Calls</span><b>{fmt(diagnostics.sampled_pipeline_profile?.detection_calls, 0)}</b></div>
                <div><span>Avg Inference Time</span><b>{fmt(diagnostics.sampled_pipeline_profile?.mean_detection_seconds_per_call, 3)}s</b></div>
                <div><span>Analytics Compute</span><b>{fmt(diagnostics.phase_timings_seconds?.analytics_generation_seconds, 2)}s</b></div>
              </div>
            </div>
          </div>
        </div>
      )}

      <footer className="dashboard-footer">
        <span><span className="live-dot" /> PitchIQ Pro Tactical Analytics</span>
        <span>Coach Intelligence System</span>
      </footer>
    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════
// APP ROOT
// ════════════════════════════════════════════════════════════════════════
export default function App() {
  const [jobId, setJobId] = useState(() => localStorage.getItem('pitchiq.currentJobId') || null);
  const [recentJobs, setRecentJobs] = useState([]);
  const [job, setJob] = useState(null);
  const [analytics, setAnalytics] = useState(null);
  const [matchData, setMatchData] = useState(null);
  const [diagnostics, setDiagnostics] = useState(null);
  const [globalError, setGlobalError] = useState('');
  const [loadingResult, setLoadingResult] = useState(false);

  const busy = !!job && ['queued', 'processing'].includes(job.status);

  function selectJob(id) {
    localStorage.setItem('pitchiq.currentJobId', id);
    setJobId(id);
    setJob(null);
    setAnalytics(null);
    setMatchData(null);
    setDiagnostics(null);
    setGlobalError('');
  }

  function reset() {
    localStorage.removeItem('pitchiq.currentJobId');
    setJobId(null);
    setJob(null);
    setAnalytics(null);
    setMatchData(null);
    setDiagnostics(null);
    setGlobalError('');
  }

  useEffect(() => {
    let active = true;
    async function refreshJobs() {
      try {
        const payload = await api('/api/jobs?limit=30');
        if (active) setRecentJobs(payload.jobs || []);
      } catch (e) {
        // Ignore recent jobs errors
      }
    }
    refreshJobs();
    const event = () => refreshJobs();
    window.addEventListener('focus', event);
    return () => {
      active = false;
      window.removeEventListener('focus', event);
    };
  }, [job?.status]);

  useEffect(() => {
    if (!jobId) return;
    let active = true;
    let timer;

    async function poll() {
      try {
        const current = await api(`/api/jobs/${jobId}`);
        if (!active) return;
        setJob(current);

        if (current.status === 'completed') {
          setLoadingResult(true);
          const [a, m, d] = await Promise.all([
            api(`/api/jobs/${jobId}/analytics`),
            api(`/api/jobs/${jobId}/files/meaningful_match.json`).catch(() => null),
            api(`/api/jobs/${jobId}/diagnostics`).catch(() => null),
          ]);
          if (active) {
            setAnalytics(a);
            setMatchData(m);
            setDiagnostics(d);
            setLoadingResult(false);
          }
          return;
        }

        if (current.status === 'failed') return;
        timer = setTimeout(poll, 1800);
      } catch (e) {
        if (active) {
          setGlobalError(e.message);
          timer = setTimeout(poll, 3000);
        }
      }
    }

    poll();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [jobId]);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><Activity size={21} /></div>
          <div>
            <b>PitchIQ Pro</b>
            <small>TACTICAL INTELLIGENCE</small>
          </div>
        </div>
        <div className="sidebar-label">WORKSPACE</div>
        <button className={`side-link ${!jobId ? 'side-active' : ''}`} onClick={reset}>
          <BarChart3 size={17} /> New Analysis
        </button>
        <button className={`side-link ${jobId ? 'side-active' : ''}`} onClick={() => jobId && selectJob(jobId)}>
          <Video size={17} /> Current Match
        </button>

        {recentJobs.length > 0 && (
          <>
            <div className="sidebar-label recent-sidebar-label">RECENT MATCHES</div>
            {recentJobs.slice(0, 6).map((item) => (
              <button
                key={item.job_id}
                className={`side-link recent-side-link ${jobId === item.job_id ? 'side-active' : ''}`}
                title={item.original_filename || item.job_id}
                onClick={() => selectJob(item.job_id)}
              >
                <FileVideo size={15} />
                <span>{(item.original_filename || item.job_id).slice(0, 20)}</span>
                <i className={`recent-dot ${item.status}`} />
              </button>
            ))}
          </>
        )}

        <div className="sidebar-bottom">
          <div className="sidebar-avatar">PQ</div>
          <div>
            <b>PitchIQ Pro Suite</b>
            <small>Football AI Coach</small>
          </div>
        </div>
      </aside>

      <main className="main-content">
        {globalError && (
          <div className="global-error">
            <CircleAlert size={17} />
            {globalError}
            <button onClick={() => setGlobalError('')}><X size={15} /></button>
          </div>
        )}

        {!jobId && (
          <UploadPanel
            recentJobs={recentJobs}
            onSelectJob={selectJob}
            onJobCreated={(id) => {
              selectJob(id);
              setGlobalError('');
            }}
            busy={false}
          />
        )}

        {jobId && !job && (
          <ProcessingPanel job={{ status: 'queued', progress: 0, message: 'Restoring saved match data…' }} />
        )}

        {jobId && busy && <ProcessingPanel job={job} />}

        {jobId && job?.status === 'failed' && (
          <div className="failed-screen">
            <div className="failure-icon"><CircleAlert size={28} /></div>
            <Pill tone="red">Processing failed</Pill>
            <h2>Unable to finish processing this video.</h2>
            <p>{job.error || job.message}</p>
            <button className="button-primary" onClick={reset}>Try another match clip</button>
          </div>
        )}

        {jobId && job?.status === 'completed' && loadingResult && (
          <ProcessingPanel job={{ ...job, message: 'Building tactical match analytics…', progress: 99 }} />
        )}

        {jobId && job?.status === 'completed' && analytics && !loadingResult && (
          <Dashboard
            jobId={jobId}
            analytics={analytics}
            status={job}
            diagnostics={diagnostics}
            matchData={matchData}
          />
        )}
      </main>
    </div>
  );
}
