import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react';
import remarkGfm from 'remark-gfm';
import {
  Activity, ArrowUpRight, BarChart3, Bot, CheckCircle2, ChevronDown, ChevronRight, CircleAlert,
  Clock3, Compass, Eye, FastForward, FileText, FileVideo, Flame, Gauge, Goal, Layers,
  LoaderCircle, Play, Pause, RotateCcw, Send, Shield, Sparkles, Target, Trash2, UploadCloud, Users, Video, X, Zap
} from 'lucide-react';
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer,
  Tooltip, XAxis, YAxis
} from 'recharts';

const DEFAULT_API_HOST =
  typeof window !== 'undefined' && window.location?.hostname
    ? (window.location.hostname === 'localhost' ? '127.0.0.1' : window.location.hostname)
    : '127.0.0.1';
const DEFAULT_API_PORT = String(import.meta.env.VITE_API_PORT || '8000').trim() || '8000';
const API_BASE = String(import.meta.env.VITE_API_BASE_URL || `http://${DEFAULT_API_HOST}:${DEFAULT_API_PORT}`).trim().replace(/\/$/, '');
const ReactMarkdown = lazy(() => import('react-markdown'));
const TEAM_COLORS = { 0: '#57c7ff', 1: '#ff6ea8' };
const PITCH_W = 12000;
const PITCH_H = 7000;

// Convert literal <br> tags commonly returned inside Markdown table cells into
// safe Markdown break nodes. Raw HTML stays disabled in ReactMarkdown.
function remarkBreakTags() {
  return (tree) => {
    const visit = (node) => {
      if (!Array.isArray(node.children)) return;
      node.children = node.children.map((child) => {
        if (child.type === 'html' && /^<br\s*\/?\s*>$/i.test(child.value?.trim() || '')) {
          return { type: 'break' };
        }
        visit(child);
        return child;
      });
    };
    visit(tree);
  };
}

const CHAT_MARKDOWN_COMPONENTS = {
  h1: ({ children }) => <h1 className="md-heading md-h1">{children}</h1>,
  h2: ({ children }) => <h2 className="md-heading md-h2">{children}</h2>,
  h3: ({ children }) => <h3 className="md-heading md-h3">{children}</h3>,
  h4: ({ children }) => <h4 className="md-heading md-h4">{children}</h4>,
  p: ({ children }) => <p className="md-paragraph">{children}</p>,
  strong: ({ children }) => <strong className="md-strong">{children}</strong>,
  em: ({ children }) => <em className="md-emphasis">{children}</em>,
  del: ({ children }) => <del className="md-deleted">{children}</del>,
  ul: ({ children }) => <ul className="md-list md-unordered">{children}</ul>,
  ol: ({ children }) => <ol className="md-list md-ordered">{children}</ol>,
  li: ({ children }) => <li className="md-list-item">{children}</li>,
  blockquote: ({ children }) => <blockquote className="md-quote">{children}</blockquote>,
  table: ({ children }) => <div className="md-table-wrap"><table className="md-table">{children}</table></div>,
  thead: ({ children }) => <thead>{children}</thead>,
  th: ({ children }) => <th>{children}</th>,
  td: ({ children }) => <td>{children}</td>,
  a: ({ children, href }) => <a href={href} target="_blank" rel="noreferrer">{children}</a>,
  code: ({ children, className }) => <code className={`md-code ${className || ''}`}>{children}</code>,
  pre: ({ children }) => <pre className="md-code-block">{children}</pre>,
  hr: () => <hr className="md-rule" />,
};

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
function closestPointAtTime(points, time, tolerance) {
  if (!points?.length) return null;
  let low = 0;
  let high = points.length - 1;
  while (low <= high) {
    const mid = (low + high) >> 1;
    if (Number(points[mid].timestamp) < time) low = mid + 1;
    else high = mid - 1;
  }
  const before = points[high];
  const after = points[low];
  const beforeDiff = before ? Math.abs(Number(before.timestamp) - time) : Infinity;
  const afterDiff = after ? Math.abs(Number(after.timestamp) - time) : Infinity;
  const closest = beforeDiff <= afterDiff ? before : after;
  return closest && Math.min(beforeDiff, afterDiff) <= tolerance ? closest : null;
}

function PitchReplay({ matchData, ballTrajectory = [], duration = 30, seekTimestamp = 0 }) {
  const [isPlaying, setIsPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const animRef = useRef(null);
  const lastTimeRef = useRef(null);
  const playheadRef = useRef(0);
  const accumulatedRef = useRef(0);
  const maxDuration = Math.max(0.1, Number(duration) || 30);

  useEffect(() => {
    const next = Math.max(0, Math.min(maxDuration, Number(seekTimestamp) || 0));
    playheadRef.current = next;
    accumulatedRef.current = 0;
    setTime(next);
    setIsPlaying(false);
  }, [seekTimestamp, maxDuration]);

  useEffect(() => {
    if (!isPlaying) {
      if (animRef.current) cancelAnimationFrame(animRef.current);
      lastTimeRef.current = null;
      accumulatedRef.current = 0;
      return;
    }

    const step = (now) => {
      if (lastTimeRef.current == null) lastTimeRef.current = now;
      const delta = (now - lastTimeRef.current) / 1000;
      lastTimeRef.current = now;
      accumulatedRef.current += delta;
      if (accumulatedRef.current >= 0.1 || playheadRef.current + accumulatedRef.current >= maxDuration) {
        const next = Math.min(maxDuration, playheadRef.current + accumulatedRef.current);
        playheadRef.current = next;
        accumulatedRef.current = 0;
        setTime(next);
        if (next >= maxDuration) {
          setIsPlaying(false);
          return;
        }
      }
      animRef.current = requestAnimationFrame(step);
    };

    animRef.current = requestAnimationFrame(step);
    return () => {
      if (animRef.current) cancelAnimationFrame(animRef.current);
    };
  }, [isPlaying, maxDuration]);

  // Find players visible closest to `time` (within window)
  const visiblePlayers = useMemo(() => {
    if (!matchData?.players) return [];
    const windowSec = 0.25;
    const result = [];

    for (const player of matchData.players) {
      const closestPt = closestPointAtTime(player.trajectory, time, windowSec);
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
    return closestPointAtTime(ballTrajectory, time, 0.35);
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
            if (time >= maxDuration) {
              playheadRef.current = 0;
              setTime(0);
            }
            setIsPlaying((playing) => !playing);
          }}
          title={isPlaying ? 'Pause' : 'Play'}
        >
          {isPlaying ? <Pause size={15} /> : <Play size={15} />}
        </button>
        <button
          type="button"
          onClick={() => {
            playheadRef.current = 0;
            accumulatedRef.current = 0;
            setTime(0);
            setIsPlaying(false);
          }}
          title="Restart"
        >
          <RotateCcw size={14} />
        </button>
        <input
          type="range"
          min="0"
          max={maxDuration}
          step="0.05"
          value={time}
          onChange={(e) => {
            const val = parseFloat(e.target.value);
            playheadRef.current = val;
            accumulatedRef.current = 0;
            setTime(val);
          }}
        />
        <span>{time.toFixed(1)}s / {maxDuration.toFixed(1)}s</span>
      </div>

      <div className="replay-legend">
        <span><i style={{ background: TEAM_COLORS[0] }} /> Team 0 ({visiblePlayers.filter((p) => p.team === 0).length})</span>
        <span><i style={{ background: TEAM_COLORS[1] }} /> Team 1 ({visiblePlayers.filter((p) => p.team === 1).length})</span>
        <span><span className="ball-dot" /> Ball {ballPos ? 'Active' : 'Unobserved'}</span>
      </div>
    </div>
  );
}

function CentroidPitchReplay({ matchData, fallbackTimeline = [], duration = 30 }) {
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const frameRef = useRef(null);
  const previousRef = useRef(null);
  const accumulatedRef = useRef(0);
  const playheadRef = useRef(0);
  const timeline = useMemo(() => {
    const byTime = new Map();
    for (const player of matchData?.players || []) {
      for (const point of player.trajectory || []) {
        const timestamp = Number(point.timestamp);
        const team = point.team ?? player.team;
        if (!Number.isFinite(timestamp) || ![0, 1].includes(team) || !Number.isFinite(Number(point.x)) || !Number.isFinite(Number(point.y))) continue;
        const key = Number(timestamp.toFixed(3));
        if (!byTime.has(key)) byTime.set(key, { timestamp: key, teams: [{ x: 0, y: 0, n: 0 }, { x: 0, y: 0, n: 0 }] });
        const aggregate = byTime.get(key).teams[team];
        aggregate.x += Number(point.x) / PITCH_W;
        aggregate.y += Number(point.y) / PITCH_H;
        aggregate.n += 1;
      }
    }
    const samples = [...byTime.values()].sort((a, b) => a.timestamp - b.timestamp).map((row) => ({
      timestamp: row.timestamp,
      positions: row.teams.map((team) => team.n ? { x: team.x / team.n, y: team.y / team.n } : null),
    }));
    if (samples.length) return samples;
    return fallbackTimeline.map((row) => ({
      timestamp: row.start_seconds,
      positions: [0, 1].map((team) => {
        const position = row[`team_${team}`]?.average_position;
        return position ? { x: position.x_percent_of_pitch / 100, y: position.y_percent_of_pitch / 100 } : null;
      }),
    }));
  }, [matchData, fallbackTimeline]);
  let low = 0;
  let high = timeline.length - 1;
  let currentIndex = 0;
  while (low <= high) {
    const mid = Math.floor((low + high) / 2);
    if (timeline[mid].timestamp <= time) { currentIndex = mid; low = mid + 1; }
    else high = mid - 1;
  }
  const current = timeline[currentIndex];
  const points = [0, 1].map((team) => timeline.slice(0, currentIndex + 1).map((row) => row.positions[team]).filter(Boolean));
  const toX = (x) => 20 + x * 680;
  const toY = (y) => 20 + y * 370;

  useEffect(() => {
    if (!playing) return undefined;
    const step = (now) => {
      if (previousRef.current == null) previousRef.current = now;
      const elapsed = (now - previousRef.current) / 1000;
      previousRef.current = now;
      accumulatedRef.current += elapsed;
      if (accumulatedRef.current >= 0.1 || playheadRef.current + accumulatedRef.current >= duration) {
        const next = Math.min(duration, playheadRef.current + accumulatedRef.current);
        accumulatedRef.current = 0;
        playheadRef.current = next;
        setTime(next);
      }
      frameRef.current = requestAnimationFrame(step);
    };
    frameRef.current = requestAnimationFrame(step);
    return () => {
      if (frameRef.current) cancelAnimationFrame(frameRef.current);
      previousRef.current = null;
      accumulatedRef.current = 0;
    };
  }, [playing, duration]);
  useEffect(() => {
    if (playing && time >= duration) setPlaying(false);
  }, [playing, time, duration]);

  const activePositions = current?.positions || [null, null];
  return (
    <div className="centroid-replay">
      {!timeline.length ? <div className="empty-state">Centroid positions are unavailable for this match.</div> : (
        <>
          <div className="pitch-frame">
            <PitchBackground width={720} height={410} padding={20}>
              {[0, 1].map((team) => {
                const track = points[team];
                const position = activePositions[team];
                return <g key={team}>
                  {track.length > 1 && <polyline points={track.map((p) => `${toX(p.x)},${toY(p.y)}`).join(' ')} fill="none" stroke={TEAM_COLORS[team]} strokeWidth="3" strokeOpacity=".55" />}
                  {position && <g>
                    <circle cx={toX(position.x)} cy={toY(position.y)} r="10" fill={TEAM_COLORS[team]} stroke="#fff" strokeWidth="2" />
                    <text x={toX(position.x)} y={toY(position.y) + 4} textAnchor="middle" fill="#06121d" fontSize="8" fontWeight="bold">T{team}</text>
                  </g>}
                </g>;
              })}
            </PitchBackground>
          </div>
          <div className="replay-controls">
            <button type="button" onClick={() => { if (time >= duration) { playheadRef.current = 0; setTime(0); } setPlaying((v) => !v); }} title={playing ? 'Pause' : 'Play'}>{playing ? <Pause size={15} /> : <Play size={15} />}</button>
            <button type="button" onClick={() => { setPlaying(false); playheadRef.current = 0; setTime(0); }} title="Restart"><RotateCcw size={14} /></button>
            <input type="range" min="0" max={duration || 1} step="0.1" value={Math.min(time, duration)} onChange={(e) => { const next = Number(e.target.value); setPlaying(false); playheadRef.current = next; accumulatedRef.current = 0; setTime(next); }} />
            <span>{fmt(time, 1)}s / {fmt(duration, 1)}s</span>
          </div>
          <div className="replay-legend"><span><i style={{ background: TEAM_COLORS[0] }} /> Team 0 centroid</span><span><i style={{ background: TEAM_COLORS[1] }} /> Team 1 centroid</span><span>Sample: {current ? `${fmt(current.timestamp, 2)}s` : '—'}</span></div>
        </>
      )}
    </div>
  );
}

// 3x3 Territorial Dominance Grid
function TerritorialGrid({ occupancy }) {
  const t0Zones = occupancy?.team_0?.zones || [];
  const t1Zones = occupancy?.team_1?.zones || [];

  const getZoneObs = (list, name) => list.find((z) => z.zone === name)?.observation_share_pct ?? 0;

  const zoneNames = [
    ['x_third_1_y_lane_1', 'x_third_1_y_lane_2', 'x_third_1_y_lane_3'],
    ['x_third_2_y_lane_1', 'x_third_2_y_lane_2', 'x_third_2_y_lane_3'],
    ['x_third_3_y_lane_1', 'x_third_3_y_lane_2', 'x_third_3_y_lane_3'],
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
              const [third, lane] = cell.zone.match(/x_third_(\d)_y_lane_(\d)/)?.slice(1) || [];
              const label = third ? `third ${third} · lane ${lane}` : cell.zone;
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
            <span>← X THIRD 1</span>
            <span>X THIRD 2</span>
            <span>X THIRD 3 →</span>
          </div>
        </div>
      ))}
    </div>
  );
}

// 12x7 Spatial Density Heatmaps
function TeamSpatialHeatmaps({ teams = {}, framesProcessed = 0 }) {
  const h0 = teams?.team_0?.heatmap?.counts;
  const h1 = teams?.team_1?.heatmap?.counts;
  if (!Array.isArray(h0) || !Array.isArray(h1) || !h0.length || !h1.length) {
    return <div className="empty-state">Spatial density heatmap data is unavailable for this match.</div>;
  }

  const allVals = [...h0.flat(), ...h1.flat()].map((v) => Number(v) || 0);
  const vmax = Math.max(1, ...allVals);
  const rows = h0.length;
  const cols = h0[0]?.length || 12;
  const w = 720;
  const h = 420;
  const cw = w / cols;
  const ch = h / rows;

  const cellColor = (val, teamId) => {
    const t = Math.pow(Math.max(0, val) / vmax, 0.72);
    const bg = [13, 38, 30];
    const target = teamId === 0 ? [56, 189, 248] : [244, 114, 182];
    const rgb = bg.map((b, i) => Math.round(b + t * (target[i] - b)));
    return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
  };

  return (
    <div>
      <div className="territorial-wrapper">
        {[0, 1].map((teamId) => {
          const teamObj = teams[`team_${teamId}`] || {};
          const mat = teamId === 0 ? h0 : h1;
          const totalObs = teamObj.player_observations ?? mat.flat().reduce((a, b) => a + (Number(b) || 0), 0);
          return (
            <div key={teamId} className="territorial-grid">
              <div className="tg-title">
                <i style={{ width: 8, height: 8, borderRadius: '50%', background: TEAM_COLORS[teamId], display: 'inline-block' }} />
                <span>Team {teamId} ({teamId === 0 ? 'Cyan' : 'Pink'}) — {fmt(totalObs, 0)} Observations</span>
              </div>
              <div style={{ padding: '10px' }}>
                <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block', borderRadius: 8, overflow: 'hidden' }}>
                  {/* Heatmap cells */}
                  {mat.map((row, r) =>
                    row.map((rawVal, c) => {
                      const val = Number(rawVal) || 0;
                      return (
                        <rect
                          key={`cell-${r}-${c}`}
                          x={c * cw}
                          y={r * ch}
                          width={cw}
                          height={ch}
                          fill={cellColor(val, teamId)}
                          stroke="#2e5a48"
                          strokeWidth="0.75"
                        >
                          <title>{`Team ${teamId} · Zone (${r + 1}, ${c + 1}): ${val.toLocaleString()} observations`}</title>
                        </rect>
                      );
                    })
                  )}
                  {/* Pitch lines overlay (drawn under numbers so counts remain crisp) */}
                  <g fill="none" stroke="rgba(226, 232, 240, 0.72)" strokeWidth="1.8" pointerEvents="none">
                    <rect x="1" y="1" width={w - 2} height={h - 2} />
                    <line x1={w / 2} y1="1" x2={w / 2} y2={h - 1} />
                    <circle cx={w / 2} cy={h / 2} r={h * 0.18} />
                    <rect x="1" y={h * 0.23} width={w * 0.15} height={h * 0.54} />
                    <rect x={w - w * 0.15 - 1} y={h * 0.23} width={w * 0.15} height={h * 0.54} />
                  </g>
                  {/* Cell observation counts */}
                  {mat.map((row, r) =>
                    row.map((rawVal, c) => {
                      const val = Number(rawVal) || 0;
                      const darkText = val >= vmax * 0.55;
                      return (
                        <text
                          key={`txt-${r}-${c}`}
                          x={c * cw + cw / 2}
                          y={r * ch + ch / 2 + 4}
                          textAnchor="middle"
                          fontSize="11.5"
                          fontWeight="700"
                          fill={darkText ? '#0f172a' : '#f8fafc'}
                          pointerEvents="none"
                        >
                          {val}
                        </text>
                      );
                    })
                  )}
                </svg>
              </div>
            </div>
          );
        })}
      </div>
      <p className="chart-footnote" style={{ marginTop: '10px' }}>
        Observed player positions across {fmt(framesProcessed, 0)} sampled frames (Peak cell density = {fmt(vmax, 0)} observations). Coordinates reflect uncalibrated 12,000 × 7,000 pitch units.
      </p>
    </div>
  );
}

// Single Player Trajectory & Heatmap Pitch
function SinglePlayerPitch({ player, players = [], pitchW = 720, pitchH = 410, padding = 20 }) {
  const trajectories = players.length ? players.filter((p) => p?.trajectory?.length) : (player?.trajectory?.length ? [player] : []);
  if (!trajectories.length) {
    return (
      <div className="empty-state" style={{ padding: '60px 20px' }}>
        No trajectory coordinates available for the selected tracks.
      </div>
    );
  }

  const toSvgX = (x) => padding + (x / PITCH_W) * (pitchW - 2 * padding);
  const toSvgY = (y) => padding + (y / PITCH_H) * (pitchH - 2 * padding);
  const colors = ['#57c7ff', '#ff6ea8', '#82e2b7', '#ffc76b', '#a994ff', '#ff8e75'];

  return (
    <div className="pitch-frame">
      <PitchBackground width={pitchW} height={pitchH} padding={padding}>
        {trajectories.map((item, index) => {
          const traj = item.trajectory;
          const color = colors[index % colors.length];
          const path = traj.map((pt) => `${toSvgX(pt.x)},${toSvgY(pt.y)}`).join(' ');
          return <g key={item.track_id}>
            {traj.length > 1 && <polyline points={path} fill="none" stroke={color} strokeWidth="2.5" strokeOpacity=".55" strokeDasharray="3 3" />}
            {traj.map((pt, i) => <circle key={i} cx={toSvgX(pt.x)} cy={toSvgY(pt.y)} r="4" fill={color} opacity=".3" />)}
            <circle cx={toSvgX(traj[0].x)} cy={toSvgY(traj[0].y)} r="6" fill={color} stroke="#061a12" strokeWidth="2" />
            <circle cx={toSvgX(traj.at(-1).x)} cy={toSvgY(traj.at(-1).y)} r="6" fill={color} stroke="#fff" strokeWidth="2" />
          </g>;
        })}
      </PitchBackground>
      <div className="pitch-caption">
        {trajectories.map((item, index) => <span key={item.track_id}><i style={{ background: colors[index % colors.length] }} /> #{item.track_id} · {item.trajectory.length} samples</span>)}
      </div>
    </div>
  );
}

// Passing Network Pitch
function PassingNetworkPitch({ passingNetwork = [] }) {
  const [visibleCount, setVisibleCount] = useState(15);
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
            {passingNetwork.slice(0, visibleCount).map((edge, i) => (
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
      <div className="list-pagination">
        <span>Showing {Math.min(visibleCount, passingNetwork.length)} of {passingNetwork.length} links</span>
        {visibleCount < passingNetwork.length && <button className="button-secondary" onClick={() => setVisibleCount((n) => n + 15)}>Show 15 more</button>}
      </div>
    </div>
  );
}

// Upload Panel
function UploadPanel({ onJobCreated, busy, recentJobs = [], onSelectJob, onDeleteJob }) {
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
            <div className="recent-analysis-row" key={item.job_id}>
              <button className="recent-analysis" onClick={() => onSelectJob?.(item.job_id)}>
                <span className="recent-analysis-icon"><FileVideo size={16} /></span>
                <span className="recent-analysis-copy">
                  <b>{item.original_filename || item.job_id.slice(0, 8)}</b>
                  <small>{item.status} · {new Date(item.created_at).toLocaleString()}</small>
                </span>
                <span className={`recent-dot ${item.status}`} />
              </button>
              <button className="recent-delete-button" type="button" title={`Delete ${item.original_filename || 'match'} and its stored files`}
                aria-label={`Delete ${item.original_filename || 'match'} and its stored files`}
                disabled={['queued', 'processing'].includes(item.status)} onClick={() => onDeleteJob?.(item)}>
                <Trash2 size={15} />
              </button>
            </div>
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
            <div className="chat-bubble">
              {m.role === 'assistant'
                ? <div className="chat-markdown"><Suspense fallback={<span>Formatting response…</span>}><ReactMarkdown remarkPlugins={[remarkGfm, remarkBreakTags]} components={CHAT_MARKDOWN_COMPONENTS}>{m.content}</ReactMarkdown></Suspense></div>
                : m.content}
            </div>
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
function TabOverview({ analytics, matchData, seekTimestamp }) {
  const overview = analytics.overview || {};
  const advanced = analytics.advanced || {};
  const possession = advanced.possession || {};
  const spatial = advanced.spatial_control_proxy || {};
  const duration = overview.duration_seconds || 30;

  const accountedSeconds = Number(possession.sampled_clip_seconds_accounted) || 0;
  const team0ControlSeconds = Number(possession.team_0_controlled_seconds_estimate) || 0;
  const team1ControlSeconds = Number(possession.team_1_controlled_seconds_estimate) || 0;
  const assignedControlSeconds = team0ControlSeconds + team1ControlSeconds;
  // Show the split among observed/assigned control even when full-clip coverage
  // is low. The card labels this denominator explicitly; the bar below shows
  // how much of the sampled clip remains unassigned.
  const t0Pct = assignedControlSeconds ? (team0ControlSeconds / assignedControlSeconds) * 100 : null;
  const t1Pct = assignedControlSeconds ? (team1ControlSeconds / assignedControlSeconds) * 100 : null;
  const possessionSupported = possession.status === 'experimental_estimate';
  const assignedCoveragePct = possession.assigned_control_coverage_pct
    ?? (accountedSeconds ? (assignedControlSeconds / accountedSeconds) * 100 : null);
  const t0BarPct = accountedSeconds ? (team0ControlSeconds / accountedSeconds) * 100 : 0;
  const t1BarPct = accountedSeconds ? (team1ControlSeconds / accountedSeconds) * 100 : 0;
  const unassignedPct = Math.max(0, 100 - t0BarPct - t1BarPct);

  const shapeTimeline = advanced.team_shape_timeline || [];
  const avgCompactness0 = shapeTimeline.length
    ? shapeTimeline.reduce((acc, w) => acc + (w.team_0?.compactness_index_0_100 || 0), 0) / shapeTimeline.length
    : 50;
  const avgCompactness1 = shapeTimeline.length
    ? shapeTimeline.reduce((acc, w) => acc + (w.team_1?.compactness_index_0_100 || 0), 0) / shapeTimeline.length
    : 50;

  return (
    <div className="tab-content">
      {/* KPI Cards */}
      <div className="metrics-grid">
        <MetricCard
          label="Estimated Possession (assigned time)"
          value={assignedControlSeconds > 0 ? `${fmt(t0Pct, 0)}% : ${fmt(t1Pct, 0)}%` : 'No assigned samples'}
          detail={assignedControlSeconds > 0
            ? `T0 ${fmt(team0ControlSeconds)}s | T1 ${fmt(team1ControlSeconds)}s · ${fmt(assignedCoveragePct, 1)}% of clip assigned${possessionSupported ? '' : ' · low coverage'} `
            : 'No player control samples were assigned'}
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
          <div className="panel-eyebrow" style={{ margin: 0 }}>ESTIMATED CONTROL TIME ACROSS SAMPLED CLIP</div>
          <span style={{ fontSize: '11px', color: '#889bb4' }}>
            {unassignedPct > 0.5
              ? `${fmt(unassignedPct, 1)}% unassigned · card split is among assigned samples`
              : 'Team percentages are estimated from ball-to-player proximity'}
          </span>
        </div>
        <div className="possession-split">
          <div className="possession-split-seg t0" style={{ width: `${t0BarPct}%` }}>
            {t0BarPct >= 10 ? `Team 0 (${fmt(t0BarPct)}%)` : ''}
          </div>
          {unassignedPct > 0 && (
            <div className="possession-split-seg un" style={{ width: `${unassignedPct}%` }}>
              {unassignedPct >= 10 ? `Unassigned (${fmt(unassignedPct)}%)` : ''}
            </div>
          )}
          <div className="possession-split-seg t1" style={{ width: `${t1BarPct}%` }}>
            {t1BarPct >= 10 ? `Team 1 (${fmt(t1BarPct)}%)` : ''}
          </div>
        </div>
        <div className="possession-legend">
          <span><i style={{ background: TEAM_COLORS[0] }} /> Team 0 ({fmt(possession.team_0_controlled_seconds_estimate)}s)</span>
          <span><i style={{ background: TEAM_COLORS[1] }} /> Team 1 ({fmt(possession.team_1_controlled_seconds_estimate)}s)</span>
          <span><i style={{ background: '#1d2b3e' }} /> Unassigned / unobserved</span>
        </div>
      </div>

      {/* Main Pitch Replay with Scrubber */}
      <div className="panel" id="pitch-replay-panel">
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
          seekTimestamp={seekTimestamp}
        />
      </div>

      {/* Centroid Pitch Replay & Ball Trajectory Flow */}
      <div className="content-grid two-col">
        <div className="panel">
          <div className="panel-head">
            <div>
              <div className="panel-eyebrow">TEAM FLOW</div>
              <h3>Team Centroid Position Replay</h3>
            </div>
            <Pill tone="cyan">Position over video time</Pill>
          </div>
          <CentroidPitchReplay matchData={matchData} fallbackTimeline={analytics.timeline || []} duration={duration} />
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
  const [selectedTrackId, setSelectedTrackId] = useState(null);
  const [teamFilter, setTeamFilter] = useState('all');
  const [search, setSearch] = useState('');
  const [sort, setSort] = useState('observations');
  const [selectedTrackIds, setSelectedTrackIds] = useState([]);
  const [visiblePlayerCount, setVisiblePlayerCount] = useState(50);
  const [showReplay, setShowReplay] = useState(false);
  const [showReplayPlayers, setShowReplayPlayers] = useState(true);
  const [showReplayBall, setShowReplayBall] = useState(false);

  const focusPlayer = (trackId) => {
    setSelectedTrackId(trackId);
    setSelectedTrackIds((ids) => ids.some((id) => String(id) === String(trackId)) ? ids : [...ids, trackId]);
  };
  const toggleMapTrack = (trackId) => {
    const isSelected = selectedTrackIds.some((id) => String(id) === String(trackId));
    if (!isSelected) {
      setSelectedTrackIds((ids) => ids.some((id) => String(id) === String(trackId)) ? ids : [...ids, trackId]);
      setSelectedTrackId(trackId);
      return;
    }

    const remainingIds = selectedTrackIds.filter((id) => String(id) !== String(trackId));
    setSelectedTrackIds(remainingIds);
    setSelectedTrackId((current) => String(current) === String(trackId) ? (remainingIds.at(-1) ?? null) : current);
  };

  const allPlayers = analytics.players || [];
  const filteredPlayers = useMemo(() => {
    const query = search.trim().replace(/^#/, '');
    return allPlayers
      .filter((p) => teamFilter === 'all' || String(p.team) === teamFilter)
      .filter((p) => String(p.track_id).includes(query))
      .sort((a, b) => {
        if (query) {
          const rank = (trackId) => String(trackId) === query ? 0 : String(trackId).startsWith(query) ? 1 : 2;
          const relevance = rank(a.track_id) - rank(b.track_id);
          if (relevance) return relevance;
        }
        if (sort === 'observations') return (b.observations || 0) - (a.observations || 0);
        if (sort === 'movement') return (b.movement_proxy?.observed_path_length_coordinate_units || 0) - (a.movement_proxy?.observed_path_length_coordinate_units || 0);
        if (sort === 'time') return (b.track_span_seconds || 0) - (a.track_span_seconds || 0);
        return 0;
      });
  }, [allPlayers, teamFilter, search, sort]);

  const isSearchingPlayers = search.trim().length > 0;
  const quickPlayers = filteredPlayers.slice(0, 24);
  const rosterPlayers = isSearchingPlayers ? filteredPlayers : filteredPlayers.slice(0, visiblePlayerCount);

  useEffect(() => setVisiblePlayerCount(50), [teamFilter, search, sort]);

  const selectedPlayerMeta = useMemo(() => {
    return allPlayers.find((p) => p.track_id === selectedTrackId);
  }, [allPlayers, selectedTrackId]);

  const selectedPlayerTraj = useMemo(() => {
    if (!matchData?.players) return null;
    return matchData.players.find((p) => p.track_id === selectedTrackId);
  }, [matchData, selectedTrackId]);
  const selectedMapTracks = useMemo(() => {
    const ids = new Set(selectedTrackIds.map(String));
    return (matchData?.players || []).filter((p) => ids.has(String(p.track_id)));
  }, [matchData, selectedTrackIds]);
  const replayMatchData = useMemo(() => ({
    players: showReplayPlayers ? selectedMapTracks : [],
  }), [selectedMapTracks, showReplayPlayers]);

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
          {quickPlayers.map((p) => {
            const isSel = selectedTrackIds.some((id) => String(id) === String(p.track_id));
            const isPink = p.team === 1;
            return (
              <button
                key={p.track_id}
                className={`player-chip ${isSel ? 'active' : ''} ${isPink ? 'pink' : ''}`}
                onClick={() => toggleMapTrack(p.track_id)}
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
            <div className="map-selection-tools">
              <span>{selectedTrackIds.length} track{selectedTrackIds.length === 1 ? '' : 's'} selected for map</span>
              <label className="toggle-control"><input type="checkbox" checked={showReplay} onChange={(e) => setShowReplay(e.target.checked)} /> Animated pitch replay</label>
            </div>
            <SinglePlayerPitch players={selectedMapTracks} />
            {showReplay && <>
              <div className="map-selection-tools replay-toggles">
                <label className="toggle-control"><input type="checkbox" checked={showReplayPlayers} onChange={(e) => setShowReplayPlayers(e.target.checked)} /> Selected players</label>
                <label className="toggle-control"><input type="checkbox" checked={showReplayBall} onChange={(e) => setShowReplayBall(e.target.checked)} /> Ball</label>
              </div>
            <PitchReplay matchData={replayMatchData} ballTrajectory={showReplayBall ? analytics.ball_analytics?.trajectory || [] : []} duration={analytics.overview?.duration_seconds || 30} />
            </>}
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
          <span className="count-chip">Click a row or chip to add/remove it from the map</span>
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
                <th>Map</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {rosterPlayers.map((p) => (
                <tr
                  key={p.track_id}
                  onClick={() => toggleMapTrack(p.track_id)}
                  style={{
                    cursor: 'pointer',
                    background: selectedTrackIds.some((id) => String(id) === String(p.track_id)) ? 'rgba(87,199,255,0.08)' : 'transparent',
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
                    <input aria-label={`${selectedTrackIds.some((id) => String(id) === String(p.track_id)) ? 'Remove' : 'Add'} track ${p.track_id} ${selectedTrackIds.some((id) => String(id) === String(p.track_id)) ? 'from' : 'to'} movement map`} type="checkbox" checked={selectedTrackIds.some((id) => String(id) === String(p.track_id))}
                      onClick={(e) => e.stopPropagation()}
                      onChange={() => toggleMapTrack(p.track_id)} />
                  </td>
                  <td>
                    <button
                      className="button-secondary"
                      style={{ padding: '4px 8px', fontSize: '10px' }}
                      onClick={(e) => {
                        e.stopPropagation();
                        focusPlayer(p.track_id);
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
        <div className="list-pagination">
          <span>{isSearchingPlayers ? `Showing all ${filteredPlayers.length} matching players` : `Showing ${Math.min(visiblePlayerCount, filteredPlayers.length)} of ${filteredPlayers.length} tracked players`}</span>
          <div>
            {!isSearchingPlayers && visiblePlayerCount > 50 && <button className="button-secondary" onClick={() => setVisiblePlayerCount(50)}>Show less</button>}
            {!isSearchingPlayers && visiblePlayerCount < filteredPlayers.length && <button className="button-secondary" onClick={() => setVisiblePlayerCount((n) => n + 50)}>Show 50 more</button>}
          </div>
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
    t0CentroidY: w.team_0?.centroid_pct?.y ?? null,
    t1CentroidY: w.team_1?.centroid_pct?.y ?? null,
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
        <TerritorialGrid occupancy={zoneOccupancy} />
      </div>

      {/* 12x7 Spatial Density Heatmaps */}
      <div className="panel">
        <div className="panel-head">
          <div>
            <div className="panel-eyebrow">SPATIAL DENSITY HEATMAPS (12×7 PITCH GRID)</div>
            <h3><Flame size={18} /> Team Spatial Density Heatmaps</h3>
          </div>
          <Pill tone="cyan">7×12 Observation Grid</Pill>
        </div>
        <TeamSpatialHeatmaps
          teams={analytics.teams || {}}
          framesProcessed={analytics.overview?.frames_processed || 0}
        />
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
  const [passCount, setPassCount] = useState(10);
  const [carryCount, setCarryCount] = useState(10);
  const [turnoverCount, setTurnoverCount] = useState(10);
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
              {candidatePasses.slice(0, passCount).map((p, i) => (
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
          {candidatePasses.length > 10 && <div className="list-pagination"><span>Showing {Math.min(passCount, candidatePasses.length)} of {candidatePasses.length}</span>{passCount < candidatePasses.length && <button className="button-secondary" onClick={() => setPassCount((n) => n + 10)}>Show 10 more</button>}</div>}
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
              {(ballCarries.candidate_carries || []).slice(0, carryCount).map((c, i) => (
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
          {(ballCarries.candidate_carries || []).length > 10 && <div className="list-pagination"><span>Showing {Math.min(carryCount, ballCarries.candidate_carries.length)} of {ballCarries.candidate_carries.length}</span>{carryCount < ballCarries.candidate_carries.length && <button className="button-secondary" onClick={() => setCarryCount((n) => n + 10)}>Show 10 more</button>}</div>}
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          <div><div className="panel-eyebrow">TRANSITION CANDIDATES</div><h3>Candidate Possession Changes</h3></div>
          <span className="count-chip">{candidateTurnovers.length} candidates</span>
        </div>
        {candidateTurnovers.length ? <div className="event-list">
          {candidateTurnovers.slice(0, turnoverCount).map((item, index) => <div className="event-row" key={`${item.timestamp_seconds}-${index}`}>
            <span>{seconds(item.timestamp_seconds)}</span><b>Team {item.from_team} → Team {item.to_team}</b>
            <span>Track #{item.from_track_id} → Track #{item.to_track_id}</span><Pill tone="amber">Candidate</Pill>
          </div>)}
        </div> : <div className="empty-state">No transition candidates recorded.</div>}
        {candidateTurnovers.length > 10 && <div className="list-pagination"><span>Showing {Math.min(turnoverCount, candidateTurnovers.length)} of {candidateTurnovers.length}</span>{turnoverCount < candidateTurnovers.length && <button className="button-secondary" onClick={() => setTurnoverCount((n) => n + 10)}>Show 10 more</button>}</div>}
      </div>
    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════
// TAB 5: KEY MOMENTS
// ════════════════════════════════════════════════════════════════════════
function TabKeyMoments({ jobId, analytics, onSelectTimestamp }) {
  const [enrichedMoments, setEnrichedMoments] = useState(null);
  const [loadingMoments, setLoadingMoments] = useState(false);

  useEffect(() => {
    if (!jobId) return undefined;
    let active = true;
    setLoadingMoments(true);
    api(`/api/jobs/${jobId}/key-moments`)
      .then((res) => {
        if (active && Array.isArray(res?.key_moments) && res.key_moments.length) {
          setEnrichedMoments(res.key_moments);
        }
      })
      .catch(() => {
        if (active) setEnrichedMoments(null);
      })
      .finally(() => {
        if (active) setLoadingMoments(false);
      });
    return () => { active = false; };
  }, [jobId]);

  const advanced = analytics.advanced || {};
  const events = advanced.events || {};
  const shapeTimeline = advanced.team_shape_timeline || [];
  const candidateTurnovers = events.candidate_turnovers || [];
  const candidateShots = events.shots_and_xg?.candidate_shots || [];
  const candidateCarries = advanced.ball_carries?.candidate_carries || [];

  const fallbackMoments = useMemo(() => {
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

  const keyMoments = useMemo(() => {
    if (enrichedMoments?.length) {
      return enrichedMoments.map((m) => ({
        id: m.id,
        timestamp: m.timestamp_seconds,
        title: m.title,
        category: m.mechanism_label || m.category,
        badge: m.badge || 'info',
        zone: m.zone,
        desc: m.explanation || m.rule_explanation,
        suggestion: m.coaching_suggestion,
        openOptions: m.open_passing_options || [],
        metrics: m.metrics || {},
      }));
    }
    return fallbackMoments;
  }, [enrichedMoments, fallbackMoments]);

  return (
    <div className="tab-content">
      <div className="section-header">
        <div>
          <h2>Automated Tactical Key Moments</h2>
          <p>
            Spatial reconstruction of probable duels/turnovers, unmarked passing alternatives, breakout carries, shape stretches, and candidate shots.
          </p>
        </div>
        <span className="count-chip">
          {loadingMoments ? 'Analyzing context…' : `${keyMoments.length} Key Moments`}
        </span>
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
              <div style={{ display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap' }}>
                {moment.zone && <span className="count-chip">{moment.zone}</span>}
                <span className={`moment-badge ${moment.badge}`}>{moment.category}</span>
                <span className="moment-time">
                  <Clock3 size={13} /> {fmt(moment.timestamp, 1)}s
                </span>
              </div>
            </div>
            <p className="moment-desc">{moment.desc}</p>
            {moment.openOptions?.length > 0 && (
              <div className="moment-open-option">
                <b>Alternative Open Option:</b> Track #{moment.openOptions[0].track_id} unmarked
                {' '}({moment.openOptions[0].zone} · nearest defender {fmt(moment.openOptions[0].nearest_opponent_dist_units, 0)} u · lane clearance {fmt(moment.openOptions[0].lane_clearance_units, 0)} u)
              </div>
            )}
            {moment.suggestion && (
              <div className="moment-suggestion">
                <b>Coaching Takeaway:</b> {moment.suggestion}
              </div>
            )}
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
  const [reportBusy, setReportBusy] = useState(false);
  const [reportError, setReportError] = useState('');
  const shouldScrollToReplay = useRef(false);
  const overview = analytics.overview || {};

  async function handleDownloadReport() {
    if (reportBusy) return;
    setReportBusy(true);
    setReportError('');
    try {
      const res = await api(`/api/jobs/${jobId}/report`, { method: 'POST' });
      const link = document.createElement('a');
      link.href = `${API_BASE}${res.download_url}`;
      link.download = res.filename || 'match_report.docx';
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    } catch (e) {
      setReportError(e.message || 'Could not generate match report.');
    } finally {
      setReportBusy(false);
    }
  }

  function handleSelectMoment(ts) {
    setTargetTimestamp(ts);
    shouldScrollToReplay.current = true;
    setActiveTab('overview');
  }

  useEffect(() => {
    if (activeTab !== 'overview' || !shouldScrollToReplay.current) return;
    const frame = requestAnimationFrame(() => {
      document.getElementById('pitch-replay-panel')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      shouldScrollToReplay.current = false;
    });
    return () => cancelAnimationFrame(frame);
  }, [activeTab, targetTimestamp]);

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
          <button
            type="button"
            className="button-primary link-button"
            onClick={handleDownloadReport}
            disabled={reportBusy}
          >
            {reportBusy
              ? <><LoaderCircle className="spin" size={14} /> Generating report…</>
              : <><FileText size={14} /> Full Match Report (.docx)</>}
          </button>
          <a className="button-secondary link-button" href={`${API_BASE}/api/jobs/${jobId}/files/analytics.json`} download>
            Export analytics JSON <ArrowUpRight size={14} />
          </a>
          <a className="button-secondary link-button" href={`${API_BASE}/api/jobs/${jobId}/files/meaningful_match.json`} download>
            Match coordinates <ArrowUpRight size={14} />
          </a>
        </div>
      </section>
      {reportError && (
        <div className="global-error" style={{ position: 'static', marginBottom: '16px' }}>
          <CircleAlert size={16} />{reportError}
          <button onClick={() => setReportError('')}><X size={15} /></button>
        </div>
      )}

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
          seekTimestamp={targetTimestamp}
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
          jobId={jobId}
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

  async function removeMatch(item) {
    const name = item.original_filename || item.job_id;
    if (!window.confirm(`Delete “${name}” and all of its uploaded video and analysis files from storage? This cannot be undone.`)) return;
    try {
      await api(`/api/jobs/${item.job_id}`, { method: 'DELETE' });
      setRecentJobs((items) => items.filter((match) => match.job_id !== item.job_id));
      if (jobId === item.job_id) reset();
    } catch (error) {
      setGlobalError(error.message || 'Could not delete this match.');
    }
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
              <div key={item.job_id} className="recent-side-item">
                <button
                  className={`side-link recent-side-link ${jobId === item.job_id ? 'side-active' : ''}`}
                  title={item.original_filename || item.job_id}
                  onClick={() => selectJob(item.job_id)}
                >
                  <FileVideo size={15} />
                  <span>{(item.original_filename || item.job_id).slice(0, 20)}</span>
                  <i className={`recent-dot ${item.status}`} />
                </button>
                <button className="recent-delete-button" type="button" title={`Delete ${item.original_filename || 'match'} and its stored files`}
                  aria-label={`Delete ${item.original_filename || 'match'} and its stored files`}
                  disabled={['queued', 'processing'].includes(item.status)} onClick={() => removeMatch(item)}>
                  <Trash2 size={14} />
                </button>
              </div>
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
            onDeleteJob={removeMatch}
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
