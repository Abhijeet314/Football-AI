# PitchIQ Pro — Match Tactical Analysis Guide & Feature Reference

**PitchIQ Pro (Intelligent Sports Analytics Assistant)** is an end-to-end computer-vision and tactical-intelligence platform designed for football (soccer) coaches, performance analysts, and sports scientists. It processes raw match video footage, automatically extracts 2D top-down pitch coordinates for all players and the ball, and derives coach-level tactical analytics, physical loads, and interactive visualizations.

---

## Table of Contents
1. [Core Architecture & How It Works](#1-core-architecture--how-it-works)
2. [Complete Match Analysis Features](#2-complete-match-analysis-features)
   - [Feature 1: Interactive Pitch Replay & Position Scrubber](#feature-1-interactive-pitch-replay--position-scrubber)
   - [Feature 2: Team Centroid Replay (Macro Team Flow)](#feature-2-team-centroid-replay-macro-team-flow)
   - [Feature 3: Ball Possession & Control Split](#feature-3-ball-possession--control-split)
   - [Feature 4: Territorial Dominance & 3×3 Zone Occupancy Matrix](#feature-4-territorial-dominance--33-zone-occupancy-matrix)
   - [Feature 5: Spatial Control Proxy (Voronoi Pitch Area Share)](#feature-5-spatial-control-proxy-voronoi-pitch-area-share)
   - [Feature 6: Team Shape Compactness Index](#feature-6-team-shape-compactness-index)
   - [Feature 7: Pitch Width Spread & Longitudinal Stretch](#feature-7-pitch-width-spread--longitudinal-stretch)
   - [Feature 8: Five-Second Formation & Line Structure Evolution](#feature-8-five-second-formation--line-structure-evolution)
   - [Feature 9: Passing Network & Candidate Linkages](#feature-9-passing-network--candidate-linkages)
   - [Feature 10: Ball Carries & Progressive Runs](#feature-10-ball-carries--progressive-runs)
   - [Feature 11: Candidate Turnovers & Transition Events](#feature-11-candidate-turnovers--transition-events)
   - [Feature 12: Pressure & Proximity Proxy](#feature-12-pressure--proximity-proxy)
   - [Feature 13: Candidate Shots & Goal Threat Motion](#feature-13-candidate-shots--goal-threat-motion)
   - [Feature 14: Individual Player Trajectory & Heatmap](#feature-14-individual-player-trajectory--heatmap)
   - [Feature 15: Individual Physical Movement & Speed Proxies](#feature-15-individual-physical-movement--speed-proxies)
   - [Feature 16: Automated Key Tactical Moments](#feature-16-automated-key-tactical-moments)
   - [Feature 17: AI Coach Assistant (LLM Powered by Groq / LLaMA 3.3)](#feature-17-ai-coach-assistant-llm-powered-by-groq--llama-33)
   - [Feature 18: Telemetry & JSON Export](#feature-18-telemetry--json-export)
3. [Practical Coaching Use-Cases & Matchday Workflow](#3-practical-coaching-use-cases--matchday-workflow)
4. [Interpreting Units & Data Caveats](#4-interpreting-units--data-caveats)

---

## 1. Core Architecture & How It Works

```
+--------------------+      +-------------------------------------------+
|  Raw Match Video   | ---> | 1. Player & Ball Detection (YOLO ONNX)    |
| (MP4, MKV, MOV...) |      | 2. Pitch Keypoints (Homography Matrix)    |
+--------------------+      | 3. Team Classification (SigLIP + UMAP)    |
                            | 4. Multi-Object Tracking (ByteTrack)      |
                            +-------------------------------------------+
                                                  |
                                                  v
                            +-------------------------------------------+
                            | 2D Homography Coordinate Transformation   |
                            | Pitch Space: 12,000 x 7,000 units         |
                            +-------------------------------------------+
                                                  |
                                                  v
                            +-------------------------------------------+
                            | Advanced Tactical Analytics Engine        |
                            | (Compactness, Voronoi, Carries, Passes)   |
                            +-------------------------------------------+
                                                  |
                     +----------------------------+----------------------------+
                     v                                                         v
    +---------------------------------+                       +----------------------------------+
    |   Interactive Web Dashboard     |                       | AI Coach Assistant (Groq LLaMA)  |
    | (Replays, Charts, Lists, KPIs)  |                       | (Natural Language Match Analyst) |
    +---------------------------------+                       +----------------------------------+
```

1. **Local Object Detection**: Uses high-performance local ONNX models running on CUDA GPU or CPU to detect players, goalkeepers, referees, and the ball.
2. **Pitch Calibration**: Detects 32 field keypoints to construct a homography matrix that maps video pixels onto a standard 2D tactical football pitch (`12,000 x 7,000` standard coordinate frame).
3. **Team Separation**: Uses SigLIP vision-language embeddings, UMAP dimensionality reduction, and K-Means clustering to distinguish Team 0 from Team 1 based on kit colours.
4. **Trajectory & Temporal Filtering**: ByteTrack associates detections over time, and heuristic tracklet stitching prevents ID fragmentation.

---

## 2. Complete Match Analysis Features

---

### Feature 1: Interactive Pitch Replay & Position Scrubber
* **What it does**: Provides a synchronized 2D top-down view of the pitch with an interactive video scrubber timeline (Play/Pause, scrub slider, and timestamp reader). It animates all detected players as cyan (Team 0) and pink (Team 1) numbered dots alongside the active football marker.
* **Why it matters**: Allows coaches to re-watch plays from a tactical eagle-eye view without broadcast camera angle distortions.
* **Practical Example**:
  * *Scenario*: A goal is conceded down the right flank at 14.5s.
  * *Use*: Scrub the timeline directly to `12.0s - 15.0s`. Observe whether the full-back was caught too high upfield or if the center-back failed to shift across to cover the half-space.

---

### Feature 2: Team Centroid Replay (Macro Team Flow)
* **What it does**: Computes and plots the geometric center of mass (tactical centroid) for both teams across time on a dedicated 2D mini-pitch.
* **Why it matters**: Reveals collective block movement: whether your team pushed up together in a high press, retreated into a low block, or shifted laterally as a cohesive unit.
* **Practical Example**:
  * *Scenario*: The coach wants to inspect defensive line depth during opposition goal kicks.
  * *Use*: Watch the Team 0 centroid dot. If it shifts from 65% of pitch length back to 30% within 4 seconds, it demonstrates an organized collective retreat into a mid/low defensive block.

---

### Feature 3: Ball Possession & Control Split
* **What it does**: Analyzes player-to-ball proximity over time (using spatial distance thresholds and single-sample flicker smoothing) to determine controlled seconds for Team 0 vs Team 1, as well as unassigned/disputed time.
* **Why it matters**: Separates clean possession phases from loose ball scenarios, giving an objective split of match control.
* **Practical Example**:
  * *Scenario*: Evaluating midfield control in a tight match.
  * *Use*: If the dashboard reports `T0 58% : T1 42% (Assigned Time)` with 18.4s controlled by Team 0 and 13.2s by Team 1, you can verify which team dictated possession phases and how much of the sequence was contested.

---

### Feature 4: Territorial Dominance & 3×3 Zone Occupancy Matrix
* **What it does**: Divides the pitch into 9 equal tactical zones (3 longitudinal thirds: Defensive, Middle, Attacking × 3 lateral lanes: Left, Center, Right). Calculates the percentage observation share that each team spent in each zone.
* **Why it matters**: Highlights which areas of the pitch your team dominated and where the opponent set up camp.
* **Practical Example**:
  * *Scenario*: Preparing a game plan against an opponent known to overload the left half-space.
  * *Use*: Check the 3×3 grid. If Team 1 has `34.2%` occupancy in `Third 3 · Lane 1` (attacking left), you have quantifiable proof that their primary attacking focus was down that specific wing.

---

### Feature 5: Spatial Control Proxy (Voronoi Pitch Area Share)
* **What it does**: Employs geometric Voronoi tessellation across an 18×10 sampling grid to determine what percentage of pitch surface area is physically closer to Team 0 players versus Team 1 players.
* **Why it matters**: Measures spatial dominance and pitch control without relying solely on who touches the ball. A team can have 40% ball possession but 65% spatial pitch control by holding an aggressive high defensive line.
* **Practical Example**:
  * *Scenario*: Pressing effectiveness review.
  * *Use*: When Team 0 presses high in the opponent's half, their Voronoi spatial control will spike to `60-70%`, showing the opponent was pinned into their own defensive third.

---

### Feature 6: Team Shape Compactness Index
* **What it does**: Measures the mean distance of all players from their team's centroid and computes a normalized `Compactness Index (0 to 100)`. Higher numbers mean a tight, compact tactical block; lower numbers indicate a loose, stretched team shape.
* **Why it matters**: Good teams defend compactly to deny spaces between lines.
* **Practical Example**:
  * *Scenario*: Reviewing defensive vulnerability.
  * *Use*: During opposition counter-attacks, inspect the compactness graph. If the index drops below `35`, it flags that your midfield and defense were stretched apart, leaving massive gaps between the lines for opponents to exploit.

---

### Feature 7: Pitch Width Spread & Longitudinal Stretch
* **What it does**: Tracks lateral width spread (percentage of pitch width between the widest players) and longitudinal length spread (percentage of pitch length between the highest and deepest outfield players) over time.
* **Why it matters**: In possession, teams aim to stretch the pitch wide (high lateral width, e.g., >65%). Out of possession, teams contract horizontally (low lateral width, e.g., <40%).
* **Practical Example**:
  * *Scenario*: Attacking structure audit.
  * *Use*: When attacking against a low block, verify if your wingers maintain at least `70%` width spread to stretch the opponent's full-backs.

---

### Feature 8: Five-Second Formation & Line Structure Evolution
* **What it does**: Breaks the match down into 5-second tactical windows, computing:
  - Distinct active track IDs observed
  - Convex hull area % (pitch territory covered by the outer player boundaries)
  - Player distribution by longitudinal third: `[Defenders, Midfielders, Attackers]`
* **Why it matters**: Illustrates team rest-defense and transition phases chronologically.
* **Practical Example**:
  * *Scenario*: Checking rest-defense during set pieces or high attacks.
  * *Use*: Look at the window table at `20-25s`. If `Players by Third` reads `[2 / 3 / 6]`, you know 6 players were committed in the attacking third, leaving only 2 defenders back to cover counter-attacks.

---

### Feature 9: Passing Network & Candidate Linkages
* **What it does**: Identifies sequence-based ball transfers between teammates where the ball displaces significantly between two distinct player tracks. Summarizes the top linkages into an interactive Passing Network table (From Track #, To Track #, Team, Count, Connection Type: "Key Link" vs "Support Link").
* **Why it matters**: Visualizes passing combinations and identifies the primary playmakers / ball distributors in the squad.
* **Practical Example**:
  * *Scenario*: Identifying the playmaker.
  * *Use*: Look at the passing table. If `Track #7 → Track #10` registers 5 candidate passes (marked as a "Key Link"), Coach knows that #10 is the primary outlet for progressive distribution.

---

### Feature 10: Ball Carries & Progressive Runs
* **What it does**: Detects instances where a player retains possession of the ball while moving across a minimum displacement threshold on the pitch. Outputs start/end timestamps, player track ID, team, and displacement distance.
* **Why it matters**: Highlights individual dribbling, progressive drives out from the back, and ball-carrying wingers.
* **Practical Example**:
  * *Scenario*: Scouting transition threats.
  * *Use*: Check the Ball Carries table. An event showing `Track #11 (Team 1)` carrying the ball for `2,450 coordinate units` from `08.2s to 12.1s` identifies a dangerous fast-break transition led by player #11.

---

### Feature 11: Candidate Turnovers & Transition Events
* **What it does**: Detects when ball control abruptly changes from Team 0 to Team 1 or vice-versa. Logs the exact timestamp, the conceding player, the recovering player, and ball displacement.
* **Why it matters**: Counter-attacks are born from turnovers. Pinpoints where and when ball losses occurred.
* **Practical Example**:
  * *Scenario*: Diagnosing why the team is getting caught on the counter.
  * *Use*: Filter candidate turnovers. If 3 turnovers occurred in Team 0's defensive third within 10 minutes, you can review those clips immediately to see if players are taking unnecessary risks playing out from the back.

---

### Feature 12: Pressure & Proximity Proxy
* **What it does**: For every frame where a player is in possession, calculates the distance to the nearest defending opponent. Computes the percentage of high-pressure samples (opponent within threshold distance) and the mean distance to the closest defender.
* **Why it matters**: Assesses how well your team handles opposition pressing and whether you are forcing opponents into uncomfortable situations.
* **Practical Example**:
  * *Scenario*: Measuring press intensity.
  * *Use*: If Team 0 forced Team 1 into a `Mean Opponent Distance` of under `450 units` with `72%` of possession samples under pressure, it indicates a successful high-pressing tactical setup.

---

### Feature 13: Candidate Shots & Goal Threat Motion
* **What it does**: Tracks rapid ball velocity vectors directed towards the central goal zones at either end of the pitch. Flags candidate goal attempts with normalized speed and timestamp.
* **Why it matters**: Automates the clipping of potential shots, box entries, and scoring chances without manual tagging.
* **Practical Example**:
  * *Scenario*: Quick match clipping.
  * *Use*: Go to the Key Moments tab. Jump directly to candidate shot timestamps to clip and review every goal attempt in the match in seconds.

---

### Feature 14: Individual Player Trajectory & Heatmap
* **What it does**: Allows the user to select any individual player track (or multi-select several players) to visualize their movement paths, dashed trajectory polylines, and starting/ending points directly on the pitch. Includes a toggleable animated replay of just the selected tracks.
* **Why it matters**: Provides detailed scouting of individual positional discipline and movement patterns.
* **Practical Example**:
  * *Scenario*: Auditing a center-back's positioning.
  * *Use*: Select `Track #4`. Examine their trajectory polyline. If the line drifts excessively into wide areas, the coach can instruct the center-back to stay central and protect the box.

---

### Feature 15: Individual Physical Movement & Speed Proxies
* **What it does**: Calculates:
  - Observed path length (total coordinate distance covered)
  - Estimated speed (units per second)
  - Ball control time (seconds with ball & percentage share of team control)
  - Average (X, Y) pitch coordinates and total active track span
* **Why it matters**: Serves as a computer-vision proxy for GPS tracking vests, showing work rate and individual involvement.
* **Practical Example**:
  * *Scenario*: Identifying the most active midfielder.
  * *Use*: Sort the Match Roster table by `Distance Covered`. Player `#8` leads with `18,400 units` and `4.2s` ball control time, confirming their role as the box-to-box engine of the team.

---

### Feature 16: Automated Key Tactical Moments
* **What it does**: Scans the entire match telemetry to automatically detect and flag:
  - **Defensive Disorganization / Shape Breakdowns**: Moments where compactness dropped below 35.
  - **Sustained Breakouts / Carries**: Long progressive dribbles.
  - **Turnovers in Transition**: Rapid possession flips.
  - **Goal Attempts**: High-velocity shots towards goal.
  *Every card is clickable, instantly jumping the pitch replay to that exact moment.*
* **Why it matters**: Saves analysts hours of manual match tagging by serving the most critical incidents on a silver platter.
* **Practical Example**:
  * *Scenario*: Halftime team talk preparation.
  * *Use*: Click the "Key Moments" tab. Click on a "Shape Breakdown at 18.2s" card. The interactive replay immediately jumps to 18.2s, showing the team exactly how their defensive shape collapsed.

---

### Feature 17: AI Coach Assistant (LLM Powered by Groq / LLaMA 3.3)
* **What it does**: An interactive conversational AI assistant directly connected to the match's telemetry JSON data. Powered by high-speed Groq LLaMA 3.3 (with a deterministic metrics fallback if API keys are not supplied).
* **Why it matters**: Allows coaches to ask tactical questions in plain English and receive evidence-based, data-grounded answers.
* **Sample Queries & Responses**:
  - *"Which team maintained higher compactness?"* -> Assistant compares average compactness indices and highlights which defensive unit held tighter lines.
  - *"Analyze our transition turnovers"* -> Assistant summarizes how many turnovers occurred, who won/lost the ball, and which direction transitions flowed.
  - *"Who was the most influential player on Team 0?"* -> Assistant evaluates distance covered, ball control time, and key passing links.

---

### Feature 18: Telemetry & JSON Export
* **What it does**: One-click download of:
  - `analytics.json`: Full mathematical roll-up of all tactical metrics, shape timelines, passing edges, zone distributions, and player loads.
  - `meaningful_match.json`: Frame-by-frame 2D pitch coordinates for every player track and ball position.
* **Why it matters**: Enables integration into Python notebooks, custom club databases, Tableau/PowerBI dashboards, or external scouting software.

---

## 3. Practical Coaching Use-Cases & Matchday Workflow

| Role / Task | Features Used | Desired Outcome |
| :--- | :--- | :--- |
| **Pre-Match Scouting** | Territorial Grid (3×3), Passing Network, Carries | Discover opponent's favorite attacking lane and main playmaker. |
| **Halftime Adjustment** | Key Moments, Compactness Index, Pitch Scrubber | Show players exact video timestamps where lines were stretched. |
| **Post-Match Debrief** | Possession Split, Voronoi Area Share, Player Load | Verify if tactical plan (e.g., high press, wide wingers) was executed. |
| **Individual Development** | Single Player Pitch, Speed Proxy, Control Time | Review 1-on-1 positioning and work rate with specific players. |

---

## 4. Interpreting Units & Data Caveats

* **Coordinate Units vs Metres**: Pitch coordinates are based on the standard `12,000 × 7,000` pitch frame. Unless calibrated with verified on-pitch physical ground truth, distance and speed are reported as *coordinate units* and *proxies*.
* **Candidate Events**: Passes, turnovers, carries, and shots are heuristic algorithmic candidates derived from trajectory continuity, not certified manual event feeds (like Opta or Wyscout).
* **Track IDs**: Numbers (e.g., `#7`, `#12`) represent computer-vision tracker IDs rather than jersey numbers. The Match Roster allows you to inspect and identify which tracker ID corresponds to which player.
* **Winner Prediction**: The tool is an objective tactical measurement suite; it does not claim to predict match winners or match outcomes.
