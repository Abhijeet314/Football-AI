# Final full-half update notes

- Current profile supersedes the original limits below: maximum clip duration is 3 hours (10800 seconds), with no application-level upload-size limit.
- Uses a nominal 10 FPS sampling target for short and long matches; actual cadence depends on source FPS and frame stride.
- Disables annotated-video rendering by default; raw JSON, meaningful JSON, analytics and diagnostics remain enabled.
- Retains SigLIP/UMAP/K-means team classification with a capped, distributed crop set and conservative jersey-colour fast path for clearly separated clusters.
- Adds conservative short-tracklet merging, improved class-specific detection handling, ball confidence/continuity selection, and data-quality/diagnostic fields.
- Corrects analytics to distinguish unique IDs from per-frame observations and uses actual sampled FPS in diagnostics/labels.
- Does not claim perfect tracking or verified possession/passes/shots/xG; ground-truth evaluation is still required.

Validation performed in the available environment: Python compileall succeeded and backend unit tests passed (4 tests). Frontend production build was not run because `node_modules` was not present in this environment. No complete SoccerNet half was processed end-to-end here; your laptop's measured runtime/accuracy remains to be verified.
