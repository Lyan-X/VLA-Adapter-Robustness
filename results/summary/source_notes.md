# Data provenance

The released CSV contains a column-allowlisted copy of the frozen Goal 03.1
episode table. Its source and release hashes appear in provenance.json.
The 53 reference comparisons are validation targets, not input outcomes.
Episode identities repeat across policies and seeds. They do not represent
9,600 independent scenes.

Training dynamics use the historical Goal 02 development summary, 100
episodes per point. The 10k point is the C0 standard continuation; the 1k and
3k points are earlier LoRA checkpoints and the 5k and 8k points follow the
standard branch. Final evaluations use a separate fixed list. Goal 01 aggregate
rows are copied from its frozen metrics table, including the official
495/500 Spatial run and its 100-episode Plus subset. These protocols differ
from Goal 02/03 Final.

The version manifest pins the upstream source, model and data revisions.
Original raw traces, checkpoint files, dataset images and full training logs
remain in the private research archive. The public candidate contains only
project summaries and a compact, sanitized episode table.
