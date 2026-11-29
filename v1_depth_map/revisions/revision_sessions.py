"""Compatibility shim: the session list moved to `v1_depth_map.revision_sessions`.

Kept so that the exploratory notebooks and scripts of `revisions/` that import
`v1_depth_map.revisions.revision_sessions` keep working. New code should import from
`v1_depth_map.revision_sessions`.
"""

from v1_depth_map.revision_sessions import EXCLUDED_SESSIONS, sessions  # noqa: F401

# Treadmill-only (motor-only) V1 sessions from revision experiments without closed-loop
# depth. Not part of the paper's session list, so it lives here and not in
# `v1_depth_map.revision_sessions`.
MOTOR_ONLY_V1_SESSIONS = [
    "PZAG22.1a_S20260317",
    "PZAG22.1b_S20260303",
    "PZAG22.1b_S20260306b",
    "PZAG22.1b_S20260319",
    "PZAG22.1d_S20260312",
    "PZAG22.1f_S20260326",
    "PZAG22.1f_S20260331",
]
