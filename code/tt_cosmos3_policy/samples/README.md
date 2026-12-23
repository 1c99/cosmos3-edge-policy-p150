# Samples

One DROID observation and what the fp32 CPU reference returns for it. The server smoke test,
`examples/quickstart.py` and the host tests read it.

| file | content |
|---|---|
| `droid_000016_0058_wrist.png` | wrist camera (left), 320 x 180 RGB, frame 58 of episode 16 |
| `droid_000016_0058_exterior_1.png` | exterior camera 1 (left), 320 x 180 RGB, same frame |
| `droid_000016_0058_exterior_2.png` | exterior camera 2 (left), 320 x 180 RGB, same frame |
| `droid_000016_0058.json` | the 7 joint positions and the gripper position of that frame, the task, the source |
| `droid_000016_0058.reference.json` | the fp32 CPU reference's `[32, 8]` chunk for seed 0 and the accurate held-out v2 bounds the smoke test applies |

Source: DROID 1.0.1 ("DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset", Khazatsky et al., 2024) in the
LeRobot copy `cadene/droid_1.0.1` at revision `56b622ac23335c2bb5909e1e3c72416033c65acf`, episode 16 (held-out split
of this package), frame 58. Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The frames were
decoded from the episode's AV1 videos and saved as PNG; no pixel was changed.

Research use only.
