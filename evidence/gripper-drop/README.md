# NB-015 · Can a gripper marker distinguish a fall from lowering?

Relative motion alerted during 20/24 fall episodes and 0/24 negatives in each backend. Causal speed alerted on 24/24 and 12/24 negatives in each; acceleration 24/24 and 7/24 (Jolt) or 5/24 (Godot Physics) negatives. Both preset gates passed. Same four missed release seeds in distractor/marker occlusion treatment; relative matched 14/24 and 17/28 intervals at IoU 0.3, fewer than acceleration (24/24 and 24/28).

24 paired release/retention seeds, 48 episodes each in Godot 4.8 Jolt Physics and GodotPhysics3D backends (96 scored episodes); 120 Hz contact impulse labels and stylized calibrated 20 Hz color projections; four carrier motions and four observation treatments. Same seeds across engines, 24 paired cases per backend; no independent replication or physical trial. Retractable support jaws, not a friction-only SO-101 hand. Stylized marker-dependent rendering; timing errors persist, including positive-episode alerts outside reference intervals (11/24 and 9/24). Zero observed negative alerts is not a guaranteed zero rate.

**Decision:** Advance only to a new missing-marker and object-identity test with explicit UNKNOWN and independently timed footage. Do not use these results as a stop or safety judge.

[Full study, frozen protocol, simulator source and episode-level results](https://github.com/H-Brian/rumi-research/tree/68edf7e64d1293973b4dcc0bf2c089b8c4d79201/studies/gripper-drop-timing) · [Saved aggregate counts](summary.json). Independent integer-tick recount of saved intervals, not an independent simulator rerun.
