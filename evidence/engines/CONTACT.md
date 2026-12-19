# Exploratory contact checks

After inspecting primary results we noticed that 233 of 256 Bullet trials ended with the cube center below 19 mm from the plane, while none in MuJoCo did. Since the cube half-extent is 20 mm, these poses imply contact penetration. This may reflect the end-effector model, the timestep and each engine’s contact handling. There was no vertical restriction on the cube. No scores were excluded.

Before testing these follow-ups we specified two changes, each applied to the primary frozen policy and all 256 layouts. At 240 Hz, represent the support as a 2 × 2 × 0.2 m static box, top at z=0, in both engines. Separately rerun the infinite planes at 960 Hz to check convergence beyond the planned 480 Hz condition. Record per-engine terminal heights alongside the same position score. These checks are diagnostic and use the same samples as the primary result.
