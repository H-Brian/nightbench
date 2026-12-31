# How much of a grasp can we leave out?

[Follow-up with a compact ACT model](../act_budget/) compares training time, memory, and command coverage with shorter full-data training.

**Try keeping one in four evenly spaced samples on a copy of your data. Keep the original.** The advantage of extreme random thinning in our [earlier push experiment](../demo_budget/) did not carry over reliably. We tested a simulated cube pickup and a separate prediction task using real wrist images.

| Approximate share kept | Aligned commands per pickup | Simulated holds out of 128 | Wrist training pairs | Wrist prediction error ↓ |
|---|---:|---:|---:|---:|
|100%|211|122|20,805|0.5977|
|50%|106|125|10,401|0.5992|
|25%|53|125|5,203|0.6002|
|10%|21|120|2,079|0.6141|
|5%|11|120|1,033|0.6250|

These are two different experiments using uniform spacing. Their scores cannot be combined.

**Cube pickup.** An SO-101 in MuJoCo had to maintain a grasp more than 5 cm above the starting height. At 53 commands the controller gained three holds and lost none versus the full plan. That small difference does not establish superiority. All commands were aligned around closure before thinning, reconstructed by interpolation, and executed at full rate. The controller knew the starting cube position.

**Check the random seed.** Randomly choosing 11 commands with endpoints fixed gave 123/128 holds on the first set. On 96 fresh starts, three new selections produced 82, 90, and 93 holds, against 93 with all commands. Even spacing and a rule retaining the closure commands each scored 92. On the weakest draw all 11 changes were losses.

**Real wrist video.** On 28 held-out pen attempts, an Extra Trees model learned to predict recorded commands. With a quarter of training pairs, average normalized error rose 0.4% relative to full training. The paired interval for the absolute change spanned −0.0026 to +0.0080. At 5% retained, error rose 4.6% (+0.0172 to +0.0374 in absolute units for the interval). Random selection gave higher error than uniform at each reduced budget in this run. Predicting recorded actions does not demonstrate real pickup success.

[Methods, sources, and limitations](METHODS.md) · [Plan](PLAN.md) · [All comparisons](summary.txt)
