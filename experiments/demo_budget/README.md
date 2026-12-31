# Can two frames teach a push?

[Follow-up with SO-101 pickups and real wrist images](../compress_pick/) found that extreme random thinning was unreliable across selections.

**Keep different moments across demonstrations.** In this simulated push, training on just two randomly chosen frames per demonstration beat training on all 40 in two batches. The first and last frame together performed poorly. Before collecting fewer images, try thinning a copy of your training set and test the resulting policy on fresh starts.

We trained policies to push a cube to within 20 mm of a target in two seconds. Each training set had 128 demonstrations. A frame was a synthetic overhead map with three colored dots for pusher, cube, and target. Every policy saw all 40 observations during testing. This measures training selection on a simple state representation. It does not establish that a camera-based arm can discard its live history.

## First comparison

Each entry counts successful pushes out of 384 across three fits and 128 shared layouts. The full set scored **115/384**. Each selected frame kept its original command.

| Removed | Kept per demo | Even spacing including ends | Random | Novelty | Staggered |
|---|---:|---:|---:|---:|---:|
|50%|20|116|103|96|114|
|75%|10|103|108|85|105|
|90%|4|120|140|81|132|
|95%|2|59|142|59*|144|

*At two frames the novelty rule always keeps the endpoints, so the two columns share that run. Staggered sampling rotates the starting offset across demonstrations. At four frames, novelty did worse than both simple spacing and random sampling. The [earlier timing test](../frame_budget/) measured how close a retained sample came to an event. Here the policy actually controlled the simulated pusher.

## Fresh test of the surprising two-frame result

We repeated only the most aggressive reduction with six new fits and 64 new layouts. The same 384 trials per row now cover fewer distinct starting layouts.

| Training pairs | Successes | Change vs full | 95% paired layout interval |
|---|---:|---:|---:|
|All 5,120|137 (35.7%)|—|—|
|256 endpoints|57 (14.8%)|−20.8 points|−31.0 to −10.9|
|256 random|172 (44.8%)|+9.1 points|+2.1 to +16.4|
|256 staggered|144 (37.5%)|+1.8 points|−5.7 to +9.1|

Random selection turned 73 failures into hits and lost 38 earlier hits. It beat full training in five of six follow-up fits. Its advantage also held at 10 and 30 mm in this batch. Staggering's initial advantage shrank. We did not establish why random thinning helped. These intervals condition on the fitted models. The full-data policy was weak, and other tasks, representations, or controllers could behave differently.

**Next check:** repeat with real camera features and a stronger full-data policy. Keep the raw demonstrations until those comparisons justify a change.

[Initial plan](PLAN.md) · [Methods and commands](METHODS.md) · [First scores](summary.txt) · [Fresh scores](followup.txt)
