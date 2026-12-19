# Additional experiment on selecting demonstrations

This follow-up was designed after the first cross-engine counts arrived, before generating or scoring any of the demonstrations in this experiment. It is separate from the primary simulation test and from the earlier xArm task.

* Generate 640 demonstrations from the analytic push controller in MuJoCo at 240 Hz, using fresh layouts drawn from the same distribution with seed 84019. Rank by final planar distance, smallest first. The 256 test layouts from the primary study are excluded from selection and model fitting.
* Compare all 640 episodes with three subsets of 160 each. Pick the best 160 by final distance, 160 random episodes and the 160 easiest by initial goal distance as a proxy control. Use episode ID to break ties. Redraw the random quarter per model seed.
* Each trajectory supplies the 40 observed states and associated expert actions. Repeat each retained training episode four times in the smaller cohorts. Match the feature map, fitting budget and regularization. Each fit uses one ridge solve over 25,600 state-action rows in a 100-dimensional feature space. This is a closed-form supervised model. There is no gradient descent or early stopping.
* Fit seeds 73–75, paired by network initialization and evaluated on 256 identical starts per seed. Primary comparison is top quarter versus all using the two-second, 20 mm terminal success rule. Compare with random and initially close episodes as checks on interpretation. Report by seed and average. Resample paired layouts while retaining all three results per start for a descriptive 95% interval conditional on these models and training pool.
* A small choice of seeds, one task and one fixed demonstration pool cannot establish that a data filter works generally. The alternative training source means that these scores should only be compared within this follow-up.

### Later starting-distance check

After seeing the four groups, the top 160 started 134 mm from target on average compared with 154 mm for all. The shortest-distance group was much nearer still. To compare more closely, order the 640 examples by initial distance and divide them into 16 equal groups of 40. For each fit seed, draw 160 random demonstrations without replacement so the number drawn from each distance group matches the top 160. Allow overlap with the top group. Pair by layout and seed and compare with the top quarter using the same bootstrap. This is exploratory and controls one variable only.
