# Training budget pilot

Before scoring, use 128 MuJoCo teacher rollouts of 40 commands at 20 Hz per training seed (71,72,73), without filtering outcomes. Keep 40, 20, 10, 4 or 2 paired images and commands per demonstration. Compare evenly spaced endpoints, seeded random times without mandatory endpoints, and the prior novelty idea with endpoints. At two frames novelty reduces to endpoints. Fix model features and average-loss regularization within each training seed. No tuning on test scores.

Evaluate full-rate feedback on 128 common new layouts (seed 81223). Primary metric is final cube center within 20 mm at two seconds. Also record 10/30 mm rates, final distance and paired wins and losses. Compare paired layout outcomes averaged over fits with a bootstrap over layouts, not independent repeats. Treat five percentage points as a practically important loss. This tests training subsampling with ideal projected color markers, not reduced perception during deployment or physical video.
