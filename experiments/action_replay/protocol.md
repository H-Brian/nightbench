# Cross-arm replay protocol

We chose the datasets after viewing metadata, state ranges and example counts. We specified the following comparisons before checking the model's responses. These are exploratory tests.

1. Start with the 240k-step, two-arm ACT can task. It was trained to command the right arm. Use the first 16 episodes, limited to the first video file of each camera. For each episode choose frames at 20%, 50% and 75% of its length, rounded down. Only use complete 100-command targets. Confirm matching frame timestamps on the three cameras.
2. Hold those three images and all other readings fixed. Change a single left-arm reading. Compare an unchanged repeat and a change to the moving right wrist. All images, readings and targets come from the named training collection. The training revision is unspecified. These recordings assess sensitivity, not generalization.
3. Try both signs of 0.001 recording units from our earlier study and both signs of a step measured between the two values of the left wrist flex reading. Apply each to the fixed left wrist roll, fixed left elbow and moving right wrist roll. For a separate comparison swap the wrist flex input between the two values actually observed there. The step is a reference scale, not a measured noise level for any other joint.
4. Main outcome is change in the first six right-arm commands (one command per joint), averaged after dividing by each output's saved standard deviation. Also report the same quantity over the full 100-step plan, and differences from recorded commands. Summarize by episode, retaining both signs. Record repeatability and opposite-arm controls.
5. No open-loop number measures grasp success, physical motion, motor noise or a safe tolerance. Do not send these outputs to hardware.
