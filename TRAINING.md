# From an instruction to a robot command

“Pick up the cube.” If you move the cube to the other side of the table, the words stay the same. The arm has to move differently.

A **large language model (LLM)** can propose a plan. For example, [SayCan](https://say-can.github.io/) combines language with estimates of which skills the robot can perform. A **vision-language model** can connect the word “cube” to a particular object in an image. A **vision-language-action model (VLA)** such as [SmolVLA](https://huggingface.co/docs/lerobot/en/smolvla) also learns to predict robot movements. It can use the instruction, camera images, and joint positions together. A separate chat assistant is optional.

A **policy** is the rule that maps what the robot observes to what it should do. A controller uses its commands to drive the joints. The next observation can show that the gripper is empty even if the plan looked perfect.

## What if I already have a pretrained model?

Start with a known recording. Check the expected arm, joint units, camera order, and instruction format. Compare two predictions on the same scene after changing one input. Then check actual behavior in a compatible simulator. Further training on your own examples is called **fine-tuning**. A wiring or software mismatch can be worth fixing first.

In our [camera tests](experiments/camera_routing/), the instruction stayed fixed. Changing which picture went to which input changed one model’s predictions. A separate five-start simulation showed why we also score the object’s movement. The tests leave open how much the words themselves matter.

[Explore the illustrated AI primer](https://rumirobotics.com/primer/) · [Try the camera study](https://rumirobotics.com/camera-views/)

## Where does movement training come from?

Imagine a robot arm reaching for a cube. Its gripper is still a few inches above the table. Should it close now or move lower?

One way to teach the arm is to show it. You steer it down, close the gripper around the cube, lift it, and drop it into a bowl. Then you move the cube to a different spot and try again. Each recorded attempt is a **demonstration**, also called an **episode**.

## What gets recorded?

Each **frame** captures a moment in the attempt. Here’s what the robot’s recording might contain just as you grasp the cube.

- **Camera image** — the cube sits between the gripper’s fingers.
- **State** — the angles of the arm’s joints and how far apart the fingers are.
- **Action** — the command you send to close the fingers.

At 30 frames per second, a ten-second attempt produces 300 frames. That’s still **one attempt** to pick up the cube.

## What happens during training?

A computer program called a **model** practices predicting the next command from the camera image and the robot’s state. Suppose it predicts “close” while the gripper is still above the cube. Your recorded command was “move lower.” The training software uses that difference to adjust the model.

Learning from demonstrations this way is called **imitation learning**. After training, the arm takes a small step, checks the camera and joint readings again, and chooses its next move. The rule it learned for choosing what to do is called a **policy**. The goal is to pick up the cube even when someone puts it in a new spot.

## Why check the data first?

A collection of recorded attempts is a **dataset**. You can [record your own with LeRobot](https://huggingface.co/docs/lerobot/il_robots), an open-source robotics toolkit, or use a simulator to record a virtual arm. You can also download datasets from other builders. Two downloads with different names can contain the same attempts.

**Extra practice can crowd out variety.** If you choose episodes at random, a recording that appears twice gets twice as many chances to teach the model. You might give the arm more practice picking up a cube on the left when you wanted more examples on the right.

**A familiar test can inflate the score.** Builders usually set some recordings aside to test how well the model predicts commands on examples it hasn’t seen. That division into training and test data is called a **split**. If the same attempt turns up on both sides, the model can score well on a movement it already practiced. This is **test leakage**. A high score on those recordings tells you less about how the arm will do on a fresh attempt.

## How 800 entries became 551 distinct movements

Two [cube-to-bowl simulation datasets](MIX.md#try-the-real-examples) each listed 400 episodes. Nightbench compared the joint positions and commands, step by step, and found **551 distinct movements across 800 entries**.

The second collection added 151 movements. Its other 249 matched the first collection, sometimes under different episode numbers. The publisher’s records confirmed every match.

[Open the cube example](https://huggingface.co/spaces/H-Brian/nightbench) and choose **Only in B** to see what the second collection adds. Repeated movements can still have useful camera angles or instructions. Nightbench shows you the evidence and leaves your data untouched.

A Nightbench report uses **JSON**, a text format that pairs a name with each result. For example, `"overlapping_pairs": 1` means the checker found one pair of clips with a shared segment.

## Would you train on all 640 attempts or keep the best 160?

We trained a simulated robot arm to push a cube to a target by copying recorded attempts, called demonstrations. Then we tried each trained model on the same new starting positions. All groups got the same number of training steps.

| Examples used for practice | Reached the target |
| --- | ---: |
| 160 picked at random | 32.8% |
| All 640 available attempts | 39.6% |
| 160 sampled from the same stages as the best attempts | 54.6% |
| 160 with the highest recorded scores | **61.1%** |

The later recordings generally had better scores. Almost 95% of the top attempts came from the later half of the collection. Sampling from the same stages captured much of the improvement. **If your demonstrations improved as you collected them, try a simple comparison like this before throwing any away.**

These numbers cover ten training runs per group on the same 80 layouts, all in simulation. A hit means the cube got within 5 cm of the target after any of 25 moves. The best group reached the target more often even though it copied the recorded commands less accurately. [See the xArm results, controls, and uncertainty](evidence/xarm/README.md).

[Choose a check](README.md#three-checks-worth-running) · [Try the three-clip demo](TOOLS.md#try-it-with-three-synthetic-clips)
