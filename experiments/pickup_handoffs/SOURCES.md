# Sources and reuse

The simulated arm and cube use [SO-101 Nexus](https://github.com/johnsutor/so101-nexus) [0.9.1](https://pypi.org/project/so101-nexus/0.9.1/) and [MuJoCo 3.17.0](https://pypi.org/project/mujoco/3.17.0/). No robot connection, network service or rendering is used by the trial loop. An initial file download is required unless already cached.

The reference controller uses John Sutor’s [50 simulated demonstrations](https://huggingface.co/datasets/johnsutor/MuJoCoPickLift-Black-Arm/tree/cec436ea9b8d585769331aeb5d25ff062767164b). Only the pinned action table is fetched. SHA-256 of the Parquet file is `993ef6690d1bbc55a13281cd2b52cf1eaaf1960e243421d3341a87503596c6b6`. Its video, weights and original records are excluded. The six inputs to each first controller come from that same set. Our students see newly simulated commands. Results are conditional on this shared archive.

We reuse [Nightbench Next at c488e55](https://github.com/H-Brian/nightbench/tree/c488e55802ee2f90c6b4619e5434dacd6f2a4fd9/experiments/so101-next), including the unchanged bench.py and learn.py, and adapt its pinned downloader and local quadratic regression. The earlier play() routine used an initial position. Here run.py replans at four observations. The controller uses the simulator’s true cube XY, known movement phase, joint limits and base rotation symmetry. It never receives the outcome or an intervention label as an input. Its local regression fits are solved at query time. There is no neural network in this simulation.

## Where this fits

- [Previous Nightbench reader and training check](https://github.com/H-Brian/nightbench/tree/21be4730f99dca35e6c09b04955a7b020653f118/experiments/training_targets) used ACT and real SO-101 recordings. The 0.03% relative reduction in command error refers to a matched final-layer comparison on a pen task. The cube test here has different controllers, observations, examples and units. It cannot directly validate that pen policy.
- [LeRobot human-in-the-loop collection](https://github.com/huggingface/lerobot/blob/main/docs/source/hil_data_collection.mdx) documents intervention recording. [RLinf HG-DAgger](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/hg-dagger.html) already filters complete chunks to retain fully intervened targets in an expert-only mode. Our question concerns retaining or dropping individual corrections inside robot-started windows.
- [RaC, Hu et al.](https://arxiv.org/abs/2509.07953v1) examines correction and recovery data. Our top-third disagreement rule cannot represent human judgement or the full variety of recoveries. We make no claim to have invented intervention filtering.

The first two software versions, the dataset and the controller sources above are fixed reproduction inputs. Links to evolving workflow documentation are contextual only. Original Nightbench code is covered by the [repository license](../../LICENSE). Third-party packages and data remain under their own terms.
