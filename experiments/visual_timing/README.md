# When should a gripper look again?

A simulated gripper reached for a red cube. We nudged the cube sideways about 34 mm while the gripper was moving. Could it recover with just one more look?

**Two looks, at the start and 600 milliseconds later, matched seven looks on all 64 shifted cases.** Moving the second look to 200 ms cut that result to 16 out of 64. If you are investigating a missed grasp, inspect the last picture the controller used before it closed. Did that picture show where the object ended up?

[Explore the camera experiments](https://rumirobotics.com/camera-views/)

## What we ran

These are original [MuJoCo](https://mujoco.readthedocs.io/en/3.3.7/) simulations using a purpose-built gripper that moves along three straight axes. One look means a pair of images from two fixed cameras. A small model fitted to 49 simulated cube positions turns the images into a target location. The gripper keeps its last horizontal target until it looks again. Closing and lifting follow a script.

We tested the same 16 cube positions in every condition. Each cell below counts successful pickups out of 16. A pickup required a lift of at least 50 mm with both fingers touching the cube for the full final quarter second.

| Looks in milliseconds | Still | Push at 120 ms | 300 ms | 440 ms | 560 ms | All pushed |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 0 | 0 | 0 | 0 | 0/64 |
| 0, 200 | 16 | 16 | 0 | 0 | 0 | 16/64 |
| 0, 400 | 16 | 16 | 16 | 0 | 0 | 32/64 |
| 0, 600 | 16 | 16 | 16 | 16 | 16 | 64/64 |
| 0, 300, 600 | 16 | 16 | 16 | 16 | 16 | 64/64 |
| 0, 200, 400, 600 | 16 | 16 | 16 | 16 | 16 | 64/64 |
| Every 100 ms from 0 through 600 | 16 | 16 | 16 | 16 | 16 | 64/64 |

### What would make this fail?

After those 560 attempts, we added 176 follow-up trials. A **single delayed look at 600 ms** also worked on all 64 shifted cases and 16 static controls. This gripper could wait at the center and still move into position in time.

We then started the push at 590 or 640 ms. In the first case the final picture captured very little of the movement. In the second the push happened after that picture. One look at 600 ms, two at 0 and 600 ms, and seven through 600 ms each scored **0/32**. None saw the cube again after 600 ms.

The result depends on the gripper speed, the one push direction, the camera geometry, and the absence of processing delay. The 736 attempts reuse 16 positions. This experiment cannot establish a suitable camera rate for a real arm or predict how a vision-language-action model such as SmolVLA will behave.

## Recount or rerun

From this directory, check the [saved measurements](results.csv) with Python alone.

```sh
python recount.py
python -m unittest -v test_timing
```

For a new run, use a separate Python 3.12 environment. We used Linux with Mesa software rendering. The script needs a working EGL setup. It creates a new CSV and leaves the saved evidence intact.

```sh
python -m pip install -r requirements.txt
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python simulate.py new-trials.csv
python recount.py new-trials.csv
```

The [scene](bench.xml) uses a 30 g cube with 30 mm sides. The [simulator](simulate.py) samples initial positions uniformly in a 100 mm square with NumPy seed 9002. At each look, a quadratic fit maps the horizontal centers of red pixels in two 128 × 128 images to tabletop coordinates. Each push is a 1 N force along the positive Y axis for 30 ms. Physics runs at 2 ms per step for 1.9 seconds.

In the CSV, `push_ms=-1` denotes the still control. The [schedule definitions](recount.py) give exact observation times. The first 16 hex characters of a SHA-256 digest of initial positions and velocities identify matched starts. The CSV reports minimum lift, contact ticks, and minimum force during the final 125 steps. It also records sideways shift at 800 ms and the signed difference between the final aim and cube position along that axis. Scoring uses full precision before rounding measurements to six decimal places. Different graphics drivers can affect rendered pixels.
