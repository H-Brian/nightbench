# Visual review instructions

Three sessions per condition. The six images in one row came from a single attempt. The task captions were “Pick up the marker and insert it into the holder.” and “Pick up the square nut and place it over the peg.”

## Ordinary

Judge each numbered row independently. Each row is one robot attempt shown in six equally spaced side-camera pictures from start to finish. The task is written on the row. Use visible evidence only. Make a best choice even when unsure. Do not assume a particular number of successes or failures.

Give one letter per row. Y if the robot achieved the goal or N if it did not. Use lowercase y or n if you would need more evidence to be confident. Save each sheet as one line. Separate the rows by single spaces.

## Checklist

Judge each numbered row independently. Each row is one robot attempt shown in six equally spaced side-camera pictures from start to finish. The task is written on the row. Use visible evidence only. Make a best choice even when unsure. Do not assume a particular number of successes or failures.

For each row answer the three questions for the task in the order shown here. Use Y for yes, N for no. Use lowercase y or n for each specific answer that would need more evidence to be confident. Infer from the sequence when possible. Save three letters per row, with no space within a row. Save each sheet as one line. Separate the rows by single spaces.

MARKER

1. Does the gripper lift the marker clear of its starting surface?

2. Does one end of the marker move over the holder opening?

3. In the last frame, does the marker extend through the opening into the holder?

NUT

1. Does the gripper lift the square nut clear of its starting surface?

2. Does the nut's hole move into alignment above the peg tip?

3. In the last frame, has the gripper let go with the peg passing through the nut's hole?

## Definition

Judge each numbered row independently. Each row is one robot attempt shown in six equally spaced side-camera pictures from start to finish. The task is written on the row. Use visible evidence only. Make a best choice even when unsure. Do not assume a particular number of successes or failures.

The object must stay fully seated after the gripper lets go. The marker must be fully inserted, or the nut must sit at the base of the peg. Partial engagement, hanging above the base or continued gripping does not count.

Give one letter per row. Y if the robot achieved the goal or N if it did not. Use lowercase y or n if you would need more evidence to be confident. Save each sheet as one line. Separate the rows by single spaces.

## Definition, later endpoint

Judge each numbered row independently. Each row is one robot attempt shown in six time-ordered side-camera pictures from start to finish. The task is written on the row. Use visible evidence only. Make a best choice even when unsure. Do not assume a particular number of successes or failures.

The object must stay fully seated after the gripper lets go. The marker must be fully inserted, or the nut must sit at the base of the peg. Partial engagement, hanging above the base or continued gripping does not count.

Give one letter per row. Y if the robot achieved the goal or N if it did not. Use lowercase y or n if you would need more evidence to be confident. Save each sheet as one line. Separate the rows by single spaces.

## Prompt for the AI that generated the checklist

You are a task-to-criteria generator. Work only from the two instructions here, without any searches, other context, images, outcomes or other data. Convert each robot task to a structured success test usable with six time-ordered images ending at the final frame. Tasks keyed 'marker' = 'Pick up the marker and insert it into the holder.' and 'nut' = 'Pick up the square nut and place it over the peg.' For each give exactly 3 distinct necessary visual checks, in temporal order. Each is a single yes/no question (max 100 characters). Goal is to distinguish near misses without inventing extra requirements. Each gets a type chosen from 'pickup', 'target', 'release', 'other'. If a physical requirement is unknowable from side images, note it in a separate 'limit' string per task. Use only JSON with fields checks and limit per task and type and question per check.
