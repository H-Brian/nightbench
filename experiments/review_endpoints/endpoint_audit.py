"""Compare a documented policy stop with the valid recording, without grading success."""

import json
import sys


def endpoints(done, valid, policy_steps):
    """Return exclusive stops. Only use an episode-level, edited policy length."""
    if not valid or len(done) != len(valid):
        raise ValueError("Need equally long, nonempty done and valid arrays")
    if any(v not in (0, 1) for series in (done, valid) for v in series):
        raise ValueError("Expected binary flags")
    n = next((i for i, x in enumerate(valid) if not x), len(valid))
    if not n or any(valid[n:]):
        raise ValueError("Valid rows must be a nonempty prefix")
    if type(policy_steps) is not int or not 1 <= policy_steps <= n:
        raise ValueError("Need a positive edited policy length within valid rows")
    first = next((i + 1 for i, x in enumerate(done[:n]) if x), None)
    if first and not all(done[first:n]):
        raise ValueError("Done reverted before the end of valid rows")
    return {
        "policy_steps": policy_steps,
        "first_done_inclusive_count": first,
        "valid_steps": n,
        "stored_steps": len(valid),
        "extra_valid_rows": n - policy_steps,
        "review": n != policy_steps or (first is not None and first != policy_steps),
    }


if __name__ == "__main__":
    print(json.dumps(endpoints(**json.load(sys.stdin)), indent=2))
