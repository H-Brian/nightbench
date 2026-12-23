set -eu
for seed in 11 22 33; do
    python fit.py "$seed" early
done
