set -eu
python data.py
for job in '11 full' '11 quarter' '11 state' '11 rotate' '22 rotate' '22 state' '22 quarter' '22 full' '33 quarter' '33 full' '33 rotate' '33 state'; do
    python fit.py $job
done
