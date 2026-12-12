# P1-B Linux data preparation

Run from the project directory. The default data root is the project's
temp_asm directory, which also matches the model's input lookup. Use the same
manifest directory for cumulative stages and restarts. Use one process per
data and manifest pair. Use a separate manifest and data root for independent
experiments.

~~~bash
cd /3261005002/projects/AI-GAMFS
source /3261005002/miniforge3/etc/profile.d/conda.sh
conda activate ai-gamfs
python -c 'import requests, netCDF4'
chmod 600 ~/.netrc
python p1b.py --stage p1b1 --seed 20261128 --dry-run
python p1b.py --stage p1b1 --check-remote --limit 1
python -u p1b.py --stage p1b1 --download --limit 1 --workers 1 --resume
python p1b.py --stage p1b1 --verify-only --limit 1
~~~

Set the Earthdata Login machine to urs.earthdata.nasa.gov in ~/.netrc and
authorize NASA GES DISC in Earthdata Login. Supply credentials in the file
locally. The client keeps the negotiation cookies in memory and sends
credentials only to the Earthdata login host. For HTTP 401, 403, and HTML
responses, check account authorization and netrc permissions. For DNS,
timeouts, 429 or service errors, check connectivity before rerunning. A 404
or 410 advances the candidate order only within the corresponding stratum.

Before starting residual analysis, check the full validation catalog.

~~~bash
python p1b.py --stage p1b3 --split validation --check-remote
~~~

After the trial sample is READY in p1b_download_status.csv, start the first
batch and record the process ID.

~~~bash
mkdir -p logs
nohup python -u p1b.py --stage p1b1 --download --workers 2 --resume > logs/p1b1_download.log 2>&1 &
echo $! > logs/p1b1.pid
tail -f logs/p1b1_download.log
~~~

Stop a running batch with the command below after checking the PID still
belongs to that invocation. Restart with the same nohup command and
--resume. The transfer resumes when the strong ETag still matches and the
server confirms the requested byte range. Corrupt existing data are retained
under a timestamped backup name when the replacement passes validation.

~~~bash
ps -fp "$(cat logs/p1b1.pid)"
kill -TERM "$(cat logs/p1b1.pid)"
python p1b.py --stage p1b1 --verify-only
nohup python -u p1b.py --stage p1b2 --download --workers 2 --resume > logs/p1b2_download.log 2>&1 &
~~~

Use p1b3 for validation expansion and p1b4 for the optional development
expansion. Change the log and PID filenames with the stage. Pass --data-dir
and --manifest-dir on every invocation when overriding defaults. A different
--seed or --guard-days requires a new manifest directory. --dataset and
--split restrict execution. --limit restricts the selected sample count, while
the CSV catalogs still contain all stages. Use --log-dir to change the error
log destination. Use --timeout and --max-retries to tune remote checks.

For insufficient disk space, check the free bytes reported for the data
volume. The budget is conservative for partial files. The benchmark contains
completed HTTP transfer attempts, including their actual bytes and speed.
