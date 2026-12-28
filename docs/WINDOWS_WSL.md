# Running the code on a Windows PC (WSL)

OpenSpiel does not install on Windows itself, so the code runs inside WSL, a Linux system that ships with Windows 10 and 11. Everything below is typed into the Ubuntu window unless a step says PowerShell. The graphics card is not used: the networks are small and are called one game state at a time, which is faster on the regular processor.

## 1. Install Ubuntu 24.04 (once)

Open PowerShell as administrator (Start menu, type PowerShell, right-click, Run as administrator) and type:

```
wsl --install -d Ubuntu-24.04
```

Restart when asked. Then open "Ubuntu 24.04" from the Start menu and pick a Linux user name and password. The password is asked for again by `sudo` commands.

## 2. Get the code (once)

```
cd ~
git clone -b position-control https://github.com/maxly26/transformer-deep-cfr.git
cd transformer-deep-cfr
```

Keep the folder in the Linux home folder (`~`), not under `/mnt/c`: files there are much faster to read and keep Linux line endings.

## 3. Set up Python (once, about 10 minutes)

```
bash linux/setup_env.sh
```

This makes a Python environment in `~/cs230-env` with the same package versions as the original runs (`aws/requirements.txt`: TensorFlow 2.21.0, Keras 3.15.1, OpenSpiel 2.0.2, NumPy 2.5.4), runs the tests, and ends with `Environment ready.` and the number of CPU threads and the memory Ubuntu can use.

## 4. Smoke test (a few minutes)

```
bash linux/run_queue.sh linux/smoke_runs.txt 2
```

Two tiny runs (2 iterations each). `logs/practice/queue.log` should show `exit code 0` for `kuhn_smoke` and `leduc_smoke`. Results go to `results/practice/` and logs to `logs/practice/`. A run whose result files already exist is skipped, so running the same list twice does nothing the second time.

## 5. Full-length practice runs (hours)

```
bash linux/run_queue.sh linux/kuhn_runs.txt 5
```

The five Kuhn runs of the sinusoidal-position control (absolute tokens, `--sinusoidal-positions`, seeds 0 to 4), five at a time. Each takes roughly 4 to 8 hours. The second number is how many run at once: each run uses about 2 CPU threads and up to about 1.5 GB of memory, so on a machine with 16 GB use 3.

While they run:

- Keep the PC plugged in and set Windows Settings > System > Power > "When plugged in, put my device to sleep after" to Never.
- Keep the Ubuntu window open (minimized is fine). Closing it can stop the runs.
- Check progress from a second Ubuntu window:

```
cd ~/transformer-deep-cfr
tail -n 2 logs/practice/kuhn_B_s*.log
```

Each log line `iter N ... NashConv ...` is one finished checkpoint; the runs end at iteration 200.

## 6. Copy results to another computer

```
cd ~/transformer-deep-cfr
WINUSER=$(cmd.exe /c "echo %USERNAME%" 2>/dev/null | tr -d '\r')
tar czf "/mnt/c/Users/$WINUSER/Downloads/practice_results.tar.gz" results/practice logs/practice
```

This puts `practice_results.tar.gz` in the Windows Downloads folder, from where it can go to a USB stick or a cloud folder. Windows File Explorer also shows the Linux files under "Linux" in its side bar.

## 7. Get code updates later

```
cd ~/transformer-deep-cfr
git pull
```
