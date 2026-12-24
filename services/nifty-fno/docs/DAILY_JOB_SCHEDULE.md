# Daily Job Scheduling Guide (`nifty-fno daily-job`)

`nifty-fno daily-job` is idempotent, catches up missed NSE trading days after downtime (using `data/logs/daily_job_state.json`, capped at 10 sessions per run), logs predictions for every available horizon (including unverified/no-skill models, tagged by `model_identity`), resolves matured outcomes, and prints a plain single-line status summary:

```text
DAILY_JOB OK | date=2026-12-24 | catchup=1d | predictions_logged=4 | resolved=0 | spreads=SKIPPED_NO_CREDENTIALS | slippage=ASSUMED (0/60 sessions)
```

Slippage remains strictly labeled **`ASSUMED`** (1.0% per side) until **>= 60** real option bid/ask sessions are recorded and processed by `scripts/estimate_spreads.py`.

## 1. Windows Task Scheduler Install (Recommended)

A ready-to-import Task Scheduler XML file is saved at [nifty_fno_daily_job.xml](nifty_fno_daily_job.xml) (`StartWhenAvailable=true` ensures missed runs execute after sleep/reboot, `MultipleInstancesPolicy=IgnoreNew` prevents overlap).

### Exact `schtasks` command (Windows PowerShell / cmd)

```powershell
schtasks /Create /TN "QuantX_NiftyFnO_DailyJob" /XML "C:\Users\arshg\OneDrive\Desktop\stockPredictor\services\nifty-fno\docs\nifty_fno_daily_job.xml" /F
```

### Alternative PowerShell cmdlet (UTF-8 safe if `schtasks` asks for UTF-16)

```powershell
$xml = Get-Content -Path "C:\Users\arshg\OneDrive\Desktop\stockPredictor\services\nifty-fno\docs\nifty_fno_daily_job.xml" -Raw
Register-ScheduledTask -TaskName "QuantX_NiftyFnO_DailyJob" -Xml $xml -Force
```

Verify or run manually on demand:

```powershell
schtasks /Query /TN "QuantX_NiftyFnO_DailyJob" /V /FO LIST
schtasks /Run /TN "QuantX_NiftyFnO_DailyJob"
```

## 2. Linux / macOS Cron (IST `09:20` Mon–Fri)

```cron
CRON_TZ=Asia/Kolkata
20 9 * * 1-5 cd /path/to/stockPredictor/services/nifty-fno && /path/to/python -m nifty_fno.cli daily-job >> /var/log/nifty_fno_daily.log 2>&1
```

## 3. Recording Option Bid/Ask Snapshots (Broker Credentials Setup)

Without broker credentials, `daily-job` reports `spreads=SKIPPED_NO_CREDENTIALS` and **never** fabricates bid/ask quotes. To collect empirical spreads:

1. Copy `services/nifty-fno/.env.example` to `services/nifty-fno/.env` (gitignored — never commit secrets).
2. Add read-only credentials for **one** supported feed:
   - **Groww:** `DATA_PROVIDER=groww`, `GROWW_API_KEY=...`, `GROWW_ACCESS_TOKEN=...`
   - **Upstox:** `DATA_PROVIDER=upstox`, `UPSTOX_ACCESS_TOKEN=...`
   - **DhanHQ:** `DATA_PROVIDER=dhanhq`, `DHAN_CLIENT_ID=...`, `DHAN_ACCESS_TOKEN=...`
   - **Zerodha Kite:** `DATA_PROVIDER=kite`, `KITE_API_KEY=...`, `KITE_ACCESS_TOKEN=...`
3. Record ATM `+- 5` strike bid/ask snapshots at `09:30`, `11:00`, `13:00`, `15:00` IST into `data/chain_snapshots/snapshots.parquet`.
4. After **>= 60** recorded trading sessions, run:
   ```powershell
   cd C:\Users\arshg\OneDrive\Desktop\stockPredictor\services\nifty-fno
   python scripts/estimate_spreads.py
   ```
   Until `recorded_sessions >= 60`, `resolve_slippage_from_spread_model()` enforces `slippage_label = "ASSUMED"`.
