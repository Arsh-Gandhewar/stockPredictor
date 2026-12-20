# Automated Daily Job Scheduling (`nifty-fno daily-job`)

`nifty-fno daily-job` is an idempotent end-of-day job that:
1. Fetches the day's NSE `fo_bhavcopy` and `participant_oi` at `<= 1` request/sec, retains raw HTTP bytes under `data/nse_archives/raw/`, and appends real `http_status`, `bytes`, `sha256`, `fetched_at`, `Last-Modified`, and `ETag` to `docs/manifests/nse_*_files.csv.gz`.
2. Logs complete horizon predictions to `AppSettings.resolved_prediction_log_db_path()`.
3. Resolves due prediction outcomes strictly using `NSEExpiryCalendar`.
4. Logs structured output to `services/nifty-fno/data/logs/daily_job.log` with exit codes `0` (OK), `2` (PARTIAL: HTTP 404 or incomplete model metadata rejected), or `1` (ERROR).

## Windows Task Scheduler (PowerShell setup)

Run daily at **23:15 IST** Mon–Fri (conservatively after NSE EOD publication):

```powershell
$action = New-ScheduledTaskAction `
  -Execute "C:\Python312\python.exe" `
  -Argument "-m nifty_fno.cli daily-job" `
  -WorkingDirectory "C:\Users\arshg\OneDrive\Desktop\stockPredictor\services\nifty-fno"

$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At 11:15PM
Register-ScheduledTask -TaskName "QuantX-NiftyFNO-DailyJob" -Action $action -Trigger $trigger -Description "Read-only daily NSE archive fetch, prediction logging & outcome resolution"
```

## Linux `cron` (IST = UTC+05:30; 23:15 IST = 17:45 UTC)

```cron
45 17 * * 1-5 cd /opt/stockPredictor/services/nifty-fno && /usr/bin/python3 -m nifty_fno.cli daily-job >> /opt/stockPredictor/services/nifty-fno/data/logs/cron_daily_job.log 2>&1
```
