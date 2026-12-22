# Daily Job Scheduling Guide (`nifty-fno daily-job`)

`nifty-fno daily-job` logs predictions for every horizon (`15m`, `30m`, `60m`, `1d`) on every NSE trading day (including `NO_SKILL` models, tagged by `model_identity`), resolves matured outcomes, and exits non-zero if `0` predictions are logged on a trading day.

## 1. Linux / macOS Cron (IST `09:20` Mon–Fri)

```cron
CRON_TZ=Asia/Kolkata
20 9 * * 1-5 cd /path/to/stockPredictor/services/nifty-fno && /path/to/python -m nifty_fno.cli daily-job >> /var/log/nifty_fno_daily.log 2>&1
```

## 2. Windows Task Scheduler XML

Save as `nifty_fno_daily_job.xml` and import via `schtasks /Create /TN "QuantX_NiftyFnO_DailyJob" /XML nifty_fno_daily_job.xml`:

```xml
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers>
    <CalendarTrigger>
      <StartBoundary>2026-12-22T09:20:00+05:30</StartBoundary>
      <Enabled>true</Enabled>
      <ScheduleByWeek>
        <DaysOfWeek>
          <Monday /><Tuesday /><Wednesday /><Thursday /><Friday />
        </DaysOfWeek>
        <WeeksInterval>1</WeeksInterval>
      </ScheduleByWeek>
    </CalendarTrigger>
  </Triggers>
  <Actions Context="Author">
    <Exec>
      <Command>python</Command>
      <Arguments>-m nifty_fno.cli daily-job</Arguments>
      <WorkingDirectory>C:\Users\arshg\OneDrive\Desktop\stockPredictor\services\nifty-fno</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
```

## 3. Broker Credentials Setup (for Live Spread Recording)

1. Set `GROWW_API_KEY` and `GROWW_ACCESS_TOKEN` in `services/nifty-fno/.env` (gitignored).
2. Run the chain recorder at `09:30`, `11:00`, `13:00`, `15:00` IST (`ATM +- 5` strikes).
3. Once `>= 60` sessions are recorded, run `python scripts/estimate_spreads.py` to populate `docs/spread_model.json`.
