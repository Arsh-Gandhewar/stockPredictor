"""Date-partitioned Parquet storage preserving IST event_time and known_at."""

from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Optional
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from nifty_fno.models.time_contracts import IST, ensure_ist


class ParquetArchiveStore:
    """Writes and queries immutable Parquet partitions for historical backtesting."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def write_partition(
        self,
        dataset: str,
        partition_date: date,
        rows: Iterable[dict[str, object]],
    ) -> Path:
        records = list(rows)
        if not records:
            raise ValueError(f"Cannot write empty Parquet partition for {dataset}/{partition_date}")
        df = pd.DataFrame(records)
        for col in ("event_time", "known_at"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], utc=True)

        target_dir = self.base_dir / dataset / f"date={partition_date.isoformat()}"
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / "data.parquet"
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, out_path, compression="snappy")
        return out_path

    def read_dataset(
        self,
        dataset: str,
        *,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        decision_time: Optional[datetime] = None,
    ) -> pd.DataFrame:
        ds_dir = self.base_dir / dataset
        if not ds_dir.exists():
            return pd.DataFrame()
        frames: list[pd.DataFrame] = []
        for part_dir in sorted(ds_dir.glob("date=*")):
            try:
                p_date = date.fromisoformat(part_dir.name.split("=", 1)[1])
            except ValueError:
                continue
            if start_date and p_date < start_date:
                continue
            if end_date and p_date > end_date:
                continue
            pq_file = part_dir / "data.parquet"
            if pq_file.exists():
                frames.append(pq.read_table(pq_file).to_pandas())
        if not frames:
            return pd.DataFrame()

        df = pd.concat(frames, ignore_index=True)
        for col in ("event_time", "known_at"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], utc=True).dt.tz_convert(IST)
        if decision_time is not None and "known_at" in df.columns:
            dt_ist = ensure_ist(decision_time)
            df = df[df["known_at"] <= dt_ist].reset_index(drop=True)
        return df
