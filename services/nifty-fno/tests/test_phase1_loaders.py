"""Tests for Phase 1 NSE UDiFF, OI/FII, VIX, constituents, global cues, and events loaders."""

from datetime import date, datetime
import io
from pathlib import Path
import zipfile
import pandas as pd
import pytest

from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.db.session import create_db_engine, init_db, session_scope
from nifty_fno.loaders.events_loader import load_dated_macro_events, parse_nse_corporate_results_json
from nifty_fno.loaders.global_cues import normalize_continuous_bars, normalize_us_close_bars
from nifty_fno.loaders.nse_bhavcopy import parse_udiff_cash_csv, parse_udiff_fo_csv
from nifty_fno.loaders.nse_flows_and_oi import parse_fii_dii_records, parse_participant_oi_csv
from nifty_fno.loaders.repository import Phase1Repository
from nifty_fno.loaders.vix_and_constituents import parse_constituents_csv, parse_india_vix_csv
from nifty_fno.models.time_contracts import IST, filter_known_at


RULES_DIR = Path(__file__).resolve().parents[1] / "config" / "rules"


@pytest.fixture
def rules() -> DatedRuleResolver:
    return DatedRuleResolver(RULES_DIR)


def test_udiff_cash_and_fo_bhavcopy_parsing_and_known_at(rules: DatedRuleResolver) -> None:
    cash_csv = (
        "MktType,TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,"
        "TtlTradgVol,TtlTrfVal,TtlNbOfTrades,OpnPrc,HghPrc,LwPrc,ClsPrc,LastPrc,PrvsClsPrc\n"
        "N,2026-12-15,2026-12-15,CM,NSE,EQ,1333,INE040A01034,HDFCBANK,EQ,"
        "12000000,21600000000,250000,1790.0,1812.0,1785.0,1805.5,1804.0,1792.0\n"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("BhavCopy_NSE_CM_0_0_0_20261215_F_0000.csv", cash_csv)

    cash_rows = parse_udiff_cash_csv(buf.getvalue(), rules, symbols_filter={"HDFCBANK"})
    assert len(cash_rows) == 1
    assert cash_rows[0].event_time == datetime(2026, 12, 15, 15, 30, tzinfo=IST)
    assert cash_rows[0].known_at == datetime(2026, 12, 15, 18, 30, tzinfo=IST)
    # Same-day 08:45 IST MUST NOT see same-day bhavcopy; next-day 08:45 IST MUST see it.
    assert filter_known_at(cash_rows, datetime(2026, 12, 15, 8, 45, tzinfo=IST)) == []
    assert len(filter_known_at(cash_rows, datetime(2026, 12, 16, 8, 45, tzinfo=IST))) == 1

    fo_csv = (
        "TradDt,FinInstrmTp,TckrSymb,ExpirDt,StrkPrc,OptnTp,OpnPrc,HghPrc,LwPrc,ClsPrc,SttlmPrc,"
        "PrvsClsPrc,TtlTradgVol,TtlTrfVal,OpenInterest,ChgInOpenInterest\n"
        "2026-12-15,OPTIDX,NIFTY,2026-12-15,24850.0,CE,95.0,115.0,22.0,25.0,25.0,92.0,180000,1000000,2200000,-400000\n"
        "2026-12-15,FUTIDX,NIFTY,2026-12-29,0.0,XX,24800.0,24910.0,24780.0,24870.0,24872.0,24810.0,95000,1500000,11500000,250000\n"
    )
    fo_rows = parse_udiff_fo_csv(fo_csv, rules, symbols_filter=("NIFTY",))
    assert len(fo_rows) == 2
    exp_opt = next(r for r in fo_rows if r.instrument_type == "OPTIDX")
    non_exp_fut = next(r for r in fo_rows if r.instrument_type == "FUTIDX")
    # Post Dec 7, 2026 rule: expiring index closes 15:30, non-expiring futures trade to 15:45
    assert exp_opt.event_time.strftime("%H:%M:%S") == "15:30:00"
    assert non_exp_fut.event_time.strftime("%H:%M:%S") == "15:45:00"


def test_participant_oi_fii_dii_vix_and_constituents(rules: DatedRuleResolver) -> None:
    part_csv = (
        "Participant wise Open Interest (no. of contracts) in Equity Derivatives as on Dec 15 2026\n"
        "Client Type,Future Index Long,Future Index Short,Future Stock Long,Future Stock Short,"
        "Option Index Call Long,Option Index Put Long,Option Index Call Short,Option Index Put Short,"
        "Option Stock Call Long,Option Stock Put Long,Option Stock Call Short,Option Stock Put Short,"
        "Total Long Contracts,Total Short Contracts\n"
        "Client,210000,180000,1200000,450000,3500000,3200000,3900000,3600000,100,100,100,100,8510200,8130200\n"
        "DII,55000,62000,180000,1900000,12000,45000,5000,8000,0,0,0,0,2247000,1975000\n"
        "FII,110000,145000,980000,720000,1200000,1400000,900000,1100000,0,0,0,0,3690000,2865000\n"
        "Pro,48000,36000,340000,630000,950000,800000,857000,737000,0,0,0,0,2138000,2203000\n"
        "TOTAL,423000,423000,2700000,2700000,5662000,5445000,5662000,5445000,100,100,100,100,16585200,15173200\n"
    )
    oi_rows = parse_participant_oi_csv(part_csv, date(2026, 12, 15), rules)
    assert len(oi_rows) == 4
    assert {r.client_type for r in oi_rows} == {"Client", "DII", "FII", "Pro"}

    flows = parse_fii_dii_records(
        [
            {"category": "FII/FPI", "date": "15-Dec-2026", "buyValue": "11250.4", "sellValue": "12400.9", "netValue": "-1150.5"},
            {"category": "DII", "date": "15-Dec-2026", "buyValue": "10900.0", "sellValue": "9400.0", "netValue": "1500.0"},
        ],
        rules,
    )
    assert len(flows) == 2
    assert flows[0].category == "FII"
    assert flows[0].net_value_cr == pytest.approx(-1150.5)

    vix_csv = "Date,Open,High,Low,Close,Prev. Close\n2026-12-15,13.20,13.85,12.95,13.38,13.10\n"
    vix = parse_india_vix_csv(vix_csv, rules, known_at=datetime(2026, 12, 15, 17, 0, tzinfo=IST))
    assert len(vix) == 1
    assert vix[0].close == pytest.approx(13.38)

    const_csv = "Company Name,Industry,Symbol,Series,ISIN Code\nHDFC Bank Ltd.,Financial Services,HDFCBANK,EQ,INE040A01034\n"
    const = parse_constituents_csv(
        const_csv,
        as_of_date=date(2026, 12, 15),
        known_at=datetime(2026, 12, 15, 19, 0, tzinfo=IST),
    )
    assert len(const) == 1
    assert const[0].weight_pct is None
    assert "unavailable free" in (const[0].notes or "").lower()


def test_global_cues_cutoff_prevents_intraday_lookahead(rules: DatedRuleResolver) -> None:
    us_df = pd.DataFrame(
        {"Open": [6040.0], "High": [6060.0], "Low": [6030.0], "Close": [6055.0]},
        index=[pd.Timestamp("2026-12-15")],
    )
    us_bars = normalize_us_close_bars("^GSPC", us_df)
    # 16:00 America/New_York on Dec 15 -> 02:30 IST Dec 16 (< 08:45 IST Dec 16!)
    assert us_bars[0].known_at == datetime(2026, 12, 16, 2, 30, tzinfo=IST)

    # Continuous 1h Brent bars at 07:00-08:00 IST and 08:00-09:00 IST
    fx_df = pd.DataFrame(
        {
            "Open": [73.0, 73.4],
            "High": [73.5, 73.9],
            "Low": [72.9, 73.3],
            "Close": [73.4, 73.8],
        },
        index=[
            pd.Timestamp("2026-12-16 07:00:00+05:30"),
            pd.Timestamp("2026-12-16 08:00:00+05:30"),
        ],
    )
    cutoff = datetime(2026, 12, 16, 8, 45, tzinfo=IST)
    kept = normalize_continuous_bars("BZ=F", "commodity", fx_df, cutoff_ist=cutoff, bar_interval_minutes=60)
    # Only the 07:00-08:00 bar (closes 08:00 <= 08:45) may remain; 08:00-09:00 bar excluded!
    assert len(kept) == 1
    assert kept[0].event_time == datetime(2026, 12, 16, 8, 0, tzinfo=IST)

    macro = load_dated_macro_events(rules, decision_time=cutoff)
    assert any(m.event_id == "RBI-MPC-2026-12" for m in macro)
    corp = parse_nse_corporate_results_json(
        [{"symbol": "INFY", "purpose": "Financial Results", "bm_date": "2027-01-16", "an_dt": "2026-12-16 08:10:00"}],
    )
    assert len(corp) == 1
    assert corp[0].known_at <= cutoff


def test_repository_deduplicates_bhavcopy_and_logs_audit(tmp_path: Path, rules: DatedRuleResolver) -> None:
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'repo.db').as_posix()}")
    init_db(engine)
    cash_csv = (
        "TradDt,TckrSymb,ISIN,SctySrs,TtlTradgVol,TtlTrfVal,TtlNbOfTrades,OpnPrc,HghPrc,LwPrc,ClsPrc\n"
        "2026-12-15,RELIANCE,INE002A01018,EQ,1000000,1300000000,50000,1290.0,1310.0,1285.0,1302.0\n"
        "2026-12-15,RELIANCE,INE002A01018,EQ,1000000,1300000000,50000,1290.0,1310.0,1285.0,1302.0\n"
    )
    rows = parse_udiff_cash_csv(cash_csv, rules, symbols_filter={"RELIANCE"})
    with session_scope(engine) as session:
        repo = Phase1Repository(session)
        res = repo.save_cash_bhavcopy(rows)
        assert res.raw_rows_seen == 2
        assert res.inserted_rows == 1
        assert res.duplicate_rows_detected == 1
