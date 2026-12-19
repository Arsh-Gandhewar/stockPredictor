"""Phase 9 tests: real NSE UDiFF + legacy F&O parsers, cutover URL routing, and strict PIT checks."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
import pytest

from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.loaders.nse_bhavcopy import (
    NseArchiveClient,
    UDIFF_CUTOVER_DATE,
    parse_legacy_fo_csv,
    parse_udiff_fo_csv,
)
from nifty_fno.models.time_contracts import IST, combine_ist


RULES_DIR = Path(__file__).resolve().parents[1] / "config" / "rules"


def test_real_udiff_header_and_idf_ido_codes_parse_cleanly() -> None:
    rules = DatedRuleResolver(RULES_DIR)
    csv_text = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,"
        "StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,"
        "SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty\n"
        "2025-12-16,2025-12-16,FO,NSE,IDF,123,,NIFTY,,2025-12-30,2025-12-30,0,,NIFTY25DECFUT,"
        "25900,25950,25850,25910,25910,25890,25860,25910,1200000,45000,15000,30000000000,12000,F1,75\n"
        "2025-12-16,2025-12-16,FO,NSE,IDO,124,,NIFTY,,2025-12-23,2025-12-23,25900,CE,NIFTY25D2325900CE,"
        "120,145,110,130,130,125,25860,130,4500000,250000,180000,350000000000,90000,F1,75\n"
        "2025-12-16,2025-12-16,FO,NSE,STO,125,,RELIANCE,,2025-12-30,2025-12-30,1300,CE,REL,"
        "10,12,9,11,11,10,1295,11,10000,0,500,1000000,100,F1,500\n"
    )
    recs = parse_udiff_fo_csv(csv_text, rules, symbols_filter=("NIFTY",), default_release_time_ist="23:00:00")
    assert len(recs) == 2
    fut = next(r for r in recs if r.instrument_type == "FUTIDX")
    opt = next(r for r in recs if r.instrument_type == "OPTIDX")
    assert fut.close == 25910.0 and fut.open_interest == 1200000 and fut.change_in_oi == 45000
    assert opt.strike == 25900.0 and opt.option_type == "CE" and opt.open_interest == 4500000
    assert opt.known_at <= combine_ist(date(2025, 12, 17), "08:45:00")


def test_legacy_fo_csv_parser_and_cutover_url_routing() -> None:
    rules = DatedRuleResolver(RULES_DIR)
    csv_text = (
        "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,\n"
        "FUTIDX,NIFTY,25-Jul-2024,0,XX,24300,24400,24250,24350,24350,95000,578000.0,11500000,-120000,05-JUL-2024,\n"
        "OPTIDX,NIFTY,11-Jul-2024,24300,PE,120,150,100,130,130,220000,1350000.0,6200000,450000,05-JUL-2024,\n"
    )
    recs = parse_legacy_fo_csv(csv_text, rules, symbols_filter=("NIFTY",), default_release_time_ist="23:00:00")
    assert len(recs) == 2
    fut = next(r for r in recs if r.instrument_type == "FUTIDX")
    assert fut.trade_date == date(2024, 7, 5)
    assert fut.expiry_date == date(2024, 7, 25)
    assert fut.turnover_inr == pytest.approx(578000.0 * 100000.0)
    assert fut.open_interest == 11500000 and fut.change_in_oi == -120000

    client = NseArchiveClient()
    try:
        assert UDIFF_CUTOVER_DATE == date(2024, 7, 8)
        url_leg = client.build_fo_bhavcopy_url_for_date(date(2024, 7, 5))
        url_udi = client.build_fo_bhavcopy_url_for_date(date(2024, 7, 8))
        assert "historical/DERIVATIVES/2024/JUL/fo05JUL2024bhav.csv.zip" in url_leg
        assert "BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv.zip" in url_udi
    finally:
        client.close()


def test_pit_guard_rejects_feature_with_known_at_after_decision_time() -> None:
    from nifty_fno.ml.daily_learners import assert_records_pit_safe

    decision_dt = datetime(2026, 12, 17, 8, 45, tzinfo=IST)
    ok_rows = [{"trade_date": "2026-12-16", "known_at": datetime(2026, 12, 16, 23, 0, tzinfo=IST).isoformat(), "decision_time": decision_dt.isoformat()}]
    assert_records_pit_safe(ok_rows)

    bad_rows = [{"trade_date": "2026-12-16", "known_at": datetime(2026, 12, 17, 9, 15, tzinfo=IST).isoformat(), "decision_time": decision_dt.isoformat()}]
    with pytest.raises(ValueError, match="PIT violation"):
        assert_records_pit_safe(bad_rows)
