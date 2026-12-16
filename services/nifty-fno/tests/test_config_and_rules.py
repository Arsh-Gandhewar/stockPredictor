"""Tests for dated NSE/SEBI configuration resolution across rule periods."""

from datetime import date
from pathlib import Path
import pytest

from nifty_fno.config_loader import DatedRuleResolver


RULES_DIR = Path(__file__).resolve().parents[1] / "config" / "rules"


@pytest.fixture
def rules() -> DatedRuleResolver:
    return DatedRuleResolver(RULES_DIR)


def test_dated_lot_size_transitions(rules: DatedRuleResolver) -> None:
    assert rules.get_lot_size_rule(date(2024, 1, 15)).lot_size == 50
    assert rules.get_lot_size_rule(date(2024, 6, 1)).lot_size == 25
    assert rules.get_lot_size_rule(date(2025, 6, 1)).lot_size == 75
    assert rules.get_lot_size_rule(date(2025, 12, 31)).lot_size == 65
    assert rules.get_lot_size_rule(date(2026, 12, 16)).lot_size == 65
    assert rules.get_lot_size_rule(date(2026, 12, 16)).strike_step == 50


def test_dated_stt_and_charges_transitions(rules: DatedRuleResolver) -> None:
    pre_oct_2024 = rules.get_charges_rule(date(2024, 5, 1))
    assert pre_oct_2024.futures_stt_sell_rate == pytest.approx(0.000125)
    assert pre_oct_2024.options_stt_sell_premium_rate == pytest.approx(0.000625)

    mid_regime = rules.get_charges_rule(date(2025, 11, 1))
    assert mid_regime.futures_stt_sell_rate == pytest.approx(0.0002)
    assert mid_regime.options_stt_sell_premium_rate == pytest.approx(0.0010)

    apr_2026 = rules.get_charges_rule(date(2026, 4, 1))
    assert apr_2026.futures_stt_sell_rate == pytest.approx(0.0005)
    assert apr_2026.options_stt_sell_premium_rate == pytest.approx(0.0015)

    dec_2026 = rules.get_charges_rule(date(2026, 12, 16))
    assert dec_2026.futures_stt_sell_rate == pytest.approx(0.0005)
    assert dec_2026.options_stt_sell_premium_rate == pytest.approx(0.0015)


def test_dated_expiry_and_dec_2026_session_split(rules: DatedRuleResolver) -> None:
    assert rules.get_expiry_rule(date(2025, 8, 28)).weekly_expiry_weekday == 3  # Thursday
    assert rules.get_expiry_rule(date(2025, 9, 2)).weekly_expiry_weekday == 1  # Tuesday

    pre_dec7 = rules.get_session_rule(date(2026, 12, 4))
    assert pre_dec7.expiring_index_close_ist == "15:30:00"
    assert pre_dec7.non_expiring_fno_close_ist == "15:30:00"

    post_dec7 = rules.get_session_rule(date(2026, 12, 7))
    assert post_dec7.expiring_index_close_ist == "15:30:00"
    assert post_dec7.non_expiring_fno_close_ist == "15:45:00"
    assert post_dec7.expiry_settlement_method == "constituents_30m_vwap"
    assert post_dec7.expiry_vwap_start_ist == "15:00:00"
    assert post_dec7.expiry_vwap_end_ist == "15:30:00"


def test_citations_recorded_with_date(rules: DatedRuleResolver) -> None:
    citations = rules.get_citations()
    assert citations["verified_date"] == "2026-12-16"
    assert "sebi_closing_auction_and_vwap_2026" in citations["citations"]
    assert "finance_act_2026_stt" in citations["citations"]
    assert "nse_lot_size_65" in citations["citations"]
