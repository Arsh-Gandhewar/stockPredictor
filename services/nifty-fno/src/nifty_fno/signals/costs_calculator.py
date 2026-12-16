"""Dated Indian F&O statutory charges, brokerage, GST, and slippage calculator."""

from dataclasses import dataclass
from datetime import date
from typing import Literal

from nifty_fno.config_loader import DatedRuleResolver


@dataclass(frozen=True)
class TradeChargeBreakdown:
    as_of_date: date
    instrument_kind: Literal["OPTIDX", "FUTIDX"]
    quantity: int
    buy_turnover_inr: float
    sell_turnover_inr: float
    brokerage_inr: float
    stt_inr: float
    exchange_tx_inr: float
    sebi_fee_inr: float
    stamp_duty_inr: float
    gst_inr: float
    slippage_inr: float
    total_charges_only_inr: float
    total_charges_and_slippage_inr: float


def compute_fno_charges(
    *,
    as_of_date: date,
    rules: DatedRuleResolver,
    instrument_kind: Literal["OPTIDX", "FUTIDX"],
    lots: int,
    entry_price: float,
    exit_price: float,
    slippage_bps_per_side: float | None = None,
    lot_size_override: int | None = None,
) -> TradeChargeBreakdown:
    """
    Compute exact dated round-trip charges (buy entry + sell exit for options buying / long futures).
    Every rate is resolved from `config/rules/charges_schedule.yaml` and `market_lot_sizes.yaml`.
    """
    lot_size = lot_size_override if lot_size_override is not None else rules.get_lot_size_rule(as_of_date).lot_size
    qty = lots * lot_size
    chg = rules.get_charges_rule(as_of_date)

    buy_val = entry_price * qty
    sell_val = exit_price * qty
    total_val = buy_val + sell_val

    brokerage = 2.0 * chg.brokerage_flat_per_order_inr
    sebi_fee = total_val * chg.sebi_turnover_rate

    if instrument_kind == "OPTIDX":
        stt = sell_val * chg.options_stt_sell_premium_rate
        exch_tx = total_val * chg.options_exchange_tx_rate
        stamp = buy_val * chg.options_stamp_duty_buy_rate
    else:
        stt = sell_val * chg.futures_stt_sell_rate
        exch_tx = total_val * chg.futures_exchange_tx_rate
        stamp = buy_val * chg.futures_stamp_duty_buy_rate

    gst = (brokerage + exch_tx + sebi_fee) * chg.gst_rate
    slip_bps = slippage_bps_per_side if slippage_bps_per_side is not None else chg.default_slippage_bps_per_side
    slippage = total_val * (slip_bps / 10000.0)

    charges_only = brokerage + stt + exch_tx + sebi_fee + stamp + gst
    return TradeChargeBreakdown(
        as_of_date=as_of_date,
        instrument_kind=instrument_kind,
        quantity=qty,
        buy_turnover_inr=round(buy_val, 6),
        sell_turnover_inr=round(sell_val, 6),
        brokerage_inr=round(brokerage, 6),
        stt_inr=round(stt, 6),
        exchange_tx_inr=round(exch_tx, 6),
        sebi_fee_inr=round(sebi_fee, 6),
        stamp_duty_inr=round(stamp, 6),
        gst_inr=round(gst, 6),
        slippage_inr=round(slippage, 6),
        total_charges_only_inr=round(charges_only, 6),
        total_charges_and_slippage_inr=round(charges_only + slippage, 6),
    )
