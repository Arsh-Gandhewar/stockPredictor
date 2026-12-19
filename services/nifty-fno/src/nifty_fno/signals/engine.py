"""Fail-closed Signal Generation Engine deciding BUY_CE, BUY_PE, or NO_TRADE."""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import math
from typing import Literal, Optional
import uuid

from nifty_fno.analytics.options_chain import OptionChainAnalytics
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.horizons import HORIZON_CONFIGS
from nifty_fno.ml.model_direction import DirectionForecast
from nifty_fno.ml.model_positioning import PositioningForecast
from nifty_fno.ml.model_premium import BarrierHitEstimate, OptionPremiumPredictor
from nifty_fno.ml.model_regime import RegimeForecast
from nifty_fno.ml.model_volatility import VolatilityForecast
from nifty_fno.models.market_records import OptionChainMinuteRecord
from nifty_fno.models.time_contracts import ensure_ist
from nifty_fno.signals.contract_selector import ContractSelectionConfig, select_option_contract
from nifty_fno.signals.costs_calculator import compute_fno_charges


SignalAction = Literal["BUY_CE", "BUY_PE", "NO_TRADE"]


@dataclass(frozen=True)
class SignalThresholds:
    min_calibrated_direction_prob: float = 0.52
    max_uncertainty_sideways_prob: float = 0.55
    min_expected_net_return_pct: float = 0.03
    min_risk_reward_ratio: float = 1.20
    sl_atr_option_fraction: float = 0.20
    t1_multiplier: float = 1.35
    t2_multiplier: float = 2.10


@dataclass(frozen=True)
class GeneratedSignal:
    signal_id: str
    prediction_id: str
    decision_time: datetime
    expires_at: datetime
    horizon: str
    action: SignalAction
    underlying_price: float
    instrument: Optional[str]
    option_type: Optional[Literal["CE", "PE"]]
    strike: Optional[float]
    expiry_date: Optional[date]
    entry_low: Optional[float]
    entry_high: Optional[float]
    stop_loss: Optional[float]
    target_1: Optional[float]
    target_2: Optional[float]
    holding_period_label: str
    prob_up: float
    prob_down: float
    prob_sideways: float
    prob_target_before_sl: Optional[float]
    expected_gross_return: float
    expected_net_return: float
    estimated_costs_inr: float
    max_capital_exposure_inr: float
    regime: str
    iv_condition: str
    confidence: float
    model_version: str
    feature_hash: str
    reasons: list[str] = field(default_factory=list)
    invalidation_conditions: list[str] = field(default_factory=list)
    is_demo: bool = False
    skill_verdict: str = "NO_SKILL"
    expected_value_inr: Optional[float] = None
    ev_lower_bound_inr: Optional[float] = None


class SignalEngine:
    """Combines Models A-G, horizon skill verification, verified barrier-hit EV, and fail-closed safety gates."""

    def __init__(
        self,
        *,
        rules: DatedRuleResolver,
        thresholds: SignalThresholds | None = None,
        selector_config: ContractSelectionConfig | None = None,
    ) -> None:
        self.rules = rules
        self.thresholds = thresholds or SignalThresholds()
        self.selector_config = selector_config or ContractSelectionConfig()
        self.premium_predictor = OptionPremiumPredictor()

    def generate_signal(
        self,
        *,
        prediction_id: str,
        decision_time: datetime,
        horizon: str,
        underlying_price: float,
        direction: DirectionForecast,
        volatility: VolatilityForecast,
        regime: RegimeForecast,
        positioning: PositioningForecast,
        chain: list[OptionChainMinuteRecord],
        chain_analytics: Optional[OptionChainAnalytics],
        model_version: str,
        feature_hash: str,
        data_is_stale: bool = False,
        feed_disconnected: bool = False,
        calibration_degraded: bool = False,
        skill_verdict: str = "NO_SKILL",
        barrier_estimate: Optional[BarrierHitEstimate] = None,
        live_oos_n: Optional[int] = None,
        live_oos_bss_ci_low: Optional[float] = None,
        live_oos_eligible: Optional[bool] = None,
        live_oos_n_eff: Optional[float] = None,
        live_oos_status: Optional[str] = None,
        live_oos_min_samples: int = 250,
        live_oos_min_eff_samples: int = 100,
        is_demo: bool = False,
        lots: int = 1,
    ) -> GeneratedSignal:
        dt_ist = ensure_ist(decision_time)
        spec = HORIZON_CONFIGS[horizon]
        expires_at = dt_ist + timedelta(minutes=max(5, spec.minutes))
        iv_cond = volatility.vol_regime_signal

        def _no_trade(reasons: list[str], extra_invalidations: Optional[list[str]] = None) -> GeneratedSignal:
            return GeneratedSignal(
                signal_id=f"sig-{uuid.uuid4().hex[:12]}",
                prediction_id=prediction_id,
                decision_time=dt_ist,
                expires_at=expires_at,
                horizon=horizon,
                action="NO_TRADE",
                underlying_price=underlying_price,
                instrument=None,
                option_type=None,
                strike=None,
                expiry_date=None,
                entry_low=None,
                entry_high=None,
                stop_loss=None,
                target_1=None,
                target_2=None,
                holding_period_label=spec.holding_label,
                prob_up=direction.prob_up,
                prob_down=direction.prob_down,
                prob_sideways=direction.prob_sideways,
                prob_target_before_sl=None,
                expected_gross_return=direction.expected_return,
                expected_net_return=0.0,
                estimated_costs_inr=0.0,
                max_capital_exposure_inr=0.0,
                regime=regime.label,
                iv_condition=iv_cond,
                confidence=max(direction.prob_sideways, direction.prob_up, direction.prob_down),
                model_version=model_version,
                feature_hash=feature_hash,
                reasons=reasons,
                invalidation_conditions=extra_invalidations or ["Wait for verified edge & clean feeds."],
                is_demo=is_demo,
                skill_verdict=skill_verdict,
                expected_value_inr=None,
                ev_lower_bound_inr=None,
            )

        # Gate 1: Hard operational, skill-verification & calibration safety checks
        blockers: list[str] = []
        if feed_disconnected:
            blockers.append("BLOCKED: Market data feed disconnected.")
        if data_is_stale:
            blockers.append("BLOCKED: Market quotes failed freshness SLA (stale).")
        if calibration_degraded:
            blockers.append("BLOCKED: Model probability calibration degraded (circuit breaker active).")
        if skill_verdict != "VERIFIED_SKILL":
            blockers.append(
                f"NO_DEMONSTRATED_SKILL: Horizon '{horizon}' skill_verdict='{skill_verdict}' "
                "(requires VERIFIED_SKILL under pre-registered evaluation protocol)."
            )
        min_live_req = max(250, int(live_oos_min_samples))
        if live_oos_eligible is False:
            blockers.append(
                f"LIVE_OOS_GATE_BLOCKED: live_oos_eligible=False (status={live_oos_status}, "
                f"n_live={live_oos_n}, n_eff={live_oos_n_eff}, bss_ci_low={live_oos_bss_ci_low})."
            )
        elif live_oos_status is not None and live_oos_status != "ELIGIBLE":
            blockers.append(
                f"LIVE_OOS_GATE_BLOCKED: live_oos_status='{live_oos_status}' (requires 'ELIGIBLE')."
            )
        elif (
            live_oos_n is None
            or live_oos_n < min_live_req
            or live_oos_bss_ci_low is None
            or not math.isfinite(float(live_oos_bss_ci_low))
            or float(live_oos_bss_ci_low) <= 0.0
        ):
            blockers.append(
                f"LIVE_OOS_GATE_BLOCKED: live_oos n_live={live_oos_n} (requires >={min_live_req}) "
                f"and bss_ci_low={live_oos_bss_ci_low} (requires >0.0)."
            )
        elif live_oos_n_eff is not None and (
            not math.isfinite(float(live_oos_n_eff)) or float(live_oos_n_eff) < float(live_oos_min_eff_samples)
        ):
            blockers.append(
                f"LIVE_OOS_GATE_BLOCKED: overlap-adjusted n_eff={live_oos_n_eff} "
                f"(requires >={live_oos_min_eff_samples})."
            )
        if not chain or chain_analytics is None:
            blockers.append("BLOCKED: Option chain snapshot incomplete or empty.")
        if blockers:
            return _no_trade(blockers)

        # Gate 2: Uncertainty & directional probability threshold
        if direction.prob_sideways >= self.thresholds.max_uncertainty_sideways_prob:
            return _no_trade(
                [f"NO_TRADE: Sideways probability {direction.prob_sideways:.2%} indicates insufficient directional edge."]
            )

        opt_type: Literal["CE", "PE"]
        dir_prob: float
        signed_move_pts: float
        if direction.prob_up >= direction.prob_down and direction.prob_up >= self.thresholds.min_calibrated_direction_prob:
            opt_type = "CE"
            dir_prob = direction.prob_up
            signed_move_pts = abs(direction.expected_return) * underlying_price
        elif direction.prob_down > direction.prob_up and direction.prob_down >= self.thresholds.min_calibrated_direction_prob:
            opt_type = "PE"
            dir_prob = direction.prob_down
            signed_move_pts = -abs(direction.expected_return) * underlying_price
        else:
            return _no_trade(
                [
                    f"NO_TRADE: Calibrated directional probabilities (up={direction.prob_up:.2%}, "
                    f"down={direction.prob_down:.2%}) below {self.thresholds.min_calibrated_direction_prob:.2%} threshold."
                ]
            )

        # Gate 3: Liquid contract selection (Delta, Spread, Volume, OI, DTE, authentic quotes)
        contract, sel_rejections = select_option_contract(
            chain=chain,
            option_type=opt_type,
            as_of_ist=dt_ist,
            config=self.selector_config,
        )
        if contract is None:
            return _no_trade([f"NO_TRADE: No liquid {opt_type} contract qualified: {'; '.join(sel_rejections)}"])

        # Gate 4: Verified barrier-hit estimator (no linear-tilt heuristic permitted)
        holding_days = max(1.0 / 24.0, spec.minutes / (24.0 * 60.0))
        effective_barrier = (
            barrier_estimate
            if barrier_estimate is not None
            else self.premium_predictor.estimate_barrier_and_quantiles(
                current_premium=contract.ask,
                forecast_underlying_move_pts=signed_move_pts,
                forecast_iv_shift=(volatility.blended_annual_vol - contract.iv) * 0.25,
                delta=contract.delta,
                gamma=contract.gamma,
                theta_daily=contract.theta_daily,
                vega_1pct=contract.vega_1pct,
                dte_days=contract.dte_days,
                holding_days=holding_days,
                bid_ask_spread_pct=contract.spread_pct,
            )
        )
        if (
            not effective_barrier.available
            or effective_barrier.p_t1 is None
            or effective_barrier.p_sl is None
            or effective_barrier.p_timeout is None
        ):
            return _no_trade(
                [
                    f"NO_TRADE: Verified barrier-hit estimator unavailable "
                    f"({effective_barrier.reason or effective_barrier.source}); heuristic linear-tilt disabled."
                ]
            )

        p_t1 = float(effective_barrier.p_t1)
        p_sl = float(effective_barrier.p_sl)
        p_to = float(effective_barrier.p_timeout)
        prob_sum = p_t1 + p_sl + p_to
        if min(p_t1, p_sl, p_to) < 0.0 or abs(prob_sum - 1.0) > 0.05:
            return _no_trade([f"NO_TRADE: Invalid barrier probabilities (sum={prob_sum:.4f})."])
        p_t1, p_sl, p_to = p_t1 / prob_sum, p_sl / prob_sum, p_to / prob_sum

        # Gate 5: Executable Ask entry, range/Greek-informed SL & targets, and TRUE EV (zero spread double-counting)
        entry_px = contract.ask
        entry_low = round(min(contract.ltp, contract.ask), 2)
        entry_high = round(contract.ask, 2)
        spread_abs = max(0.0, contract.ask - contract.bid)

        prem_fc = self.premium_predictor.predict(
            current_premium=entry_px,
            forecast_underlying_move_pts=signed_move_pts,
            forecast_iv_shift=(volatility.blended_annual_vol - contract.iv) * 0.25,
            delta=contract.delta,
            gamma=contract.gamma,
            theta_daily=contract.theta_daily,
            vega_1pct=contract.vega_1pct,
            dte_days=contract.dte_days,
            holding_days=holding_days,
            bid_ask_spread_pct=contract.spread_pct,
        )

        # Anchor SL distance on fraction of premium bounded by underlying range * |delta|
        u_range_pts = max(0.0, abs(volatility.expected_range_high_pct - volatility.expected_range_low_pct) * underlying_price * 0.5) if hasattr(volatility, "expected_range_high_pct") else 0.0
        greek_sl = abs(contract.delta) * u_range_pts if u_range_pts > 0 else 0.0
        sl_dist = max(4.0, round(max(entry_px * self.thresholds.sl_atr_option_fraction, greek_sl * 0.45), 2))
        stop_loss = round(max(1.0, entry_px - sl_dist), 2)
        raw_upside = max(sl_dist * self.thresholds.t1_multiplier, prem_fc.predicted_premium - entry_px)
        target_1 = round(entry_px + raw_upside, 2)
        target_2 = round(entry_px + raw_upside * (self.thresholds.t2_multiplier / self.thresholds.t1_multiplier), 2)

        rr = (target_1 - entry_px) / max(entry_px - stop_loss, 1e-6)
        if rr < self.thresholds.min_risk_reward_ratio:
            return _no_trade([f"NO_TRADE: Risk/reward {rr:.2f} below minimum {self.thresholds.min_risk_reward_ratio:.2f}."])

        qty = contract.lot_size * lots
        capital_exposure = entry_px * qty

        # Statutory charges only (`slippage_bps_per_side=0.0`) because Ask entry and Bid exits already price the spread.
        chg_t1 = compute_fno_charges(
            as_of_date=dt_ist.date(),
            rules=self.rules,
            instrument_kind="OPTIDX",
            lots=lots,
            entry_price=entry_px,
            exit_price=target_1,
            slippage_bps_per_side=0.0,
            lot_size_override=contract.lot_size,
        )
        chg_sl = compute_fno_charges(
            as_of_date=dt_ist.date(),
            rules=self.rules,
            instrument_kind="OPTIDX",
            lots=lots,
            entry_price=entry_px,
            exit_price=stop_loss,
            slippage_bps_per_side=0.0,
            lot_size_override=contract.lot_size,
        )
        to_mid = (
            effective_barrier.timeout_exit_premium
            if effective_barrier.timeout_exit_premium is not None
            else (effective_barrier.p50_premium if effective_barrier.p50_premium is not None else entry_px)
        )
        timeout_exit_bid = round(max(0.05, to_mid - spread_abs), 2)
        chg_to = compute_fno_charges(
            as_of_date=dt_ist.date(),
            rules=self.rules,
            instrument_kind="OPTIDX",
            lots=lots,
            entry_price=entry_px,
            exit_price=timeout_exit_bid,
            slippage_bps_per_side=0.0,
            lot_size_override=contract.lot_size,
        )

        net_win_inr = (target_1 - entry_px) * qty - chg_t1.total_charges_only_inr
        net_loss_abs_inr = (entry_px - stop_loss) * qty + chg_sl.total_charges_only_inr
        net_timeout_pnl_inr = (timeout_exit_bid - entry_px) * qty - chg_to.total_charges_only_inr

        expected_charges_inr = (
            p_t1 * chg_t1.total_charges_only_inr
            + p_sl * chg_sl.total_charges_only_inr
            + p_to * chg_to.total_charges_only_inr
        )
        expected_gross_inr = (
            p_t1 * (target_1 - entry_px) * qty
            - p_sl * (entry_px - stop_loss) * qty
            + p_to * (timeout_exit_bid - entry_px) * qty
        )
        ev_inr = p_t1 * net_win_inr - p_sl * net_loss_abs_inr + p_to * net_timeout_pnl_inr
        if effective_barrier.ev_lower_bound_inr is not None:
            ev_lower_bound = float(effective_barrier.ev_lower_bound_inr)
        elif effective_barrier.prob_std_error is not None:
            ev_lower_bound = ev_inr - 1.96 * float(effective_barrier.prob_std_error) * (net_win_inr + net_loss_abs_inr)
        else:
            ev_lower_bound = ev_inr

        exp_gross_ret = expected_gross_inr / max(capital_exposure, 1e-6)
        exp_net_ret = ev_inr / max(capital_exposure, 1e-6)

        if ev_lower_bound <= 0.0 or exp_net_ret < self.thresholds.min_expected_net_return_pct:
            return _no_trade(
                [
                    f"NON_POSITIVE_EV: True EV=INR {ev_inr:.2f} (lower bound=INR {ev_lower_bound:.2f}, "
                    f"net_ret={exp_net_ret:.2%}) after INR {expected_charges_inr:.2f} dated statutory charges "
                    "and ask/bid spread fails EV > 0 gate."
                ]
            )

        reasons = [
            f"Horizon '{horizon}' skill_verdict={skill_verdict}; Model A calibrated P({opt_type})={dir_prob:.2%}",
            f"Barrier probs ({effective_barrier.source}): P(T1)={p_t1:.2%}, P(SL)={p_sl:.2%}, P(TO)={p_to:.2%}",
            f"Regime={regime.label} (conf={regime.confidence:.2f}), Vol={iv_cond} (forecast={volatility.blended_annual_vol:.1%})",
            f"True EV=INR {ev_inr:.2f} (LB=INR {ev_lower_bound:.2f}, {exp_net_ret:.2%}) after INR {expected_charges_inr:.2f} dated NSE charges (zero spread double-count)",
        ]
        invalidations = [
            f"Exit if option closes below SL INR {stop_loss:.2f}",
            f"Invalidate on regime flip away from {regime.label} or spread > {self.selector_config.max_spread_pct:.1%}",
        ]
        if opt_type == "CE" and chain_analytics.top_put_support_strike:
            invalidations.append(f"Support breach below {int(chain_analytics.top_put_support_strike)} Put OI wall")
        if opt_type == "PE" and chain_analytics.top_call_resistance_strike:
            invalidations.append(f"Breakout above {int(chain_analytics.top_call_resistance_strike)} Call OI resistance")

        return GeneratedSignal(
            signal_id=f"sig-{uuid.uuid4().hex[:12]}",
            prediction_id=prediction_id,
            decision_time=dt_ist,
            expires_at=expires_at,
            horizon=horizon,
            action="BUY_CE" if opt_type == "CE" else "BUY_PE",
            underlying_price=underlying_price,
            instrument=contract.symbol,
            option_type=opt_type,
            strike=contract.strike,
            expiry_date=date.fromisoformat(contract.expiry_date),
            entry_low=entry_low,
            entry_high=entry_high,
            stop_loss=stop_loss,
            target_1=target_1,
            target_2=target_2,
            holding_period_label=spec.holding_label,
            prob_up=direction.prob_up,
            prob_down=direction.prob_down,
            prob_sideways=direction.prob_sideways,
            prob_target_before_sl=round(p_t1, 4),
            expected_gross_return=round(exp_gross_ret, 5),
            expected_net_return=round(exp_net_ret, 5),
            estimated_costs_inr=round(expected_charges_inr, 2),
            max_capital_exposure_inr=round(capital_exposure, 2),
            regime=regime.label,
            iv_condition=iv_cond,
            confidence=round(dir_prob, 4),
            model_version=model_version,
            feature_hash=feature_hash,
            reasons=reasons,
            invalidation_conditions=invalidations,
            is_demo=is_demo,
            skill_verdict=skill_verdict,
            expected_value_inr=round(ev_inr, 2),
            ev_lower_bound_inr=round(ev_lower_bound, 2),
        )
