-- PostgreSQL + TimescaleDB hypertable setup for NIFTY 50 Options & F&O Platform.
-- Covers all high-frequency time-series tables preserving immutable historical observations.

CREATE EXTENSION IF NOT EXISTS timescaledb;

DO $$
DECLARE
    tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'market_ticks',
        'ohlc_candles',
        'option_chain_snapshots',
        'futures_data',
        'market_features',
        'technical_indicators',
        'volatility_features',
        'market_breadth',
        'model_predictions',
        'generated_signals',
        'fo_bhavcopy',
        'cash_bhavcopy',
        'global_cues'
    ]
    LOOP
        IF to_regclass('public.' || tbl) IS NOT NULL THEN
            IF tbl IN ('market_ticks', 'option_chain_snapshots') THEN
                PERFORM create_hypertable(tbl, 'event_time', chunk_time_interval => INTERVAL '1 day', if_not_exists => TRUE);
            ELSIF tbl IN ('ohlc_candles', 'futures_data', 'market_features', 'technical_indicators', 'volatility_features', 'market_breadth') THEN
                PERFORM create_hypertable(tbl, 'event_time', chunk_time_interval => INTERVAL '7 days', if_not_exists => TRUE);
            ELSIF tbl IN ('model_predictions', 'generated_signals') THEN
                PERFORM create_hypertable(tbl, 'decision_time', chunk_time_interval => INTERVAL '30 days', if_not_exists => TRUE);
            ELSE
                PERFORM create_hypertable(tbl, 'event_time', chunk_time_interval => INTERVAL '90 days', if_not_exists => TRUE);
            END IF;
        END IF;
    END LOOP;
END $$;
