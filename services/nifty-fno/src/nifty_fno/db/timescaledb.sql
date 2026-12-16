-- PostgreSQL + TimescaleDB hypertable setup for NIFTY 50 F&O Research Platform.
-- Executed automatically on container bootstrap or after schema migration.

CREATE EXTENSION IF NOT EXISTS timescaledb;

DO $$
BEGIN
    IF to_regclass('public.option_chain_1m') IS NOT NULL THEN
        PERFORM create_hypertable('option_chain_1m', 'event_time', chunk_time_interval => INTERVAL '1 day', if_not_exists => TRUE);
    END IF;
    IF to_regclass('public.futures_ticks_1m') IS NOT NULL THEN
        PERFORM create_hypertable('futures_ticks_1m', 'event_time', chunk_time_interval => INTERVAL '7 days', if_not_exists => TRUE);
    END IF;
    IF to_regclass('public.fo_bhavcopy') IS NOT NULL THEN
        PERFORM create_hypertable('fo_bhavcopy', 'event_time', chunk_time_interval => INTERVAL '90 days', if_not_exists => TRUE);
    END IF;
    IF to_regclass('public.cash_bhavcopy') IS NOT NULL THEN
        PERFORM create_hypertable('cash_bhavcopy', 'event_time', chunk_time_interval => INTERVAL '90 days', if_not_exists => TRUE);
    END IF;
    IF to_regclass('public.global_cues') IS NOT NULL THEN
        PERFORM create_hypertable('global_cues', 'event_time', chunk_time_interval => INTERVAL '90 days', if_not_exists => TRUE);
    END IF;
END $$;
