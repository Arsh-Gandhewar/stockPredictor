import { Test, TestingModule } from '@nestjs/testing';
import { YahooMarketDataProvider } from './providers/yahoo-market-data.provider';
import { StockService } from './stock.service';
import { QuantPredictionService } from '../prediction/prediction.service';
import { DatabaseService } from '../../database/database.service';
import { NewsService } from '../news/news.service';

describe('Universal Provenance Contract & Zero Fake Data Regression Suite', () => {
  let provider: YahooMarketDataProvider;

  beforeEach(() => {
    provider = new YahooMarketDataProvider();
  });

  describe('1. Universal Provenance Contract Invariants on Market Quotes', () => {
    it('should assign authentic baseline provenance metadata to fallback seed quotes', async () => {
      // Force all upstream network mechanisms to fail
      jest.spyOn((provider as any).yf, 'quote').mockRejectedValue(new Error('Network ECONNREFUSED'));
      jest.spyOn(global, 'fetch').mockRejectedValue(new Error('Fetch failed'));
      jest.spyOn((provider as any).yf, 'chart').mockRejectedValue(new Error('Chart failed'));

      const fallbackQuote = await provider.getQuote('TCS.NS');

      expect(fallbackQuote).toBeDefined();
      expect(fallbackQuote.ticker).toBe('TCS.NS');
      expect(fallbackQuote.price).toBeGreaterThan(0);

      // Provenance contract assertions
      expect(fallbackQuote.source).toBe('OFFLINE_HARDCODED_BASELINE');
      expect(fallbackQuote.freshness).toBe('OFFLINE_FALLBACK');
      expect(fallbackQuote.isDegraded).toBe(true);
      expect(fallbackQuote.degradationReason).toBe(
        'PRIMARY_EXCHANGE_FEED_UNAVAILABLE_FALLBACK_TO_STATIC_BASELINE',
      );

      // Zero timestamp spoofing invariant: must NOT spoof current time on offline baseline
      expect(fallbackQuote.timestamp).toBe('2026-10-18T10:00:00.000Z');
      expect(fallbackQuote.sourceTimestamp).toBe('2026-10-18T10:00:00.000Z');
    });

    it('should preserve authentic sourceTimestamp and mark freshness CACHED on stale cache hits', async () => {
      const originalTime = '2026-10-18T09:30:00.000Z';
      const mockQuote = {
        ticker: 'INFY.NS',
        name: 'Infosys Limited',
        price: 1161.20,
        change: 51.20,
        changePercent: 4.61,
        dayHigh: 1170.00,
        dayLow: 1150.00,
        prevClose: 1110.00,
        open: 1155.00,
        volume: 25000000,
        marketState: 'REGULAR',
        exchange: 'NSE',
        timestamp: originalTime,
        sourceTimestamp: originalTime,
        serverReceivedAt: originalTime,
        source: 'YAHOO_FINANCE_LIVE',
        freshness: 'LIVE' as const,
        isDegraded: false,
      };

      // Populate provider lastQuotes with an existing quote
      (provider as any).lastQuotes.set('INFY.NS', mockQuote);

      // Force a network failure to trigger stale cache retrieval
      jest.spyOn((provider as any).yf, 'quote').mockRejectedValueOnce(new Error('Network ECONNREFUSED'));

      const retrieved = await provider.getQuote('INFY.NS');

      expect(retrieved.ticker).toBe('INFY.NS');
      expect(retrieved.freshness).toBe('CACHED');
      expect(retrieved.isDegraded).toBe(true);
      expect(retrieved.degradationReason).toBe('CACHED_STORE');
      // Original sourceTimestamp must be preserved, not overwritten with new Date()
      expect(retrieved.sourceTimestamp).toBe(originalTime);
    });

    it('should assign OFFLINE_FALLBACK to index benchmarks when upstream fails', async () => {
      // Force chart queries to fail for all indices
      jest.spyOn((provider as any).yf, 'chart').mockRejectedValue(new Error('Rate limited 429'));
      jest.spyOn(global, 'fetch').mockRejectedValue(new Error('Fetch failed'));

      const indices = await provider.getMarketSummary();

      expect(Array.isArray(indices)).toBe(true);
      expect(indices.length).toBeGreaterThan(0);

      for (const idx of indices) {
        expect(idx.source).toBe('OFFLINE_HARDCODED_BASELINE');
        expect(idx.freshness).toBe('OFFLINE_FALLBACK');
        expect(idx.isDegraded).toBe(true);
        expect(idx.timestamp).toBe('2026-10-18T10:00:00.000Z');
        expect(idx.sourceTimestamp).toBe('2026-10-18T10:00:00.000Z');
      }
    });
  });

  describe('2. Zero Fake Data Invariant on Historical Candles', () => {
    it('should return empty array and NEVER fabricate synthetic sine-wave/random-walk candles on failure', async () => {
      // Mock Yahoo Finance chart method rejecting
      jest.spyOn((provider as any).yf, 'chart').mockRejectedValueOnce(new Error('Upstream chart unavailable'));

      const candles = await provider.getHistoricalCandles('UNKNOWN_TICKER.NS', '1mo');

      // Must be an empty array, NOT synthetic Math.sin() random bars
      expect(Array.isArray(candles)).toBe(true);
      expect(candles.length).toBe(0);
    });

    it('should return authentic candles without synthetic padding in extended candles', async () => {
      // Generate 25 authentic quotes
      const mockQuotes = Array.from({ length: 25 }, (_, i) => ({
        date: new Date(Date.now() - (25 - i) * 86400 * 1000),
        open: 100 + i,
        high: 105 + i,
        low: 99 + i,
        close: 103 + i,
        volume: 1000 + i * 50,
      }));

      jest.spyOn((provider as any).yf, 'chart').mockResolvedValueOnce({
        quotes: mockQuotes,
      } as any);

      const extended = await provider.getExtendedHistoricalCandles('TCS.NS', 1);

      // Must return exactly 25 parsed candles, never synthetic padding
      expect(extended.length).toBe(25);
      expect(extended[0].close).toBe(103);
      expect(extended[24].close).toBe(127);
    });
  });

  describe('3. Fail-Closed Prediction Invariant on Invalid Quotes', () => {
    it('should strictly return fail-closed prediction from getFailClosedPrediction', () => {
      const pred = QuantPredictionService.prototype.getFailClosedPrediction.call(
        {
          marketProvider: {
            getUniverse: () => [
              { ticker: 'RELIANCE.NS', name: 'Reliance Industries Limited', sector: 'Energy' },
            ],
          },
        },
        'RELIANCE.NS',
        'Quote zero or invalid',
      );

      expect(pred).toBeDefined();
      expect(pred.decision).toBe('NO_TRADE');
      expect(pred.signalQuality).toBe('LOW');
      expect(pred.dataQuality).toBe('LOW');
      expect(pred.isStale).toBe(true);
      expect(pred.risk.positionSizeWeight).toBeNull();
      expect(pred.risk.rewardRiskRatio).toBeNull();
      expect(pred.evidence[0].description).toBe('Quote zero or invalid');
    });

    it('should route getSeedFallbackPrediction directly to getFailClosedPrediction', () => {
      const pred = QuantPredictionService.prototype.getSeedFallbackPrediction.call(
        {
          getFailClosedPrediction: QuantPredictionService.prototype.getFailClosedPrediction,
          marketProvider: {
            getUniverse: () => [],
          },
        },
        'TCS.NS',
      );

      expect(pred.decision).toBe('NO_TRADE');
      expect(pred.signalQuality).toBe('LOW');
      expect(pred.dataQuality).toBe('LOW');
      expect(pred.isStale).toBe(true);
    });
  });

  describe('4. Stock Service Provenance Attachment', () => {
    let stockService: StockService;

    beforeEach(async () => {
      const module: TestingModule = await Test.createTestingModule({
        providers: [
          StockService,
          { provide: DatabaseService, useValue: {} },
          {
            provide: YahooMarketDataProvider,
            useValue: {
              getMarketStatus: jest.fn().mockReturnValue({ status: 'OPEN', isTradable: true }),
              getUniverse: jest.fn().mockReturnValue([
                { ticker: 'TCS.NS', name: 'Tata Consultancy Services Limited', sector: 'Technology', exchange: 'NSE' },
                { ticker: 'INFY.NS', name: 'Infosys Limited', sector: 'Technology', exchange: 'NSE' },
              ]),
              getQuotes: jest.fn().mockResolvedValue([
                {
                  ticker: 'TCS.NS',
                  name: 'Tata Consultancy Services Limited',
                  price: 2465.00,
                  change: 115.00,
                  changePercent: 4.89,
                  dayHigh: 2480.00,
                  dayLow: 2360.00,
                  prevClose: 2350.00,
                  open: 2370.00,
                  volume: 12000000,
                  marketState: 'REGULAR',
                  exchange: 'NSE',
                  timestamp: '2026-10-18T10:00:00.000Z',
                  sourceTimestamp: '2026-10-18T10:00:00.000Z',
                  source: 'NSE_LIVE_SNAPSHOT',
                  freshness: 'LIVE',
                  isDegraded: false,
                },
              ]),
              getMarketIndices: jest.fn().mockResolvedValue([]),
            },
          },
          { provide: NewsService, useValue: {} },
          { provide: QuantPredictionService, useValue: {} },
        ],
      }).compile();

      stockService = module.get<StockService>(StockService);
    });

    it('should attach full provenance to market movers output', async () => {
      const movers = await stockService.getMarketMovers();

      expect(movers).toBeDefined();
      expect(movers.source).toBeDefined();
      expect(movers.freshness).toBeDefined();
      expect(movers.timestamp).toBeDefined();
      expect(typeof movers.isDegraded).toBe('boolean');
    });
  });
});
