import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { useAuth } from '@clerk/nextjs';
import { 
  fetcher, 
  liveMarketFetcher,
  fetchPrediction, 
  fetchTopRankedPredictions, 
  fetchHighRiskPredictions, 
  fetchMarketRegime, 
  fetchModelStatus, 
  fetchModelPerformance,
  StockPrediction,
  HorizonPrediction,
  Decision,
  MarketRegime,
  RiskAssessment,
  Evidence,
  FeatureContribution,
  CrossSectionalRanking,
  ModelStatusInfo,
  ModelPerformanceInfo,
  SignalQuality,
  DataQuality,
  HorizonPerformanceMetric,
  RegimePerformanceItem,
  BaselineComparisonItem
} from '../lib/api';

// ── Re-export Quant Engine Types ──────────────────────────────────────────
export type {
  StockPrediction,
  HorizonPrediction,
  Decision,
  MarketRegime,
  RiskAssessment,
  Evidence,
  FeatureContribution,
  CrossSectionalRanking,
  ModelStatusInfo,
  ModelPerformanceInfo,
  SignalQuality,
  DataQuality,
  HorizonPerformanceMetric,
  RegimePerformanceItem,
  BaselineComparisonItem
};

// ── Legacy & Market Types ──────────────────────────────────────────────────
export interface StockQuote {
  ticker: string;
  name: string;
  price: number;
  change: number;
  changePercent: number;
  dayHigh: number;
  dayLow: number;
  prevClose: number;
  open: number;
  volume: number;
  marketCap?: number;
  pe?: number;
  weekHigh52?: number;
  weekLow52?: number;
  marketState: string;
  exchange: string;
  timestamp: string;
  sourceTimestamp?: string | null;
  source: string;
  freshness: 'LIVE' | 'DELAYED' | 'STALE' | 'CLOSED' | 'OFFLINE_FALLBACK' | 'DATA_UNAVAILABLE';
  isDegraded?: boolean;
  degradationReason?: string;
}

export interface MarketIndex {
  name: string;
  symbol: string;
  value: number;
  change: number;
  changePercent: number;
  up: boolean;
  marketState: string;
  timestamp: string;
  sourceTimestamp?: string | null;
  source?: string;
  freshness?: 'LIVE' | 'DELAYED' | 'STALE' | 'CLOSED' | 'OFFLINE_FALLBACK' | 'DATA_UNAVAILABLE';
  isDegraded?: boolean;
  degradationReason?: string;
}

export interface MarketStatusInfo {
  status: 'PRE_OPEN' | 'OPEN' | 'CLOSED' | 'HOLIDAY';
  timestamp: string;
  timezone: string;
  exchange: string;
  source?: string;
  freshness?: 'LIVE' | 'DELAYED' | 'STALE' | 'CLOSED' | 'OFFLINE_FALLBACK' | 'DATA_UNAVAILABLE';
  isDegraded?: boolean;
}

export interface MoverItem {
  ticker: string;
  name: string;
  price: number;
  change: number;
  changePercent: number;
  volume: number;
  source?: string;
  timestamp?: string;
  sourceTimestamp?: string | null;
  freshness?: 'LIVE' | 'DELAYED' | 'STALE' | 'CLOSED' | 'OFFLINE_FALLBACK' | 'DATA_UNAVAILABLE';
  isDegraded?: boolean;
}

export interface MarketMovers {
  gainers: MoverItem[];
  losers: MoverItem[];
  mostActive: MoverItem[];
  timestamp: string;
  sourceTimestamp?: string | null;
  source?: string;
  freshness?: 'LIVE' | 'DELAYED' | 'STALE' | 'CLOSED' | 'OFFLINE_FALLBACK' | 'DATA_UNAVAILABLE';
  isDegraded?: boolean;
  degradationReason?: string;
}

export interface Candle {
  time: string | number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume?: number;
}

export interface MovementCatalyst {
  ticker: string;
  name: string;
  price: number;
  changePercent: number;
  direction: 'UP' | 'DOWN' | 'FLAT';
  volumeSurgeRatio: number;
  primaryDriver: string;
  catalystType: 'TECHNICAL_BREAKOUT' | 'EARNINGS_ANNOUNCEMENT' | 'SECTOR_RALLY' | 'VOLUME_SPIKE' | 'BROAD_MARKET' | 'PROFIT_BOOKING' | 'MOMENTUM_BREAKOUT' | 'ORDERBOOK_PIPELINE' | 'RANGE_ACCUMULATION';
  confidenceScore: number;
  keyFactors: string[];
  invalidationLevel: number;
  newsSentiment?: string;
}

export interface StockProfile {
  stock: {
    ticker: string;
    name: string;
    sector: string | null;
    exchange: string;
  };
  quote: StockQuote;
  chart: Candle[];
  technicals: {
    rsi: number;
    rsiStance: string;
    macd: {
      macd: number;
      signal: number;
      histogram: number;
      trend: string;
    };
    sma50: number;
    sma200: number;
    goldenCross: boolean;
    bollinger: {
      upper: number;
      middle: number;
      lower: number;
    };
  };
  catalyst: MovementCatalyst;
}

export interface TopPickItem {
  ticker: string;
  name: string;
  sector: string | null;
  price: number;
  change: number | null;
  changePercent: number | null;
  volume: number | null;
  recommendation: string;
  confidenceScore: number | null;
  confidence?: number | null;
  calibrated5dProb?: number | null;
  calibrated20dProb?: number | null;
  expectedReturn?: number | null;
  downsideProbability?: number | null;
  signalQuality?: SignalQuality;
  dataQuality?: DataQuality;
  reasoning: string;
  target: number;
  stopLoss: number;
  rewardRiskRatio: number | null;
}

export interface HighRiskStockItem {
  ticker: string;
  name: string;
  price: number;
  change: number | null;
  changePercent: number | null;
  beta: number | null;
  volatility?: number | null;
  calibratedAlphaProb?: number | null;
  rewardRiskRatio: number | null;
  targetPrice: number;
  stopLossPrice: number;
  targetUpsidePercent?: number | null;
  catalyst: string;
  volatilityRank: string;
}

export interface MarketNewsItem {
  id: string;
  title: string;
  source: string;
  url: string;
  publishedAt: string;
  timeAgo: string;
  category: 'Markets' | 'Corporate' | 'Results' | 'Macro';
  sentiment: 'POSITIVE' | 'NEUTRAL' | 'NEGATIVE';
  impact: 'HIGH' | 'MEDIUM' | 'LOW';
  affectedStock?: string;
  affectedStockName?: string;
  summary: string;
  whyItMatters: string;
  fullBody?: string;
}

export interface AlertItem {
  id: string;
  ticker: string;
  targetPrice: number;
  condition: 'ABOVE' | 'BELOW';
  createdAt: string;
  isActive: boolean;
}

// ── New Quant Engine Hooks ───────────────────────────────────────────────

export function usePrediction(ticker: string) {
  return useQuery({
    queryKey: ['quant-prediction', ticker],
    queryFn: async () => {
      try {
        return await fetchPrediction(ticker);
      } catch {
        return null;
      }
    },
    retry: 1,
    retryDelay: 1000,
    enabled: !!ticker,
    refetchInterval: 120000,
    staleTime: 60000,
  });
}

export function useTopRankedPredictions() {
  return useQuery({
    queryKey: ['quant-top-ranked'],
    queryFn: () => fetchTopRankedPredictions(),
    refetchInterval: 30000,
    refetchIntervalInBackground: false,
    staleTime: 15000,
  });
}

export function useHighRiskPredictions() {
  return useQuery({
    queryKey: ['quant-high-risk'],
    queryFn: () => fetchHighRiskPredictions(),
    refetchInterval: 30000,
    refetchIntervalInBackground: false,
    staleTime: 15000,
  });
}

export function useMarketRegime() {
  return useQuery({
    queryKey: ['quant-regime'],
    queryFn: () => fetchMarketRegime(),
    placeholderData: { regime: 'BULL' },
    refetchInterval: 120000,
    staleTime: 60000,
  });
}

export function useModelStatus() {
  return useQuery({
    queryKey: ['quant-model-status'],
    queryFn: () => fetchModelStatus(),
    refetchInterval: 300000,
    staleTime: 180000,
  });
}

export function useModelPerformance() {
  return useQuery({
    queryKey: ['quant-model-performance'],
    queryFn: () => fetchModelPerformance(),
    refetchInterval: 600000, // 10 minutes — backtest results are cached server-side for 6 hours
    staleTime: 300000,       // 5 minutes
    retry: 2,
    retryDelay: 5000,
  });
}

// ── Top Picks & High Risk with Unified Prediction Mapping ─────────────────

const FALLBACK_TOP_PICKS: TopPickItem[] = [];

const FALLBACK_HIGH_RISK: HighRiskStockItem[] = [];

const FALLBACK_INDICES: MarketIndex[] = [];

const FALLBACK_MOVERS: MarketMovers = {
  gainers: [],
  losers: [],
  mostActive: [],
  timestamp: new Date().toISOString(),
  sourceTimestamp: null,
  source: 'MARKET_DATA_SERVICE',
  freshness: 'DATA_UNAVAILABLE',
  isDegraded: true,
  degradationReason: 'Market mover feeds unavailable',
};

function generatePlaceholderCandles(_basePrice: number = 25800, _count: number = 30): Candle[] {
  return [];
}

async function enrichWithLiveQuotes<T extends { ticker: string; price: number; change?: number | null; changePercent?: number | null; volume?: number | null }>(items: T[]): Promise<T[]> {
  try {
    const movers = await liveMarketFetcher<MarketMovers>('/stock/movers');
    const allMovers = [...(movers?.gainers || []), ...(movers?.losers || []), ...(movers?.mostActive || [])];
    const quoteMap = new Map<string, { price: number; change: number; changePercent: number; volume: number }>();
    for (const m of allMovers) {
      if (m?.ticker) {
        quoteMap.set(m.ticker.toUpperCase(), m);
        const bare = m.ticker.replace(/\.(NS|BO)$/i, '').toUpperCase();
        quoteMap.set(bare, m);
      }
    }
    return items.map((item) => {
      const match = quoteMap.get(item.ticker.toUpperCase()) || quoteMap.get(item.ticker.replace(/\.(NS|BO)$/i, '').toUpperCase());
      if (match && match.price > 0) {
        return {
          ...item,
          price: match.price,
          change: match.change ?? item.change,
          changePercent: match.changePercent ?? item.changePercent,
          volume: match.volume ?? item.volume,
        };
      }
      return item;
    });
  } catch {
    return items;
  }
}

export function useTopPicks() {
  return useQuery<TopPickItem[]>({
    queryKey: ['top-picks'],
    queryFn: async (): Promise<TopPickItem[]> => {
      try {
        const preds = await fetchTopRankedPredictions();
        if (Array.isArray(preds) && preds.length > 0) {
          const mapped = preds.map((p) => {
            const pred5d = p.prediction?.['5d'] || null;
            const pred20d = p.prediction?.['20d'] || null;
            const authenticPrice = p.stock?.price || (p.risk?.targetPrice ? Math.round(p.risk.targetPrice * 100) / 100 : 0);
            return {
              ticker: p.stock.ticker,
              name: p.stock.name,
              sector: p.stock.sector,
              price: authenticPrice,
              change: p.stock.change ?? null,
              changePercent: pred5d?.expectedReturn ? Math.round(pred5d.expectedReturn * 10000) / 100 : (p.stock.changePercent ?? null),
              volume: null,
              recommendation: p.decision || 'HOLD',
              confidenceScore: pred5d?.calibratedProbability != null ? Math.round(pred5d.calibratedProbability * 100) : null,
              confidence: pred5d?.calibratedProbability != null ? Math.round(pred5d.calibratedProbability * 100) : null,
              calibrated5dProb: pred5d?.calibratedProbability != null ? Math.round(pred5d.calibratedProbability * 100) : null,
              calibrated20dProb: pred20d?.calibratedProbability != null ? Math.round(pred20d.calibratedProbability * 100) : null,
              expectedReturn: pred5d?.expectedReturn != null ? Math.round(pred5d.expectedReturn * 1000) / 10 : null,
              downsideProbability: p.risk?.downsideProbability ? Math.round(p.risk.downsideProbability * 100) : null,
              signalQuality: p.signalQuality || 'UNVERIFIED',
              dataQuality: p.dataQuality || 'UNVERIFIED',
              reasoning: p.evidence?.[0]?.description || 'Quantitative multi-factor confluence with calibrated directional probability.',
              target: p.risk?.targetPrice || 0,
              stopLoss: p.risk?.stopLossPrice || 0,
              rewardRiskRatio: p.risk?.rewardRiskRatio ? Math.round(p.risk.rewardRiskRatio * 10) / 10 : null,
            };
          });
          return await enrichWithLiveQuotes(mapped);
        }
      } catch (err) {
        console.warn('Live top picks stream re-synchronizing; returning empty set.', err);
      }
      return [];
    },
    refetchInterval: 10000,
    refetchIntervalInBackground: false,
    staleTime: 5000,
  });
}

export function useHighRiskStocks() {
  return useQuery<HighRiskStockItem[]>({
    queryKey: ['high-risk-high-reward'],
    queryFn: async (): Promise<HighRiskStockItem[]> => {
      try {
        const preds = await fetchHighRiskPredictions();
        if (Array.isArray(preds) && preds.length > 0) {
          const mapped = preds.map((p) => {
            const pred5d = p.prediction?.['5d'] || null;
            const authenticPrice = p.stock?.price || (p.risk?.targetPrice ? Math.round(p.risk.targetPrice * 100) / 100 : 0);
            const rawBeta = p.risk?.betaNifty ?? (p as any).features?.beta_nifty ?? null;
            const targetPrice = p.risk?.targetPrice || 0;
            const computedUpside =
              targetPrice > 0 && authenticPrice > 0 && targetPrice > authenticPrice
                ? Math.round(((targetPrice - authenticPrice) / authenticPrice) * 1000) / 10
                : pred5d?.expectedReturn != null
                  ? Math.round(pred5d.expectedReturn * 1000) / 10
                  : null;
            return {
              ticker: p.stock.ticker,
              name: p.stock.name,
              price: authenticPrice,
              change: p.stock.change ?? null,
              changePercent: pred5d?.expectedReturn ? Math.round(pred5d.expectedReturn * 10000) / 100 : (p.stock.changePercent ?? null),
              beta: typeof rawBeta === 'number' && Number.isFinite(rawBeta) ? Math.round(rawBeta * 100) / 100 : null,
              volatility: p.risk?.volatility || null,
              calibratedAlphaProb: pred5d?.calibratedProbability != null ? Math.round(pred5d.calibratedProbability * 100) : null,
              rewardRiskRatio: p.risk?.rewardRiskRatio ? Math.round(p.risk.rewardRiskRatio * 10) / 10 : null,
              targetPrice,
              stopLossPrice: p.risk?.stopLossPrice || 0,
              targetUpsidePercent: computedUpside,
              catalyst: p.evidence?.[0]?.description || 'High volatility expansion with directional momentum bias',
              volatilityRank: p.risk?.volatility && p.risk.volatility > 0.04 ? 'VERY HIGH' : 'HIGH',
            };
          });
          return await enrichWithLiveQuotes(mapped);
        }
      } catch (err) {
        console.warn('Live high-risk stream re-synchronizing; returning empty set.', err);
      }
      return [];
    },
    refetchInterval: 10000,
    refetchIntervalInBackground: false,
    staleTime: 5000,
  });
}

// ── Market Data Hooks ──────────────────────────────────────────────────

export function useMarketSummary() {
  return useQuery({
    queryKey: ['market-summary'],
    queryFn: async () => {
      try {
        const res = await liveMarketFetcher<MarketIndex[]>('/stock/market-summary');
        if (Array.isArray(res) && res.length > 0) return res;
      } catch {
        try {
          const res = await fetcher<MarketIndex[]>('/stock/market-summary');
          if (Array.isArray(res) && res.length > 0) return res;
        } catch (err) {
          console.warn('Live market summary re-synchronizing; returning empty indices.', err);
        }
      }
      return [];
    },
    refetchInterval: 10000,
    refetchIntervalInBackground: false,
    staleTime: 5000,
  });
}

export function useMarketStatus() {
  return useQuery({
    queryKey: ['market-status'],
    queryFn: async () => {
      try {
        return await liveMarketFetcher<MarketStatusInfo>('/stock/market-status');
      } catch {
        return await fetcher<MarketStatusInfo>('/stock/market-status');
      }
    },
    refetchInterval: 30000,
    refetchIntervalInBackground: false,
    staleTime: 15000,
  });
}

export function useMarketMovers() {
  return useQuery({
    queryKey: ['market-movers'],
    queryFn: async () => {
      try {
        const res = await liveMarketFetcher<MarketMovers>('/stock/movers');
        if (res && (res.gainers?.length > 0 || res.losers?.length > 0)) return res;
      } catch {
        try {
          const res = await fetcher<MarketMovers>('/stock/movers');
          if (res && (res.gainers?.length > 0 || res.losers?.length > 0)) return res;
        } catch (err) {
          console.warn('Live market movers re-synchronizing; returning empty movers.', err);
        }
      }
      return FALLBACK_MOVERS;
    },
    refetchInterval: 10000,
    refetchIntervalInBackground: false,
    staleTime: 5000,
  });
}

export function useStockQuote(ticker: string) {
  return useQuery({
    queryKey: ['stock-quote', ticker],
    queryFn: async () => {
      try {
        return await liveMarketFetcher<StockQuote>(`/stock/${encodeURIComponent(ticker)}/quote`);
      } catch {
        return await fetcher<StockQuote>(`/stock/${encodeURIComponent(ticker)}/quote`);
      }
    },
    enabled: !!ticker,
    refetchInterval: 10000,
    refetchIntervalInBackground: false,
    staleTime: 5000,
  });
}

export function useStockChart(ticker: string, range: string = '6mo') {
  return useQuery({
    queryKey: ['stock-chart', ticker, range],
    queryFn: async () => {
      try {
        return await liveMarketFetcher<Candle[]>(`/stock/${encodeURIComponent(ticker)}/chart?range=${range}`);
      } catch {
        return await fetcher<Candle[]>(`/stock/${encodeURIComponent(ticker)}/chart?range=${range}`);
      }
    },
    enabled: !!ticker,
    refetchInterval: range === '5m' || range === '1d' || range === '1w' ? 10000 : 60000,
    refetchIntervalInBackground: false,
    staleTime: range === '5m' || range === '1d' || range === '1w' ? 5000 : 30000,
  });
}

const SEED_PROFILES: Record<string, StockProfile> = {};

export const FALLBACK_ALL_STOCKS: {
  ticker: string;
  name: string;
  sector: string;
  exchange: string;
  marketCapTier: string;
  rank: number;
  industry: string;
}[] = [
  { rank: 1, ticker: 'RELIANCE.NS', name: 'Reliance Industries Limited', sector: 'Energy', industry: 'Oil & Gas', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 2, ticker: 'TCS.NS', name: 'Tata Consultancy Services Limited', sector: 'Technology', industry: 'IT Services', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 3, ticker: 'HDFCBANK.NS', name: 'HDFC Bank Limited', sector: 'Finance', industry: 'Private Bank', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 4, ticker: 'BHARTIARTL.NS', name: 'Bharti Airtel Limited', sector: 'Telecom', industry: 'Telecommunications', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 5, ticker: 'ICICIBANK.NS', name: 'ICICI Bank Limited', sector: 'Finance', industry: 'Private Bank', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 6, ticker: 'INFY.NS', name: 'Infosys Limited', sector: 'Technology', industry: 'IT Services', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 7, ticker: 'SBIN.NS', name: 'State Bank of India', sector: 'Finance', industry: 'Public Bank', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 8, ticker: 'HINDUNILVR.NS', name: 'Hindustan Unilever Limited', sector: 'Consumer', industry: 'FMCG', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 9, ticker: 'ITC.NS', name: 'ITC Limited', sector: 'Consumer', industry: 'Diversified FMCG', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 10, ticker: 'LT.NS', name: 'Larsen & Toubro Limited', sector: 'Capital Goods', industry: 'Engineering & Construction', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 11, ticker: 'BAJFINANCE.NS', name: 'Bajaj Finance Limited', sector: 'Finance', industry: 'NBFC', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 12, ticker: 'TATAMOTORS.NS', name: 'Tata Motors Limited', sector: 'Automobile', industry: 'Commercial & Passenger Vehicles', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 13, ticker: 'KOTAKBANK.NS', name: 'Kotak Mahindra Bank Limited', sector: 'Finance', industry: 'Private Bank', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 14, ticker: 'AXISBANK.NS', name: 'Axis Bank Limited', sector: 'Finance', industry: 'Private Bank', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 15, ticker: 'SUNPHARMA.NS', name: 'Sun Pharmaceutical Industries Limited', sector: 'Healthcare', industry: 'Pharmaceuticals', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 16, ticker: 'TITAN.NS', name: 'Titan Company Limited', sector: 'Consumer', industry: 'Gems & Jewellery', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 17, ticker: 'MARUTI.NS', name: 'Maruti Suzuki India Limited', sector: 'Automobile', industry: 'Passenger Cars', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 18, ticker: 'ADANIENT.NS', name: 'Adani Enterprises Limited', sector: 'Metals & Mining', industry: 'Trading & Infrastructure', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 19, ticker: 'ULTRACEMCO.NS', name: 'UltraTech Cement Limited', sector: 'Materials', industry: 'Cement', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 20, ticker: 'WIPRO.NS', name: 'Wipro Limited', sector: 'Technology', industry: 'IT Services', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 21, ticker: 'NTPC.NS', name: 'NTPC Limited', sector: 'Utilities', industry: 'Power Generation', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 22, ticker: 'POWERGRID.NS', name: 'Power Grid Corporation of India Limited', sector: 'Utilities', industry: 'Power Transmission', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 23, ticker: 'HCLTECH.NS', name: 'HCL Technologies Limited', sector: 'Technology', industry: 'IT Services', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 24, ticker: 'BAJAJFINSV.NS', name: 'Bajaj Finserv Limited', sector: 'Finance', industry: 'Financial Services', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 25, ticker: 'ONGC.NS', name: 'Oil and Natural Gas Corporation Limited', sector: 'Energy', industry: 'Oil & Gas Exploration', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 26, ticker: 'NESTLEIND.NS', name: 'Nestle India Limited', sector: 'Consumer', industry: 'Packaged Food', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 27, ticker: 'TATASTEEL.NS', name: 'Tata Steel Limited', sector: 'Metals & Mining', industry: 'Steel', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 28, ticker: 'COALINDIA.NS', name: 'Coal India Limited', sector: 'Metals & Mining', industry: 'Mining', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 29, ticker: 'M&M.NS', name: 'Mahindra & Mahindra Limited', sector: 'Automobile', industry: 'Automobiles & Farm Equipment', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
  { rank: 30, ticker: 'ASIANPAINT.NS', name: 'Asian Paints Limited', sector: 'Materials', industry: 'Paints & Coatings', exchange: 'NSE', marketCapTier: 'LARGE_CAP' },
];

export function getOrGenerateFallbackProfile(ticker: string): StockProfile {
  const upper = ticker.toUpperCase();
  const clean = upper.replace('.NS', '').replace('.BO', '');
  const matched = FALLBACK_ALL_STOCKS.find((s) => s.ticker === upper);
  const name = matched ? matched.name : `${clean} Limited`;
  const sector = matched ? matched.sector : 'Diversified';

  return {
    stock: {
      ticker: upper,
      name,
      sector,
      exchange: upper.endsWith('.BO') ? 'BSE' : 'NSE',
    },
    quote: {
      ticker: upper,
      name,
      price: 0,
      change: 0,
      changePercent: 0,
      dayHigh: 0,
      dayLow: 0,
      prevClose: 0,
      open: 0,
      volume: 0,
      marketState: 'CLOSED',
      exchange: upper.endsWith('.BO') ? 'BSE' : 'NSE',
      timestamp: new Date().toISOString(),
      sourceTimestamp: null,
      source: 'OFFLINE_HARDCODED_BASELINE',
      freshness: 'DATA_UNAVAILABLE',
      isDegraded: true,
      degradationReason: 'Market profile unavailable',
    },
    chart: [],
    technicals: null as any,
    catalyst: null as any,
  };
}

export function useStockProfile(ticker: string) {
  return useQuery({
    queryKey: ['stock-profile', ticker],
    queryFn: async () => {
      try {
        return await fetcher<StockProfile>(`/stock/${encodeURIComponent(ticker)}/profile`);
      } catch (err) {
        const base = getOrGenerateFallbackProfile(ticker);
        try {
          const liveQuote = await liveMarketFetcher<StockQuote>(`/stock/${encodeURIComponent(ticker)}/quote`);
          if (liveQuote && liveQuote.price > 0) {
            return {
              ...base,
              quote: {
                ...base.quote,
                ...liveQuote,
              },
            };
          }
        } catch {}
        return base;
      }
    },
    enabled: !!ticker,
    refetchInterval: 30000,
    refetchIntervalInBackground: false,
    staleTime: 15000,
  });
}

export function useMovementCatalyst(ticker: string) {
  return useQuery({
    queryKey: ['movement-catalyst', ticker],
    queryFn: () => fetcher<MovementCatalyst>(`/stock/${encodeURIComponent(ticker)}/catalyst`),
    enabled: !!ticker,
    refetchInterval: 3000,
    staleTime: 1500,
  });
}

export function useStockSearch(query: string) {
  return useQuery({
    queryKey: ['stock-search', query],
    queryFn: () => fetcher<{ ticker: string; name: string; sector: string | null; exchange: string }[]>(`/stock/search?q=${encodeURIComponent(query)}`),
    enabled: !!query && query.length >= 1,
    staleTime: 60000,
  });
}

export function useAllStocks() {
  return useQuery({
    queryKey: ['all-stocks'],
    queryFn: async () => {
      try {
        const res = await fetcher<{ ticker: string; name: string; sector: string | null; exchange: string; marketCapTier?: string; rank?: number; industry?: string }[]>('/stock/all');
        if (Array.isArray(res) && res.length > 0) return res;
      } catch (err) {
        console.warn('Universe syncing; using curated baseline stock universe.', err);
      }
      return FALLBACK_ALL_STOCKS;
    },
    placeholderData: FALLBACK_ALL_STOCKS,
    staleTime: 300000,
  });
}

// ── News Hooks & High-Fidelity Market Wire Feed ─────────────────────────

export const FALLBACK_MARKET_NEWS: MarketNewsItem[] = [];

export function filterFallbackNews(_category?: string, _query?: string): MarketNewsItem[] {
  return [];
}

export function useMarketNews(category?: string, query?: string) {
  return useQuery({
    queryKey: ['market-news', category, query],
    queryFn: async () => {
      try {
        const params = new URLSearchParams();
        if (category && category !== 'ALL') params.set('category', category);
        if (query) params.set('q', query);
        const qs = params.toString();
        const data = await fetcher<MarketNewsItem[]>(`/news${qs ? `?${qs}` : ''}`);
        if (Array.isArray(data) && data.length > 0) return data;
      } catch (err) {
        console.warn('Live news wire syncing; returning empty set.', err);
      }
      return [];
    },
    refetchInterval: 300000,
    staleTime: 60000,
  });
}

export function useStockNews(ticker: string) {
  return useQuery({
    queryKey: ['stock-news', ticker],
    queryFn: async () => {
      try {
        const data = await fetcher<MarketNewsItem[]>(`/news/${encodeURIComponent(ticker)}`);
        if (Array.isArray(data) && data.length > 0) return data;
      } catch (err) {
        console.warn(`Stock news syncing for ${ticker}; returning empty set.`, err);
      }
      return [];
    },
    enabled: !!ticker,
    refetchInterval: 300000,
    staleTime: 60000,
  });
}

// ── Watchlist Hooks ───────────────────────────────────────────────────

export function useWatchlist() {
  const { isLoaded, isSignedIn, getToken } = useAuth();
  return useQuery({
    queryKey: ['watchlist', isSignedIn],
    queryFn: async () => {
      const token = await getToken();
      return fetcher<StockQuote[]>('/watchlist', {
        headers: token ? { Authorization: `Bearer ${token}` } : undefined,
      });
    },
    enabled: !!isLoaded && !!isSignedIn,
    refetchInterval: 10000,
    refetchIntervalInBackground: false,
    staleTime: 5000,
  });
}

export function useAddToWatchlist() {
  const qc = useQueryClient();
  const { getToken } = useAuth();
  return useMutation({
    mutationFn: async (ticker: string) => {
      const token = await getToken();
      return fetcher('/watchlist/add', {
        method: 'POST',
        headers: token ? { Authorization: `Bearer ${token}` } : undefined,
        body: JSON.stringify({ ticker }),
      });
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['watchlist'] });
    },
  });
}

export function useRemoveFromWatchlist() {
  const qc = useQueryClient();
  const { getToken } = useAuth();
  return useMutation({
    mutationFn: async (ticker: string) => {
      const token = await getToken();
      return fetcher(`/watchlist/${ticker}`, {
        method: 'DELETE',
        headers: token ? { Authorization: `Bearer ${token}` } : undefined,
      });
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['watchlist'] });
    },
  });
}

// ── Alerts Hooks ──────────────────────────────────────────────────────

export function useAlerts() {
  const { isLoaded, isSignedIn, getToken } = useAuth();
  return useQuery({
    queryKey: ['alerts', isSignedIn],
    queryFn: async () => {
      const token = await getToken();
      return fetcher<AlertItem[]>('/alerts', {
        headers: token ? { Authorization: `Bearer ${token}` } : undefined,
      });
    },
    enabled: !!isLoaded && !!isSignedIn,
    refetchInterval: 45000,
    staleTime: 20000,
  });
}

export function useCreateAlert() {
  const qc = useQueryClient();
  const { getToken } = useAuth();
  return useMutation({
    mutationFn: async (payload: { ticker: string; targetPrice: number; condition: 'ABOVE' | 'BELOW' }) => {
      const token = await getToken();
      return fetcher('/alerts', {
        method: 'POST',
        headers: token ? { Authorization: `Bearer ${token}` } : undefined,
        body: JSON.stringify(payload),
      });
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['alerts'] });
    },
  });
}

export function useDeleteAlert() {
  const qc = useQueryClient();
  const { getToken } = useAuth();
  return useMutation({
    mutationFn: async (id: string) => {
      const token = await getToken();
      return fetcher(`/alerts/${id}`, {
        method: 'DELETE',
        headers: token ? { Authorization: `Bearer ${token}` } : undefined,
      });
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['alerts'] });
    },
  });
}

// ── Portfolio Types & Hooks ───────────────────────────────────────────

export interface PortfolioPosition {
  id: string;
  portfolioId: string;
  stockId: string;
  quantity: number;
  averagePrice: number;
  currentPrice: number;
  dayChange: number;
  dayChangePercent: number;
  investedValue: number;
  currentValue: number;
  todayPnL: number;
  overallPnL: number;
  overallPnLPercent: number;
  stopLossPrice?: number | null;
  targetPrice?: number | null;
  stock: {
    id: string;
    ticker: string;
    name: string;
    sector: string | null;
    exchange: string;
  };
}

export interface PortfolioData {
  id: string;
  userId: string;
  availableCash: number;
  positions: PortfolioPosition[];
  totalInvested: number;
  totalCurrentValue: number;
  totalPortfolioValue: number;
  totalTodayPnL: number;
  totalTodayPnLPercent: number;
  totalOverallPnL: number;
  totalOverallPnLPercent: number;
}

export interface PortfolioExitSignal {
  ticker: string;
  name: string;
  quantityHeld: number;
  currentPrice: number;
  investedValue: number;
  currentValue: number;
  pnl: number;
  pnlPercent: number;
  decision: Decision;
  exitProbability: number;
  downsideProbability: number;
  stopLossPrice: number;
  targetPrice: number;
  rewardRiskRatio: number;
  signalQuality: SignalQuality;
  primaryReason: string;
  financialReasoning?: string;
  newsImpact?: string;
  gmpAnalysis?: string;
  urgency: 'HIGH' | 'MEDIUM' | 'LOW';
  recommendedAction: 'STRONG_SELL' | 'SELL' | 'TAKE_PROFIT' | 'REDUCE' | 'STOP_LOSS' | 'HOLD';
  invalidationLevel?: number;
  compositeRiskScore?: number;
  riskState?: string;
  portfolioWeightPercent?: number;
}

export function usePortfolio(userId?: string) {
  const { isLoaded, isSignedIn, getToken } = useAuth();
  return useQuery({
    queryKey: ['portfolio', userId, isSignedIn],
    queryFn: async () => {
      const token = await getToken();
      return fetcher<PortfolioData>('/portfolio', {
        headers: {
          ...(userId ? { 'x-user-id': userId } : {}),
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
      });
    },
    enabled: !!isLoaded && !!isSignedIn,
    refetchInterval: 10000,
    refetchIntervalInBackground: false,
    staleTime: 5000,
  });
}

export function usePortfolioSellSignals(userId?: string) {
  const { isLoaded, isSignedIn, getToken } = useAuth();
  return useQuery({
    queryKey: ['portfolio-sell-signals', userId, isSignedIn],
    queryFn: async () => {
      const token = await getToken();
      const raw = await fetcher<any[]>('/portfolio/sell-signals', {
        headers: {
          ...(userId ? { 'x-user-id': userId } : {}),
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
      });
      if (Array.isArray(raw)) {
        return raw.map((item) => {
          const rawDownside = typeof item.downsideProbability === 'number' 
            ? (item.downsideProbability > 1 ? item.downsideProbability / 100 : item.downsideProbability)
            : 0.68;
          const exitProb = item.exitProbability ?? Math.round(rawDownside * 100);
          
          const rawAction = item.recommendedAction || item.recommendation || item.decision;
          const recommendedAction: 'STRONG_SELL' | 'SELL' | 'TAKE_PROFIT' | 'REDUCE' | 'STOP_LOSS' | 'HOLD' =
            rawAction === 'STRONG_SELL' ? 'STRONG_SELL'
            : rawAction === 'SELL' ? 'SELL'
            : rawAction === 'STOP_LOSS' ? 'STOP_LOSS'
            : rawAction === 'TAKE_PROFIT' ? 'TAKE_PROFIT'
            : rawAction === 'REDUCE' ? 'REDUCE'
            : (rawDownside >= 0.75 ? 'STRONG_SELL' : rawDownside >= 0.60 ? 'SELL' : 'REDUCE');

          const decision: Decision = recommendedAction === 'STRONG_SELL' ? 'STRONG_SELL' : recommendedAction === 'SELL' ? 'SELL' : 'REDUCE';

          return {
            ticker: item.ticker,
            name: item.name || item.ticker,
            quantityHeld: item.quantityHeld ?? item.quantity ?? 0,
            currentPrice: item.currentPrice || 0,
            investedValue: item.investedValue || 0,
            currentValue: item.currentValue || 0,
            pnl: item.pnl ?? (item.currentValue ? item.currentValue - item.investedValue : 0),
            pnlPercent: item.pnlPercent ?? (item.unrealizedPnLPercent || 0),
            decision,
            exitProbability: exitProb,
            downsideProbability: Math.round(rawDownside * 100),
            stopLossPrice: item.stopLossPrice || (item.currentPrice ? item.currentPrice * 0.95 : 0),
            targetPrice: item.targetExitPrice || item.targetPrice || (item.currentPrice ? item.currentPrice * 1.08 : 0),
            rewardRiskRatio: item.rewardRiskRatio || 1.5,
            signalQuality: (item.signalQuality || 'HIGH') as SignalQuality,
            primaryReason: item.financialReasoning || item.primaryReason || 'Quantitative trailing stop and momentum exhaustion condition reached.',
            financialReasoning: item.financialReasoning,
            newsImpact: item.newsImpact,
            gmpAnalysis: item.gmpAnalysis,
            urgency: (item.urgency || (rawDownside > 0.7 ? 'HIGH' : 'MEDIUM')) as 'HIGH' | 'MEDIUM' | 'LOW',
            recommendedAction,
            invalidationLevel: item.invalidationLevel,
            compositeRiskScore: item.compositeRiskScore,
            riskState: item.riskState,
            portfolioWeightPercent: item.portfolioWeightPercent,
          } as PortfolioExitSignal;
        });
      }
      return [] as PortfolioExitSignal[];
    },
    refetchInterval: 10000,
    refetchIntervalInBackground: false,
    staleTime: 5000,
  });
}

export interface TradeItem {
  id: string;
  ticker: string;
  name: string;
  type: 'BUY' | 'SELL';
  orderType: 'MARKET' | 'LIMIT';
  quantity: number;
  price: number;
  totalValue: number;
  timestamp: string;
  executedPrice?: number;
  currentPrice?: number;
  deltaPercentSinceTrade?: number;
  deltaSinceTrade?: number;
  sector?: string;
}

export function useAllTrades(userId?: string, ticker?: string, type?: 'BUY' | 'SELL') {
  const { isLoaded, isSignedIn, getToken } = useAuth();
  return useQuery({
    queryKey: ['portfolio-trades', userId, ticker, type, isSignedIn],
    queryFn: async () => {
      const token = await getToken();
      const params = new URLSearchParams();
      if (ticker) params.set('ticker', ticker);
      if (type) params.set('type', type);
      const qs = params.toString();
      return fetcher<TradeItem[]>(`/portfolio/trades${qs ? `?${qs}` : ''}`, {
        headers: {
          ...(userId ? { 'x-user-id': userId } : {}),
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
      });
    },
    enabled: !!isLoaded && !!isSignedIn,
    refetchInterval: 10000,
    refetchIntervalInBackground: false,
    staleTime: 5000,
  });
}

export const useTradeHistory = useAllTrades;

export function useExecuteTrade() {
  const queryClient = useQueryClient();
  const { getToken } = useAuth();
  return useMutation({
    mutationFn: async (tradeData: {
      ticker: string;
      type: 'BUY' | 'SELL';
      quantity: number;
      orderType?: 'MARKET' | 'LIMIT';
      limitPrice?: number;
      idempotencyKey?: string;
      userId?: string;
    }) => {
      const token = await getToken();
      const idempotencyKey =
        tradeData.idempotencyKey ||
        (typeof crypto !== 'undefined' && crypto.randomUUID
          ? crypto.randomUUID()
          : `trade_${Date.now()}_${Math.random().toString(36).substring(2, 9)}`);
      return fetcher('/portfolio/trade', {
        method: 'POST',
        headers: {
          ...(tradeData.userId ? { 'x-user-id': tradeData.userId } : {}),
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: JSON.stringify({
          ticker: tradeData.ticker,
          type: tradeData.type,
          quantity: tradeData.quantity,
          orderType: tradeData.orderType || 'MARKET',
          limitPrice: tradeData.limitPrice,
          idempotencyKey,
        }),
      });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['portfolio'] });
      queryClient.invalidateQueries({ queryKey: ['portfolio-trades'] });
      queryClient.invalidateQueries({ queryKey: ['portfolio-sell-signals'] });
    },
  });
}

export function useResetPortfolio() {
  const queryClient = useQueryClient();
  const { getToken } = useAuth();
  return useMutation({
    mutationFn: async (userId?: string) => {
      const token = await getToken();
      return fetcher('/portfolio/reset', {
        method: 'POST',
        headers: {
          ...(userId ? { 'x-user-id': userId } : {}),
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
      });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['portfolio'] });
      queryClient.invalidateQueries({ queryKey: ['portfolio-trades'] });
      queryClient.invalidateQueries({ queryKey: ['portfolio-sell-signals'] });
    },
  });
}
