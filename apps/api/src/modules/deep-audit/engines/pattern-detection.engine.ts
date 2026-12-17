import {
  bullishengulfingpattern,
  bearishengulfingpattern,
  doji,
  bullishhammerstick,
  shootingstar,
  morningstar,
  eveningstar,
  bullishharami,
  bearishharami,
} from 'technicalindicators';
import { PatternAnalysis } from '../deep-audit.types';

type Candle = { time: number | string; open: number; high: number; low: number; close: number; volume: number };

export class PatternDetectionEngine {
  analyze(candles: Candle[]): PatternAnalysis {
    if (candles.length < 30) {
      throw new Error('Not enough candles for pattern detection. Need at least 30.');
    }

    const closes = candles.map(c => c.close);
    const sma20 = this.calculateSMA(closes, Math.min(20, closes.length));
    const sma50 = this.calculateSMA(closes, Math.min(50, closes.length));
    const sma200 = closes.length >= 200 ? this.calculateSMA(closes, 200) : sma50;

    const currentPrice = closes[closes.length - 1];
    const currSma20 = sma20[sma20.length - 1];
    const currSma50 = sma50[sma50.length - 1];
    const currSma200 = sma200[sma200.length - 1];

    let trend = 'SIDEWAYS';
    if (currentPrice > currSma20 && currSma20 > currSma50 && currSma50 > currSma200) {
      trend = 'STRONG_UPTREND';
    } else if (currentPrice > currSma50 && currSma50 > currSma200) {
      trend = 'UPTREND';
    } else if (currentPrice < currSma20 && currSma20 < currSma50 && currSma50 < currSma200) {
      trend = 'STRONG_DOWNTREND';
    } else if (currentPrice < currSma50 && currSma50 < currSma200) {
      trend = 'DOWNTREND';
    }

    const trendStrength = this.calculateKaufmanER(closes, 20);

    let maAlignment = 'MIXED';
    if (currSma20 > currSma50 && currSma50 > currSma200) maAlignment = 'BULLISH';
    else if (currSma20 < currSma50 && currSma50 < currSma200) maAlignment = 'BEARISH';

    const { goldenCross, deathCross } = this.checkCrosses(sma50, sma200);

    const { support, resistance } = this.findSupportResistance(candles);
    const topSupport = support.filter(l => l < currentPrice).sort((a, b) => b - a).slice(0, 3);
    const topResistance = resistance.filter(l => l > currentPrice).sort((a, b) => a - b).slice(0, 3);

    const patterns = this.detectPatterns(candles);
    const rsiDivergence = this.checkRSIDivergence(candles);

    return {
      trend: trend as any,
      trendStrength,
      supportLevels: topSupport,
      resistanceLevels: topResistance,
      candlestickPatterns: patterns,
      movingAverageAlignment: maAlignment as any,
      goldenCross,
      deathCross,
      rsiDivergence: rsiDivergence as any,
    };
  }

  private calculateSMA(data: number[], period: number): number[] {
    const result: number[] = new Array(data.length).fill(0);
    let sum = 0;
    for (let i = 0; i < data.length; i++) {
      sum += data[i];
      if (i >= period) sum -= data[i - period];
      if (i >= period - 1) result[i] = sum / period;
    }
    return result;
  }

  private calculateKaufmanER(closes: number[], period: number): number {
    if (closes.length <= period) return 0;
    const n = closes.length - 1;
    const change = Math.abs(closes[n] - closes[n - period]);
    let volatility = 0;
    for (let i = n - period + 1; i <= n; i++) {
      volatility += Math.abs(closes[i] - closes[i - 1]);
    }
    return volatility === 0 ? 0 : (change / volatility) * 100;
  }

  private checkCrosses(sma50: number[], sma200: number[]) {
    let goldenCross = false;
    let deathCross = false;
    const lookback = Math.min(30, sma50.length);
    const n = sma50.length - 1;
    for (let i = n - lookback + 1; i <= n; i++) {
      if (sma50[i - 1] <= sma200[i - 1] && sma50[i] > sma200[i]) goldenCross = true;
      if (sma50[i - 1] >= sma200[i - 1] && sma50[i] < sma200[i]) deathCross = true;
    }
    return { goldenCross, deathCross };
  }

  private findSupportResistance(candles: Candle[]) {
    const lookback = Math.min(120, candles.length);
    const recent = candles.slice(-lookback);
    const minLevels: number[] = [];
    const maxLevels: number[] = [];

    for (let i = 10; i < recent.length - 10; i++) {
      let isMin = true;
      let isMax = true;
      const pivotLow = recent[i].low;
      const pivotHigh = recent[i].high;
      
      for (let j = i - 10; j <= i + 10; j++) {
        if (i === j) continue;
        if (recent[j].low < pivotLow) isMin = false;
        if (recent[j].high > pivotHigh) isMax = false;
      }
      if (isMin) minLevels.push(pivotLow);
      if (isMax) maxLevels.push(pivotHigh);
    }

    return {
      support: this.clusterLevels(minLevels),
      resistance: this.clusterLevels(maxLevels)
    };
  }

  private clusterLevels(levels: number[]): number[] {
    const clustered: number[] = [];
    levels.sort((a, b) => a - b);
    let i = 0;
    while (i < levels.length) {
      let sum = levels[i];
      let count = 1;
      let j = i + 1;
      while (j < levels.length && (levels[j] - levels[i]) / levels[i] <= 0.015) {
        sum += levels[j];
        count++;
        j++;
      }
      clustered.push(sum / count);
      i = j;
    }
    return clustered;
  }

  private detectPatterns(candles: Candle[]) {
    const patterns: any[] = [];
    const lookback = Math.min(60, candles.length);
    const recent = candles.slice(-lookback);

    const input = {
      open: recent.map(c => c.open),
      high: recent.map(c => c.high),
      low: recent.map(c => c.low),
      close: recent.map(c => c.close),
    };

    const runPattern = (detector: any, name: string, type: string, reliability: string) => {
      try {
        const result = detector(input);
        const startIdx = Math.max(0, result.length - 30);
        for (let i = startIdx; i < result.length; i++) {
          if (result[i]) {
            patterns.push({
              name,
              type,
              date: new Date(recent[recent.length - result.length + i].time).toISOString(),
              reliability
            });
          }
        }
      } catch (e) {}
    };

    runPattern(bullishengulfingpattern, 'Bullish Engulfing', 'BULLISH', 'HIGH');
    runPattern(bearishengulfingpattern, 'Bearish Engulfing', 'BEARISH', 'HIGH');
    runPattern(doji, 'Doji', 'NEUTRAL', 'LOW');
    runPattern(bullishhammerstick, 'Hammer', 'BULLISH', 'MEDIUM');
    runPattern(shootingstar, 'Shooting Star', 'BEARISH', 'MEDIUM');
    runPattern(morningstar, 'Morning Star', 'BULLISH', 'HIGH');
    runPattern(eveningstar, 'Evening Star', 'BEARISH', 'HIGH');
    runPattern(bullishharami, 'Bullish Harami', 'BULLISH', 'LOW');
    runPattern(bearishharami, 'Bearish Harami', 'BEARISH', 'LOW');

    this.appendStructuralAndExtendedPatterns(candles, patterns);
    return patterns;
  }

  private appendStructuralAndExtendedPatterns(candles: Candle[], patterns: any[]) {
    if (candles.length < 35) return;
    const recent = candles.slice(-90);
    const n = recent.length;
    const lastIdx = n - 1;
    const lastDate = new Date(recent[lastIdx].time).toISOString();

    const trs: number[] = [];
    for (let i = Math.max(1, n - 14); i < n; i++) {
      trs.push(
        Math.max(
          recent[i].high - recent[i].low,
          Math.abs(recent[i].high - recent[i - 1].close),
          Math.abs(recent[i].low - recent[i - 1].close),
        ),
      );
    }
    const atr = Math.max(trs.reduce((a, b) => a + b, 0) / Math.max(1, trs.length), recent[lastIdx].close * 0.001);

    const pushOnce = (name: string, type: 'BULLISH' | 'BEARISH' | 'NEUTRAL', reliability: 'HIGH' | 'MEDIUM' | 'LOW') => {
      if (!patterns.some((p) => p.name === name)) {
        patterns.push({ name, type, date: lastDate, reliability });
      }
    };

    // Extended trailing candlestick checks (trailing 3 bars)
    for (let t = Math.max(2, n - 5); t < n; t++) {
      const b = recent[t];
      const b1 = recent[t - 1];
      const b2 = recent[t - 2];
      const rng = Math.max(b.high - b.low, 1e-6);
      const body = Math.abs(b.close - b.open);
      if (body >= 0.78 * rng && rng >= 0.7 * atr) {
        pushOnce(b.close > b.open ? 'Bullish Marubozu' : 'Bearish Marubozu', b.close > b.open ? 'BULLISH' : 'BEARISH', 'HIGH');
      }
      if (b.high <= b1.high && b.low >= b1.low) {
        pushOnce('Inside Bar Coil', 'NEUTRAL', 'MEDIUM');
      }
      if (Math.abs(b.low - b1.low) <= 0.25 * atr && b1.close < b1.open && b.close > b.open) {
        pushOnce('Tweezer Bottom', 'BULLISH', 'MEDIUM');
      } else if (Math.abs(b.high - b1.high) <= 0.25 * atr && b1.close > b1.open && b.close < b.open) {
        pushOnce('Tweezer Top', 'BEARISH', 'MEDIUM');
      }
      const mid1 = 0.5 * (b1.open + b1.close);
      if (b1.close < b1.open && b.close > b.open && b.open <= b1.low && b.close > mid1 && b.close < b1.open) {
        pushOnce('Piercing Line', 'BULLISH', 'MEDIUM');
      } else if (b1.close > b1.open && b.close < b.open && b.open >= b1.high && b.close < mid1 && b.close > b1.open) {
        pushOnce('Dark Cloud Cover', 'BEARISH', 'MEDIUM');
      }
      if (b2.close > b2.open && b1.close > b1.open && b.close > b.open && b.close > b1.close && b1.close > b2.close) {
        pushOnce('Three White Soldiers', 'BULLISH', 'HIGH');
      } else if (b2.close < b2.open && b1.close < b1.open && b.close < b.open && b.close < b1.close && b1.close < b2.close) {
        pushOnce('Three Black Crows', 'BEARISH', 'HIGH');
      }
    }

    // Confirmed causal pivots (right confirmation = 2 bars before lastIdx)
    const pivHi: number[] = [];
    const pivLo: number[] = [];
    for (let p = 3; p <= lastIdx - 2; p++) {
      if (recent[p].high > recent[p - 1].high && recent[p].high > recent[p - 2].high && recent[p].high > recent[p - 3].high && recent[p].high >= recent[p + 1].high && recent[p].high >= recent[p + 2].high) {
        pivHi.push(p);
      }
      if (recent[p].low < recent[p - 1].low && recent[p].low < recent[p - 2].low && recent[p].low < recent[p - 3].low && recent[p].low <= recent[p + 1].low && recent[p].low <= recent[p + 2].low) {
        pivLo.push(p);
      }
    }

    const curClose = recent[lastIdx].close;
    if (pivLo.length >= 2) {
      const [p1, p2] = pivLo.slice(-2);
      if (p2 - p1 >= 4 && Math.abs(recent[p2].low - recent[p1].low) <= 0.9 * atr) {
        const neck = Math.max(...recent.slice(p1, p2 + 1).map((c) => c.high));
        if (neck - Math.min(recent[p1].low, recent[p2].low) >= 1.2 * atr && (curClose > neck || lastIdx - p2 <= 10)) {
          pushOnce('Double Bottom (W)', 'BULLISH', curClose > neck ? 'HIGH' : 'MEDIUM');
        }
      }
    }
    if (pivHi.length >= 2) {
      const [p1, p2] = pivHi.slice(-2);
      if (p2 - p1 >= 4 && Math.abs(recent[p2].high - recent[p1].high) <= 0.9 * atr) {
        const neck = Math.min(...recent.slice(p1, p2 + 1).map((c) => c.low));
        if (Math.max(recent[p1].high, recent[p2].high) - neck >= 1.2 * atr && (curClose < neck || lastIdx - p2 <= 10)) {
          pushOnce('Double Top (M)', 'BEARISH', curClose < neck ? 'HIGH' : 'MEDIUM');
        }
      }
    }

    if (pivHi.length >= 3) {
      const [ls, hd, rs] = pivHi.slice(-3);
      if (recent[hd].high > recent[ls].high + 0.4 * atr && recent[hd].high > recent[rs].high + 0.4 * atr && Math.abs(recent[ls].high - recent[rs].high) <= 1.2 * atr) {
        pushOnce('Head & Shoulders', 'BEARISH', 'HIGH');
      }
    }
    if (pivLo.length >= 3) {
      const [ls, hd, rs] = pivLo.slice(-3);
      if (recent[hd].low < recent[ls].low - 0.4 * atr && recent[hd].low < recent[rs].low - 0.4 * atr && Math.abs(recent[ls].low - recent[rs].low) <= 1.2 * atr) {
        pushOnce('Inverse Head & Shoulders', 'BULLISH', 'HIGH');
      }
    }

    if (pivHi.length >= 2 && pivLo.length >= 2) {
      const sh = pivHi.slice(-4);
      const sl = pivLo.slice(-4);
      const slope = (idxs: number[], getter: (i: number) => number) => {
        const mx = idxs.reduce((a, b) => a + b, 0) / idxs.length;
        const ys = idxs.map((i) => getter(i) / atr);
        const my = ys.reduce((a, b) => a + b, 0) / ys.length;
        let num = 0;
        let den = 0;
        idxs.forEach((x, k) => {
          num += (x - mx) * (ys[k] - my);
          den += (x - mx) ** 2;
        });
        return den > 1e-9 ? num / den : 0;
      };
      const sHi = slope(sh, (i) => recent[i].high);
      const sLo = slope(sl, (i) => recent[i].low);
      if (Math.abs(sHi) <= 0.04 && sLo > 0.04) pushOnce('Ascending Triangle', 'BULLISH', 'HIGH');
      else if (Math.abs(sLo) <= 0.04 && sHi < -0.04) pushOnce('Descending Triangle', 'BEARISH', 'HIGH');
      else if (sHi < -0.04 && sLo > 0.04) pushOnce('Symmetrical Triangle', 'NEUTRAL', 'MEDIUM');
      else if (sLo > sHi + 0.02 && sHi < -0.04 && sLo < -0.04) pushOnce('Falling Wedge', 'BULLISH', 'MEDIUM');
      else if (sLo > sHi + 0.02 && sHi > 0.04 && sLo > 0.04 && Math.abs(sHi) < Math.abs(sLo)) pushOnce('Rising Wedge', 'BEARISH', 'MEDIUM');
    }

    if (n >= 16) {
      const poleRet = recent[lastIdx - 6].close - recent[lastIdx - 12].close;
      const consHi = Math.max(...recent.slice(lastIdx - 5).map((c) => c.high));
      const consLo = Math.min(...recent.slice(lastIdx - 5).map((c) => c.low));
      if (Math.abs(poleRet) >= 2.2 * atr && consHi - consLo <= 0.45 * Math.abs(poleRet)) {
        pushOnce(poleRet > 0 ? 'Bull Flag / Pennant' : 'Bear Flag / Pennant', poleRet > 0 ? 'BULLISH' : 'BEARISH', 'HIGH');
      }
    }

    if (n >= 31) {
      const leftRim = Math.max(...recent.slice(lastIdx - 30, lastIdx - 20).map((c) => c.high));
      const cupBot = Math.min(...recent.slice(lastIdx - 22, lastIdx - 8).map((c) => c.low));
      const rightRim = Math.max(...recent.slice(lastIdx - 10, lastIdx - 3).map((c) => c.high));
      const depth = Math.min(leftRim, rightRim) - cupBot;
      if (depth >= 2.5 * atr && Math.abs(leftRim - rightRim) <= 1.1 * atr && Math.min(...recent.slice(lastIdx - 5).map((c) => c.low)) >= rightRim - 0.42 * depth) {
        pushOnce('Cup & Handle', 'BULLISH', 'HIGH');
      }
    }

    if (n >= 21) {
      const prevRes = Math.max(...recent.slice(lastIdx - 20, lastIdx).map((c) => c.high));
      const prevSup = Math.min(...recent.slice(lastIdx - 20, lastIdx).map((c) => c.low));
      if (recent[lastIdx].high > prevRes && curClose < prevRes) pushOnce('Bull Trap (False Breakout)', 'BEARISH', 'HIGH');
      else if (recent[lastIdx].low < prevSup && curClose > prevSup) pushOnce('Bear Trap (Reclaimed Support)', 'BULLISH', 'HIGH');
    }
  }

  private checkRSIDivergence(candles: Candle[]) {
    const closes = candles.map(c => c.close);
    const rsi = this.calculateRSI(closes, 14);
    if (rsi.length < 14) return 'NONE';

    const lookback = Math.min(14, candles.length);
    const recentCloses = closes.slice(-lookback);
    const recentRSI = rsi.slice(-lookback);

    let priceTrend = recentCloses[recentCloses.length - 1] - recentCloses[0];
    let rsiTrend = recentRSI[recentRSI.length - 1] - recentRSI[0];

    if (priceTrend < 0 && rsiTrend > 0) return 'BULLISH_DIVERGENCE';
    if (priceTrend > 0 && rsiTrend < 0) return 'BEARISH_DIVERGENCE';
    return 'NONE';
  }

  private calculateRSI(closes: number[], period: number): number[] {
    const rsi = new Array(closes.length).fill(0);
    if (closes.length <= period) return rsi;

    let avgGain = 0;
    let avgLoss = 0;
    for (let i = 1; i <= period; i++) {
      const diff = closes[i] - closes[i - 1];
      if (diff > 0) avgGain += diff;
      else avgLoss += Math.abs(diff);
    }
    avgGain /= period;
    avgLoss /= period;
    
    rsi[period] = avgLoss === 0 ? 100 : 100 - (100 / (1 + avgGain / avgLoss));

    for (let i = period + 1; i < closes.length; i++) {
      const diff = closes[i] - closes[i - 1];
      const gain = diff > 0 ? diff : 0;
      const loss = diff < 0 ? Math.abs(diff) : 0;

      avgGain = (avgGain * (period - 1) + gain) / period;
      avgLoss = (avgLoss * (period - 1) + loss) / period;

      rsi[i] = avgLoss === 0 ? 100 : 100 - (100 / (1 + avgGain / avgLoss));
    }
    return rsi;
  }
}
