export interface MarketNewsArticle {
  id: string;
  title: string;
  source: string;
  url: string;
  publishedAt?: string | null;
  timeAgo: string;
  category: 'Markets' | 'Corporate' | 'Results' | 'Macro';
  sentiment: 'POSITIVE' | 'NEUTRAL' | 'NEGATIVE';
  impact: 'HIGH' | 'MEDIUM' | 'LOW';
  affectedStock?: string;
  affectedStockName?: string;
  summary: string;
  whyItMatters: string;
  fullBody?: string;
  isFallback?: boolean;
  isHeadlineDerived?: boolean;
}
