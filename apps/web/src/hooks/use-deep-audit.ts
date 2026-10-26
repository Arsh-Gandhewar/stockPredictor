'use client';

import { useQuery } from '@tanstack/react-query';
import { searchUniversalStocks, fetchDeepAudit, ResolvedTicker, DeepAuditReport } from '@/lib/api';

const KNOWN_TICKER_META: Record<string, { name: string; sector: string; industry: string; exchange: 'NSE' | 'BSE'; price: number }> = {
  'MAZDOCK.NS': {
    name: 'Mazagon Dock Shipbuilders Limited',
    sector: 'Capital Goods',
    industry: 'Shipbuilding & Defense',
    exchange: 'NSE',
    price: 4215.50,
  },
  'COCHINSHIP.NS': {
    name: 'Cochin Shipyard Limited',
    sector: 'Capital Goods',
    industry: 'Shipbuilding & Marine Infrastructure',
    exchange: 'NSE',
    price: 1845.00,
  },
  'HAL.NS': {
    name: 'Hindustan Aeronautics Limited',
    sector: 'Capital Goods',
    industry: 'Aerospace & Defense',
    exchange: 'NSE',
    price: 4320.00,
  },
  'BEL.NS': {
    name: 'Bharat Electronics Limited',
    sector: 'Capital Goods',
    industry: 'Defense Electronics',
    exchange: 'NSE',
    price: 288.50,
  },
  'BHEL.NS': {
    name: 'Bharat Heavy Electricals Limited',
    sector: 'Capital Goods',
    industry: 'Power Equipment',
    exchange: 'NSE',
    price: 245.00,
  },
  'IREDA.NS': {
    name: 'Indian Renewable Energy Development Agency Limited',
    sector: 'Finance',
    industry: 'Renewable Power Financing',
    exchange: 'NSE',
    price: 195.40,
  },
  'IRFC.NS': {
    name: 'Indian Railway Finance Corporation Limited',
    sector: 'Finance',
    industry: 'Rail Infrastructure Financing',
    exchange: 'NSE',
    price: 152.80,
  },
  'RVNL.NS': {
    name: 'Rail Vikas Nigam Limited',
    sector: 'Capital Goods',
    industry: 'Rail Construction & EPC',
    exchange: 'NSE',
    price: 365.20,
  },
  'ZOMATO.NS': {
    name: 'Zomato Limited (Eternal)',
    sector: 'Consumer',
    industry: 'Quick Commerce & Food Delivery',
    exchange: 'NSE',
    price: 268.00,
  },
  'JIOFIN.NS': {
    name: 'Jio Financial Services Limited',
    sector: 'Finance',
    industry: 'Digital Financial Services & Asset Management',
    exchange: 'NSE',
    price: 312.40,
  },
};

export function useDeepAuditSearch(query: string) {
  return useQuery<ResolvedTicker[]>({
    queryKey: ['deep-audit-search', query],
    queryFn: () => searchUniversalStocks(query),
    enabled: query.length >= 2,
    staleTime: 30_000,
    placeholderData: (prev) => prev,
  });
}

export function useDeepAudit(ticker: string | null) {
  return useQuery<DeepAuditReport>({
    queryKey: ['deep-audit', ticker],
    queryFn: () => fetchDeepAudit(ticker!),
    enabled: !!ticker,
    staleTime: 5 * 60 * 1000,
    retry: 1,
  });
}
