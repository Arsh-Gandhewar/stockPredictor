'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { useState } from 'react';
import { cn } from '@/lib/utils';
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Layers,
  LayoutDashboard,
  LineChart,
  Newspaper,
  Search,
  Wallet,
} from 'lucide-react';

export const routes = [
  { label: 'NIFTY F&O', icon: Layers, href: '/fno' },
  { label: 'Dashboard', icon: LayoutDashboard, href: '/' },
  { label: 'Deep Audit', icon: Search, href: '/audit' },
  { label: 'Markets', icon: LineChart, href: '/markets' },
  { label: 'Portfolio', icon: Wallet, href: '/portfolio' },
  { label: 'Model Performance', icon: Cpu, href: '/model-performance' },
  { label: 'News', icon: Newspaper, href: '/news' },
];

export function Sidebar() {
  const pathname = usePathname();
  const [collapsed, setCollapsed] = useState(false);

  return (
    <aside
      className={cn(
        'hidden md:flex h-full flex-col border-r border-border bg-card shrink-0 select-none transition-[width] duration-200',
        collapsed ? 'w-16' : 'w-56'
      )}
    >
      {/* Brand + Collapse Control */}
      <div
        className={cn(
          'flex h-14 items-center border-b border-border',
          collapsed ? 'justify-center px-2' : 'justify-between px-4'
        )}
      >
        {!collapsed && (
          <Link href="/" className="flex items-center gap-2 text-sm font-semibold tracking-tight text-foreground">
            <Activity className="h-4 w-4 text-primary" />
            <span>QuantX</span>
          </Link>
        )}
        <button
          type="button"
          onClick={() => setCollapsed((v) => !v)}
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-border bg-background text-muted-foreground hover:bg-accent hover:text-foreground transition-colors"
        >
          {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
        </button>
      </div>

      {/* Navigation Links */}
      <nav className="flex-1 space-y-1 overflow-y-auto px-2.5 py-3">
        {routes.map((route) => {
          const isActive =
            route.href === '/fno' ? pathname.startsWith('/fno') : pathname === route.href;
          const Icon = route.icon;
          return (
            <Link
              key={route.href}
              href={route.href}
              title={collapsed ? route.label : undefined}
              className={cn(
                'flex items-center rounded-md text-xs font-medium transition-colors',
                collapsed ? 'justify-center px-2 py-2.5' : 'gap-2.5 px-3 py-2',
                isActive
                  ? 'bg-accent text-foreground'
                  : 'text-muted-foreground hover:bg-accent/60 hover:text-foreground'
              )}
            >
              <Icon className={cn('h-4 w-4 shrink-0', isActive ? 'text-primary' : 'text-muted-foreground')} />
              {!collapsed && <span className="truncate">{route.label}</span>}
            </Link>
          );
        })}
      </nav>
    </aside>
  );
}
