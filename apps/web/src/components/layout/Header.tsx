'use client';

import { UserButton } from '@clerk/nextjs';
import { Activity, Menu, X } from 'lucide-react';
import { useState } from 'react';
import { usePathname } from 'next/navigation';
import Link from 'next/link';
import { routes } from './Sidebar';
import { cn } from '@/lib/utils';

export function Header() {
  const pathname = usePathname();
  const [isMobileMenuOpen, setIsMobileMenuOpen] = useState(false);

  return (
    <>
      <header className="flex h-14 items-center justify-between border-b border-border bg-background px-4 sm:px-6 sticky top-0 z-40">
        {/* Mobile menu trigger & Brand logo */}
        <div className="flex items-center gap-2.5 md:hidden">
          <button
            type="button"
            onClick={() => setIsMobileMenuOpen((v) => !v)}
            className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-border bg-card text-muted-foreground hover:text-foreground"
            aria-label="Toggle navigation"
          >
            {isMobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>

          <Link href="/" className="flex items-center gap-1.5 text-sm font-semibold text-foreground">
            <Activity className="h-4 w-4 text-primary" />
            <span>QuantX</span>
          </Link>
        </div>

        <div className="hidden md:block text-xs font-medium text-muted-foreground">
          Indian Market &amp; Derivatives Research
        </div>

        {/* Account Control */}
        <div className="ml-auto flex items-center">
          <UserButton appearance={{ elements: { avatarBox: 'h-7 w-7' } }} />
        </div>
      </header>

      {/* Mobile Drawer Navigation Menu */}
      {isMobileMenuOpen && (
        <div className="md:hidden fixed inset-x-0 top-14 bottom-0 z-50 border-t border-border bg-background p-3 overflow-y-auto">
          <nav className="grid gap-1">
            {routes.map((route) => {
              const isActive =
                route.href === '/fno' ? pathname.startsWith('/fno') : pathname === route.href;
              return (
                <Link
                  key={route.href}
                  href={route.href}
                  onClick={() => setIsMobileMenuOpen(false)}
                  className={cn(
                    'flex items-center gap-3 rounded-md px-3 py-2.5 text-sm font-medium transition-colors',
                    isActive
                      ? 'bg-accent text-foreground'
                      : 'text-muted-foreground hover:bg-accent/60 hover:text-foreground'
                  )}
                >
                  <route.icon className={cn('h-4 w-4', isActive ? 'text-primary' : 'text-muted-foreground')} />
                  {route.label}
                </Link>
              );
            })}
          </nav>
        </div>
      )}
    </>
  );
}
