import type { Metadata } from 'next';
import { Inter, JetBrains_Mono } from 'next/font/google';
import './globals.css';
import { ClerkProvider } from '@clerk/nextjs';
import Providers from './providers';
import { Sidebar } from '@/components/layout/Sidebar';
import { Header } from '@/components/layout/Header';

const inter = Inter({
  subsets: ['latin'],
  variable: '--font-sans',
  display: 'swap',
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ['latin'],
  variable: '--font-mono',
  display: 'swap',
});

export const metadata: Metadata = {
  title: {
    default: 'QuantX — NIFTY 50 & Indian Market Analytics',
    template: '%s | QuantX',
  },
  description:
    'Indian stock market & NIFTY 50 F&O analytics, option chain microstructure, walk-forward forecasting, and paper simulation.',
  keywords: ['NIFTY 50', 'NSE', 'F&O', 'option chain', 'backtesting', 'QuantX'],
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <ClerkProvider>
      <html lang="en" className={`dark ${inter.variable} ${jetbrainsMono.variable}`} style={{ colorScheme: 'dark' }}>
        <body
          className={`${inter.className} font-sans bg-background text-foreground antialiased overflow-hidden selection:bg-primary/25 selection:text-foreground`}
        >
          <Providers>
            <div className="flex h-screen w-full bg-background">
              <Sidebar />
              <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
                <Header />
                <main className="flex-1 overflow-y-auto px-4 py-4 sm:px-6 lg:px-8">
                  {children}
                </main>
              </div>
            </div>
          </Providers>
        </body>
      </html>
    </ClerkProvider>
  );
}
