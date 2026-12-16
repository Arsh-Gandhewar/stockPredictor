import { ReactNode } from 'react';
import { FnoShell } from '@/components/fno/FnoShell';

export default function FnoLayout({ children }: { children: ReactNode }) {
  return <FnoShell>{children}</FnoShell>;
}
