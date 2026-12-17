'use client';

import { ModelPredictionChat } from '@/components/fno/ModelPredictionChat';

export default function FnoPredictionChatPage() {
  return (
    <div className="space-y-3">
      <p className="text-xs text-muted-foreground">
        Answers are generated strictly from active NIFTY 50 forecasts, signals, option-chain metrics, and model diagnostics. Out-of-scope questions are declined.
      </p>
      <ModelPredictionChat />
    </div>
  );
}
