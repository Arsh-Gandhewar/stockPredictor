'use client';

import { ModelPredictionChat } from '@/components/fno/ModelPredictionChat';

export default function FnoPredictionChatPage() {
  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-slate-800 bg-slate-950 px-4 py-3 text-xs text-slate-300">
        Responses are strictly constrained to active NIFTY 50 model predictions, fail-closed trading signals, live option-chain metrics, realized/forecasted volatility, and calibration diagnostics recorded by the engine. Out-of-scope or synthetic forecast requests are refused automatically.
      </div>
      <ModelPredictionChat />
    </div>
  );
}
