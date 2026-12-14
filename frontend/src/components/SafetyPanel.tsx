import React from 'react';
import { ShieldAlert, FileCode, Brain, Activity, Database, Server, Hash } from 'lucide-react';

interface Props {
  constrainedMode: string;
  onSetConstrainedMode: (mode: string) => void;
  spikingThreshold: number;
  onSetSpikingThreshold: (th: number) => void;
  lateralContrast: number;
  onSetLateralContrast: (c: number) => void;
  pagedFreeBlocks: number;
  pagedTotalBlocks: number;
  totalTokensStreamed: number;
  engineStatus: string;
}

export const SafetyPanel: React.FC<Props> = ({
  constrainedMode,
  onSetConstrainedMode,
  spikingThreshold,
  onSetSpikingThreshold,
  lateralContrast,
  onSetLateralContrast,
  pagedFreeBlocks,
  pagedTotalBlocks,
  totalTokensStreamed,
  engineStatus,
}) => {
  const usedBlocks = Math.max(0, pagedTotalBlocks - pagedFreeBlocks);

  return (
    <div className="bg-[#0b0f19] border border-slate-800 rounded-xl p-4 my-2 space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-slate-800/80 pb-2.5">
        <div className="flex items-center gap-2">
          <ShieldAlert className="w-4 h-4 text-emerald-400" />
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-200">
            Request Guardrails &amp; Live Server Telemetry
          </h3>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-[10px] font-mono text-cyan-400 bg-cyan-950/40 border border-cyan-800/40 px-2 py-0.5 rounded">
            Forwarded on /v1/chat/completions
          </span>
        </div>
      </div>

      {/* Row 1: Wired Request Controls */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {/* 1. Constrained Decoding */}
        <div className="space-y-1.5">
          <label className="text-xs font-medium text-slate-300 flex items-center gap-1.5">
            <FileCode className="w-3.5 h-3.5 text-cyan-400" />
            Code Verification Mode (constrained_mode)
          </label>
          <select
            value={constrainedMode}
            onChange={(e) => onSetConstrainedMode(e.target.value)}
            className="w-full bg-[#111827] border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-cyan-500 font-mono"
          >
            <option value="none">Disabled (Raw Output)</option>
            <option value="json">JSON Delimiter Verification</option>
            <option value="rust">Rust Delimiter Verification</option>
            <option value="python">Python Delimiter Verification</option>
          </select>
          <p className="text-[11px] text-slate-500">
            Runs server-side delimiter verification on non-tool-call responses.
          </p>
        </div>

        {/* 2. LIF Spiking Threshold */}
        <div className="space-y-1.5">
          <div className="flex justify-between items-center text-xs">
            <span className="text-slate-300 font-medium flex items-center gap-1.5">
              <Brain className="w-3.5 h-3.5 text-rose-400" />
              Spiking Threshold (spiking_threshold)
            </span>
            <span className="font-mono text-rose-300">{spikingThreshold.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min="0.10"
            max="0.50"
            step="0.05"
            value={spikingThreshold}
            onChange={(e) => onSetSpikingThreshold(parseFloat(e.target.value))}
            className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-rose-400"
          />
          <p className="text-[11px] text-slate-500">
            Forwarded in chat request payload to HARNESS post-processing.
          </p>
        </div>

        {/* 3. Lateral Inhibition Contrast */}
        <div className="space-y-1.5">
          <div className="flex justify-between items-center text-xs">
            <span className="text-slate-300 font-medium flex items-center gap-1.5">
              <Activity className="w-3.5 h-3.5 text-indigo-400" />
              Lateral Contrast (lateral_contrast)
            </span>
            <span className="font-mono text-indigo-300">{lateralContrast.toFixed(1)}x</span>
          </div>
          <input
            type="range"
            min="1.0"
            max="3.0"
            step="0.1"
            value={lateralContrast}
            onChange={(e) => onSetLateralContrast(parseFloat(e.target.value))}
            className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-indigo-400"
          />
          <p className="text-[11px] text-slate-500">
            Controls entropy-sharpening contrast in response confidence scoring.
          </p>
        </div>
      </div>

      {/* Row 2: Honest Read-Only Server Telemetry (/metrics) */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2 border-t border-slate-800/60">
        <div className="bg-[#111827] border border-slate-800/80 rounded-lg px-3 py-2 flex items-center justify-between text-xs">
          <span className="text-slate-400 flex items-center gap-1.5">
            <Database className="w-3.5 h-3.5 text-emerald-400" />
            PagedAttention Pool
          </span>
          <span className="font-mono text-slate-200">
            {pagedTotalBlocks > 0 ? `${usedBlocks} / ${pagedTotalBlocks} blocks used` : '--'}
          </span>
        </div>

        <div className="bg-[#111827] border border-slate-800/80 rounded-lg px-3 py-2 flex items-center justify-between text-xs">
          <span className="text-slate-400 flex items-center gap-1.5">
            <Hash className="w-3.5 h-3.5 text-cyan-400" />
            Total Tokens Streamed
          </span>
          <span className="font-mono text-slate-200">
            {totalTokensStreamed.toLocaleString()}
          </span>
        </div>

        <div className="bg-[#111827] border border-slate-800/80 rounded-lg px-3 py-2 flex items-center justify-between text-xs">
          <span className="text-slate-400 flex items-center gap-1.5">
            <Server className="w-3.5 h-3.5 text-indigo-400" />
            Backend Link Status
          </span>
          <span className={`font-mono ${engineStatus === 'healthy' ? 'text-emerald-400' : 'text-amber-300'}`}>
            {engineStatus || 'offline'}
          </span>
        </div>
      </div>
    </div>
  );
};
