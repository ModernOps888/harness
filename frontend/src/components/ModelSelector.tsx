import React, { useEffect, useState } from 'react';
import { Layers } from 'lucide-react';

export interface ModelOption {
  id: string;
  name: string;
  family: string;
  params: string;
  quant: string;
  context: string;
  mode: 'Sparse-MoE' | '32B-Speculative' | 'Single-GPU' | '70B-LayerStream' | 'Live';
  badgeColor: string;
}

export const FALLBACK_MODELS: ModelOption[] = [
  {
    id: 'qwen3-coder-30b-a3b',
    name: 'Qwen3 Coder: 30B-A3B MoE (Agent 32k)',
    family: 'Alibaba Cloud (48L, 128x8 Experts)',
    params: '30.5B Total / 3.3B Active',
    quant: 'Q4_K_M (19.9-21.4 tok/s | 447 tok/s prefill)',
    context: '32k-64k (q8_0/q8_0)',
    mode: 'Sparse-MoE',
    badgeColor: 'border-emerald-500/40 text-emerald-400 bg-emerald-500/10',
  },
  {
    id: 'qwen2.5-coder:32b',
    name: 'Qwen 2.5 Coder: 32B (+0.5B Draft)',
    family: 'Alibaba Cloud (64L GQA 40:8)',
    params: '32.76B Dense + 0.5B Draft',
    quant: 'Q4_K_M (3.90-4.80 tok/s | 3/3 PASS)',
    context: '32k (Q8_0/Q4_0 KV)',
    mode: '32B-Speculative',
    badgeColor: 'border-cyan-500/40 text-cyan-400 bg-cyan-500/10',
  },
  {
    id: 'qwen2.5-coder:14b-instruct-q4_K_S',
    name: 'Qwen 2.5 Coder: 14B (+0.5B Draft)',
    family: 'Alibaba Cloud (48L GQA 40:8)',
    params: '14.7B Dense + 0.5B Draft',
    quant: 'Q4_K_S (15.89-19.17 tok/s | 3/3 PASS)',
    context: '32k',
    mode: 'Single-GPU',
    badgeColor: 'border-amber-500/40 text-amber-400 bg-amber-500/10',
  },
  {
    id: 'llama3.1:70b-instruct-q2_K',
    name: 'Llama 3.1: 70B Instruct (+1B Draft)',
    family: 'Meta Open-Weight (80L)',
    params: '70.55B Dense',
    quant: 'Q2_K (26.4 GB, 1.68 tok/s)',
    context: '128k',
    mode: '70B-LayerStream',
    badgeColor: 'border-indigo-500/40 text-indigo-400 bg-indigo-500/10',
  },
];

interface Props {
  selectedModel: string;
  onSelectModel: (id: string) => void;
}

export const ModelSelector: React.FC<Props> = ({ selectedModel, onSelectModel }) => {
  const [models, setModels] = useState<ModelOption[]>(FALLBACK_MODELS);
  const [isLive, setIsLive] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const loadModels = async () => {
      try {
        const res = await fetch('/v1/models');
        if (!res.ok) return;
        const payload = await res.json();
        const data = Array.isArray(payload?.data) ? payload.data : [];
        if (cancelled || data.length === 0) return;

        const mapped: ModelOption[] = data
          .filter((m: { id?: string }) => typeof m?.id === 'string' && m.id.length > 0)
          .map((m: { id: string; owned_by?: string; meta?: { n_ctx_train?: number } }) => {
            const known = FALLBACK_MODELS.find(
              (f) => f.id.toLowerCase() === m.id.toLowerCase()
            );
            if (known) return { ...known, id: m.id };
            return {
              id: m.id,
              name: m.id,
              family: m.owned_by || 'Backend /v1/models',
              params: 'Loaded',
              quant: 'Live backend model',
              context: m.meta?.n_ctx_train ? `${m.meta.n_ctx_train.toLocaleString()} train ctx` : 'Runtime ctx',
              mode: 'Live',
              badgeColor: 'border-emerald-500/40 text-emerald-400 bg-emerald-500/10',
            };
          });

        if (mapped.length > 0 && !cancelled) {
          setModels(mapped);
          setIsLive(true);
          if (!mapped.some((m) => m.id === selectedModel)) {
            onSelectModel(mapped[0].id);
          }
        }
      } catch {
        // Backend offline: retain qwen3-coder-30b-a3b fallback list.
      }
    };
    loadModels();
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="flex flex-col gap-2 p-4 bg-[#0a0f1d] border-b border-slate-800">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
          <Layers className="w-3.5 h-3.5 text-emerald-400" />
          Active Model Engine ({isLive ? 'Live /v1/models' : 'Offline Fallback: qwen3-coder-30b-a3b'})
        </span>
        <span className="text-[11px] font-mono text-emerald-400">
          Zero-Copy Mmap GGUF + wgpu Vulkan/CUDA Active
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-4 gap-2.5 mt-1">
        {models.map((model) => {
          const isSelected = selectedModel === model.id;
          return (
            <button
              key={model.id}
              onClick={() => onSelectModel(model.id)}
              className={`text-left p-3 rounded-xl border transition-all duration-200 relative overflow-hidden ${
                isSelected
                  ? 'bg-gradient-to-b from-[#131c31] to-[#0f172a] border-emerald-500/60 shadow-lg shadow-emerald-950/40 ring-1 ring-emerald-500/30'
                  : 'bg-[#101726]/60 border-slate-800 hover:border-slate-700 hover:bg-[#131c31]/50'
              }`}
            >
              <div className="flex items-center justify-between mb-1.5">
                <span className="text-xs font-bold text-slate-200 truncate">{model.name}</span>
                <span className={`text-[10px] font-mono px-1.5 py-0.5 rounded border ${model.badgeColor}`}>
                  {model.mode}
                </span>
              </div>
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span>{model.family}</span>
                <span className="font-mono text-slate-300">{model.quant}</span>
              </div>
              {isSelected && (
                <div className="absolute bottom-0 left-0 right-0 h-[2px] bg-gradient-to-r from-emerald-500 via-cyan-400 to-indigo-500" />
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
};
