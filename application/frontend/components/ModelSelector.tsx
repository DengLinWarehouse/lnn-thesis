"use client";

interface Props {
  selected: string;
  onChange: (model: string) => void;
  onPredict: () => void;
  loading: boolean;
  disabled: boolean;
}

const MODELS = [
  { id: "base", label: "Base ResNet-50", desc: "标准基线模型", color: "bg-slate-500" },
  { id: "life", label: "FilterResNet", desc: "神经元级物理剪枝", color: "bg-blue-500" },
  { id: "sparse", label: "SparseLifeResNet", desc: "连接级物理剪枝", color: "bg-emerald-500" },
  { id: "unified", label: "UnifiedLifeResNet", desc: "双层进化互补", color: "bg-violet-500" },
  { id: "mobilenet", label: "MobileNetV3-Small", desc: "原生轻量化对照模型", color: "bg-orange-500" },
];

export default function ModelSelector({ selected, onChange, onPredict, loading, disabled }: Props) {
  return (
    <div className="card h-full flex flex-col">
      <h3 className="card-title">
        <svg className="h-5 w-5 text-primary-600" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" d="M9.594 3.94c.09-.542.56-.94 1.11-.94h2.593c.55 0 1.02.398 1.11.94l.213 1.281c.063.374.313.686.645.87.074.04.147.083.22.127.325.196.72.257 1.075.124l1.217-.456a1.125 1.125 0 0 1 1.37.49l1.296 2.247a1.125 1.125 0 0 1-.26 1.431l-1.003.827c-.293.241-.438.613-.43.992a7.723 7.723 0 0 1 0 .255c-.008.378.137.75.43.991l1.004.827c.424.35.534.955.26 1.43l-1.298 2.248a1.125 1.125 0 0 1-1.369.491l-1.217-.456c-.355-.133-.75-.072-1.076.124a6.47 6.47 0 0 1-.22.128c-.331.183-.581.495-.644.869l-.213 1.281c-.09.543-.56.94-1.11.94h-2.594c-.55 0-1.019-.398-1.11-.94l-.213-1.281c-.062-.374-.312-.686-.644-.87a6.52 6.52 0 0 1-.22-.127c-.325-.196-.72-.257-1.076-.124l-1.217.456a1.125 1.125 0 0 1-1.369-.49l-1.297-2.247a1.125 1.125 0 0 1 .26-1.431l1.004-.827c.292-.24.437-.613.43-.991a6.932 6.932 0 0 1 0-.255c.007-.38-.138-.751-.43-.992l-1.004-.827a1.125 1.125 0 0 1-.26-1.43l1.297-2.247a1.125 1.125 0 0 1 1.37-.491l1.216.456c.356.133.751.072 1.076-.124.072-.044.146-.086.22-.128.332-.183.582-.495.644-.869l.214-1.28Z" />
          <path strokeLinecap="round" strokeLinejoin="round" d="M15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z" />
        </svg>
        控制区
      </h3>

      <div className="flex flex-1 flex-col gap-3">
        <p className="text-sm text-slate-500">选择推理模型：</p>
        <div className="grid grid-cols-1 gap-2">
          {MODELS.map((m) => (
            <button
              key={m.id}
              onClick={() => onChange(m.id)}
              className={`flex items-center gap-3 rounded-xl px-4 py-3 text-left text-sm transition-all ${
                selected === m.id
                  ? "bg-primary-50 ring-2 ring-primary-500"
                  : "bg-slate-50 ring-1 ring-slate-200 hover:bg-slate-100"
              }`}
            >
              <span className={`h-2.5 w-2.5 rounded-full ${m.color}`} />
              <div>
                <p className="font-medium">{m.label}</p>
                <p className="text-xs text-slate-400">{m.desc}</p>
              </div>
            </button>
          ))}
        </div>

        <div className="mt-auto pt-4">
          <button
            onClick={onPredict}
            disabled={disabled || loading}
            className="btn-primary w-full"
          >
            {loading ? (
              <>
                <span className="flex gap-1">
                  <span className="loading-dot h-1.5 w-1.5 rounded-full bg-white" />
                  <span className="loading-dot h-1.5 w-1.5 rounded-full bg-white" />
                  <span className="loading-dot h-1.5 w-1.5 rounded-full bg-white" />
                </span>
                推理中…
              </>
            ) : (
              <>
                <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" strokeWidth={2} stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" d="M5.25 5.653c0-.856.917-1.398 1.667-.986l11.54 6.347a1.125 1.125 0 0 1 0 1.972l-11.54 6.347a1.125 1.125 0 0 1-1.667-.986V5.653Z" />
                </svg>
                开始预测
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
}
