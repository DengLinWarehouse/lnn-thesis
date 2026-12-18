"use client";

export interface PredictionData {
  label: string;
  confidence: number;
  inference_ms: number;
  class_id: number;
  probabilities: Record<string, number>;
}

interface Props {
  data: PredictionData | null;
}

const CLASS_COLORS: Record<string, string> = {
  "正常肺部": "text-emerald-600 bg-emerald-50",
  "病毒性肺炎": "text-amber-600 bg-amber-50",
  "新冠肺炎": "text-red-600 bg-red-50",
};

export default function PredictionResult({ data }: Props) {
  if (!data) {
    return (
      <div className="card h-full flex flex-col">
        <h3 className="card-title">
          <svg className="h-5 w-5 text-primary-600" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" d="M9 12h3.75M9 15h3.75M9 18h3.75m3 .75H18a2.25 2.25 0 0 0 2.25-2.25V6.108c0-1.135-.845-2.098-1.976-2.192a48.424 48.424 0 0 0-1.123-.08m-5.801 0c-.065.21-.1.433-.1.664 0 .414.336.75.75.75h4.5a.75.75 0 0 0 .75-.75 2.25 2.25 0 0 0-.1-.664m-5.8 0A2.251 2.251 0 0 1 13.5 2.25H15a2.25 2.25 0 0 1 2.15 1.586m-5.8 0c-.376.023-.75.05-1.124.08C9.095 4.01 8.25 4.973 8.25 6.108V19.5a2.25 2.25 0 0 0 2.25 2.25h.75" />
          </svg>
          结果区
        </h3>
        <div className="flex flex-1 items-center justify-center text-sm text-slate-400">
          上传图像并点击预测后显示结果
        </div>
      </div>
    );
  }

  const colorClass = CLASS_COLORS[data.label] ?? "text-slate-600 bg-slate-50";

  return (
    <div className="card h-full flex flex-col animate-fade-in">
      <h3 className="card-title">
        <svg className="h-5 w-5 text-primary-600" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" d="M9 12h3.75M9 15h3.75M9 18h3.75m3 .75H18a2.25 2.25 0 0 0 2.25-2.25V6.108c0-1.135-.845-2.098-1.976-2.192a48.424 48.424 0 0 0-1.123-.08m-5.801 0c-.065.21-.1.433-.1.664 0 .414.336.75.75.75h4.5a.75.75 0 0 0 .75-.75 2.25 2.25 0 0 0-.1-.664m-5.8 0A2.251 2.251 0 0 1 13.5 2.25H15a2.25 2.25 0 0 1 2.15 1.586m-5.8 0c-.376.023-.75.05-1.124.08C9.095 4.01 8.25 4.973 8.25 6.108V19.5a2.25 2.25 0 0 0 2.25 2.25h.75" />
        </svg>
        结果区
      </h3>

      <div className="flex flex-1 flex-col gap-5">
        {/* 预测类别 */}
        <div className="text-center">
          <p className="mb-1 text-xs font-medium uppercase tracking-wider text-slate-400">预测类别</p>
          <span className={`inline-block rounded-full px-5 py-2 text-lg font-bold ${colorClass}`}>
            {data.label}
          </span>
        </div>

        {/* 置信度 + 耗时 */}
        <div className="grid grid-cols-2 gap-3">
          <div className="rounded-xl bg-slate-50 p-3 text-center">
            <p className="text-xs text-slate-400">置信度</p>
            <p className="mt-1 text-2xl font-bold text-primary-600">
              {(data.confidence * 100).toFixed(1)}%
            </p>
          </div>
          <div className="rounded-xl bg-slate-50 p-3 text-center">
            <p className="text-xs text-slate-400">推理耗时</p>
            <p className="mt-1 text-2xl font-bold text-medical-600">
              {data.inference_ms.toFixed(0)}<span className="text-sm font-normal"> ms</span>
            </p>
          </div>
        </div>

        {/* 各类概率 */}
        <div className="space-y-2">
          <p className="text-xs font-medium text-slate-400">各类别概率</p>
          {Object.entries(data.probabilities).map(([cls, prob]) => (
            <div key={cls} className="flex items-center gap-3">
              <span className="w-20 truncate text-xs text-slate-500">{cls}</span>
              <div className="relative h-2 flex-1 overflow-hidden rounded-full bg-slate-100">
                <div
                  className="absolute inset-y-0 left-0 rounded-full bg-primary-500 transition-all duration-700"
                  style={{ width: `${(prob * 100).toFixed(1)}%` }}
                />
              </div>
              <span className="w-12 text-right text-xs font-medium text-slate-600">
                {(prob * 100).toFixed(1)}%
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
