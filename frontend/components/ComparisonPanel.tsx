"use client";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";

export interface HistoryRecord {
  model: string;
  label: string;
  confidence: number;
  inference_ms: number;
}

interface ModelInfo {
  name: string;
  params: string;
  accuracy: string;
  filterSparsity: string;
  connSparsity: string;
  color: string;
}

const MODEL_INFO: Record<string, ModelInfo> = {
  base: {
    name: "Base ResNet-50",
    params: "23.53 M",
    accuracy: "96.14%",
    filterSparsity: "0%",
    connSparsity: "0%",
    color: "#64748b",
  },
  life: {
    name: "FilterResNet",
    params: "~17.52 M",
    accuracy: "98.46%",
    filterSparsity: "25.5%",
    connSparsity: "0%",
    color: "#3b82f6",
  },
  sparse: {
    name: "SparseLifeResNet",
    params: "~12.89 M",
    accuracy: "96.40%",
    filterSparsity: "0%",
    connSparsity: "45.2%",
    color: "#10b981",
  },
  unified: {
    name: "UnifiedLifeResNet",
    params: "~4.60 M",
    accuracy: "95.98%",
    filterSparsity: "38.9%",
    connSparsity: "72.5%",
    color: "#8b5cf6",
  },
  mobilenet: {
    name: "MobileNetV3-Small",
    params: "2.54 M",
    accuracy: "95.12%",
    filterSparsity: "—",
    connSparsity: "—",
    color: "#f97316",
  },
};

const CHART_DATA = [
  { name: "Base", params: 23.53, color: "#64748b" },
  { name: "Filter", params: 17.52, color: "#3b82f6" },
  { name: "Sparse", params: 12.89, color: "#10b981" },
  { name: "Unified", params: 4.60, color: "#8b5cf6" },
  { name: "MobileNet", params: 2.54, color: "#f97316" },
];

interface Props {
  history: HistoryRecord[];
}

export default function ComparisonPanel({ history }: Props) {
  return (
    <div className="card">
      <h3 className="card-title">
        <svg className="h-5 w-5 text-primary-600" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" d="M3 13.125C3 12.504 3.504 12 4.125 12h2.25c.621 0 1.125.504 1.125 1.125v6.75C7.5 20.496 6.996 21 6.375 21h-2.25A1.125 1.125 0 0 1 3 19.875v-6.75ZM9.75 8.625c0-.621.504-1.125 1.125-1.125h2.25c.621 0 1.125.504 1.125 1.125v11.25c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 0 1-1.125-1.125V8.625ZM16.5 4.125c0-.621.504-1.125 1.125-1.125h2.25C20.496 3 21 3.504 21 4.125v15.75c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 0 1-1.125-1.125V4.125Z" />
        </svg>
        对比展示区
      </h3>

      <div className="grid gap-6 lg:grid-cols-2">
        {/* 模型参数量柱状图 */}
        <div>
          <p className="mb-3 text-sm font-medium text-slate-500">模型参数量对比（百万）</p>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={CHART_DATA} barCategoryGap="25%">
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="name" tick={{ fontSize: 12 }} />
              <YAxis tick={{ fontSize: 12 }} unit=" M" />
              <Tooltip
                formatter={(v: number) => [`${v} M`, "参数量"]}
                contentStyle={{ borderRadius: 12, border: "1px solid #e2e8f0" }}
              />
              <Bar dataKey="params" radius={[6, 6, 0, 0]}>
                {CHART_DATA.map((d) => (
                  <Cell key={d.name} fill={d.color} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* 各模型指标表格 */}
        <div>
          <p className="mb-3 text-sm font-medium text-slate-500">模型综合指标</p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-200 text-xs text-slate-400">
                  <th className="pb-2 font-medium">模型</th>
                  <th className="pb-2 font-medium">参数量</th>
                  <th className="pb-2 font-medium">准确率</th>
                  <th className="pb-2 font-medium">压缩比</th>
                </tr>
              </thead>
              <tbody>
                {Object.values(MODEL_INFO).map((m) => {
                  const paramNum = parseFloat(m.params);
                  const ratio = (23.53 / paramNum).toFixed(1);
                  return (
                    <tr key={m.name} className="border-b border-slate-100">
                      <td className="py-2.5 font-medium">
                        <span className="inline-block h-2 w-2 rounded-full mr-2" style={{ backgroundColor: m.color }} />
                        {m.name}
                      </td>
                      <td className="py-2.5">{m.params}</td>
                      <td className="py-2.5">{m.accuracy}</td>
                      <td className="py-2.5">{ratio}x</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* 历史预测记录 */}
      {history.length > 0 && (
        <div className="mt-6">
          <p className="mb-3 text-sm font-medium text-slate-500">历史预测记录</p>
          <div className="max-h-48 space-y-2 overflow-y-auto pr-1">
            {[...history].reverse().map((h, i) => (
              <div
                key={i}
                className="flex items-center justify-between rounded-lg bg-slate-50 px-4 py-2 text-sm"
              >
                <span className="font-medium" style={{ color: MODEL_INFO[h.model]?.color }}>
                  {MODEL_INFO[h.model]?.name ?? h.model}
                </span>
                <span>{h.label}</span>
                <span className="text-slate-400">{(h.confidence * 100).toFixed(1)}%</span>
                <span className="text-slate-400">{h.inference_ms.toFixed(0)} ms</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
