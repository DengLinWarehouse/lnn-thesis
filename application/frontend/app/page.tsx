"use client";

import { useState, useCallback } from "react";
import ImageUpload from "@/components/ImageUpload";
import ModelSelector from "@/components/ModelSelector";
import PredictionResult, { type PredictionData } from "@/components/PredictionResult";
import ComparisonPanel, { type HistoryRecord } from "@/components/ComparisonPanel";

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [model, setModel] = useState("unified");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<PredictionData | null>(null);
  const [history, setHistory] = useState<HistoryRecord[]>([]);
  const [error, setError] = useState<string | null>(null);

  const handleFileSelect = useCallback((f: File) => {
    setFile(f);
    setResult(null);
    setError(null);
    const reader = new FileReader();
    reader.onload = (e) => setPreview(e.target?.result as string);
    reader.readAsDataURL(f);
  }, []);

  const handlePredict = useCallback(async () => {
    if (!file) return;
    setLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("model", model);

      const res = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.error ?? `服务异常 (${res.status})`);
      }

      const data: PredictionData = await res.json();
      setResult(data);
      setHistory((prev) => [
        ...prev,
        {
          model,
          label: data.label,
          confidence: data.confidence,
          inference_ms: data.inference_ms,
        },
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "预测失败");
    } finally {
      setLoading(false);
    }
  }, [file, model]);

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
      {/* Header */}
      <header className="mb-8 text-center">
        <h1 className="text-3xl font-bold tracking-tight text-slate-900">
          肺炎CT影像识别系统
        </h1>
        <p className="mt-2 text-sm text-slate-500">
          基于双层动态物理剪枝的 ResNet 优化方法 &mdash; 支持 Base / Filter / Sparse / Unified / MobileNet 五种模型对比
        </p>
      </header>

      {/* 上半部：输入 + 控制 + 结果 */}
      <div className="mb-6 grid gap-6 lg:grid-cols-3">
        <ImageUpload preview={preview} onFileSelect={handleFileSelect} />
        <ModelSelector
          selected={model}
          onChange={setModel}
          onPredict={handlePredict}
          loading={loading}
          disabled={!file}
        />
        <PredictionResult data={result} />
      </div>

      {/* 错误提示 */}
      {error && (
        <div className="mb-6 animate-fade-in rounded-xl border border-red-200 bg-red-50 px-5 py-3 text-sm text-red-700">
          <span className="font-medium">错误：</span>{error}
        </div>
      )}

      {/* 下半部：对比展示 */}
      <ComparisonPanel history={history} />

      {/* Footer */}
      <footer className="mt-8 text-center text-xs text-slate-400">
        毕业设计 · 基于双层动态物理剪枝的ResNet肺炎CT影像识别系统
      </footer>
    </div>
  );
}
