import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "肺炎CT影像识别系统",
  description: "基于双层动态物理剪枝的ResNet肺炎CT影像识别系统",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="zh-CN">
      <body className="min-h-screen bg-slate-50 text-slate-900 antialiased">
        {children}
      </body>
    </html>
  );
}
