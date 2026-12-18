import { NextRequest, NextResponse } from "next/server";

const PY_BACKEND = process.env.PY_BACKEND_URL ?? "http://127.0.0.1:8000";

export async function POST(req: NextRequest) {
  try {
    const formData = await req.formData();
    const file = formData.get("file") as File | null;
    const model = (formData.get("model") as string) ?? "unified";

    if (!file) {
      return NextResponse.json({ error: "未上传文件" }, { status: 400 });
    }

    const pyForm = new FormData();
    pyForm.append("file", file);
    pyForm.append("model", model);

    const pyRes = await fetch(`${PY_BACKEND}/predict`, {
      method: "POST",
      body: pyForm,
    });

    if (!pyRes.ok) {
      const body = await pyRes.text();
      return NextResponse.json(
        { error: `推理后端异常: ${body}` },
        { status: pyRes.status },
      );
    }

    const data = await pyRes.json();
    return NextResponse.json(data);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return NextResponse.json(
      { error: `无法连接推理后端，请确认 Python 服务已启动。(${message})` },
      { status: 502 },
    );
  }
}
