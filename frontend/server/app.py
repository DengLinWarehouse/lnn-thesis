# -*- coding: utf-8 -*-
"""
FastAPI 推理后端
================
为 Next.js 前端提供 CT 影像推理服务。

启动方式:
    cd demo/server
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import sys
import time
import io
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# ---------------------------------------------------------------------------
# 路径设置：把 src 目录加入 sys.path
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # demo -> 项目根
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# ---------------------------------------------------------------------------
# 全局状态
# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABEL_DICT = {0: "正常肺部", 1: "病毒性肺炎", 2: "新冠肺炎"}
NUM_CLASSES = 3

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

loaded_models: Dict[str, torch.nn.Module] = {}


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _find_checkpoint(strategy: str) -> Optional[str]:
    """在 demo/models/ 目录下搜索模型权重文件"""
    candidates = [
        MODELS_DIR / f"{strategy}.pth",
        MODELS_DIR / strategy / "best_model.pth",
        MODELS_DIR / strategy / "best.pth",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return None


def _load_model(strategy: str) -> torch.nn.Module:
    """按策略名加载模型"""
    from models.lnn import LifeResNet50, SparseLifeResNet50, UnifiedLifeResNet50

    model_classes = {
        "life": LifeResNet50,
        "sparse": SparseLifeResNet50,
        "unified": UnifiedLifeResNet50,
    }

    ckpt_path = _find_checkpoint(strategy)

    if strategy == "mobilenet":
        from torchvision import models as tv_models
        model = tv_models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = torch.nn.Linear(in_features, NUM_CLASSES)
        if ckpt_path:
            ckpt = torch.load(ckpt_path, map_location=DEVICE)
            state = ckpt.get("model_state_dict", ckpt)
            model.load_state_dict(state, strict=False)
    elif strategy == "base":
        from models import ResNet
        model = ResNet(n_classes=NUM_CLASSES, depth=50)
        if ckpt_path:
            ckpt = torch.load(ckpt_path, map_location=DEVICE)
            state = ckpt.get("model_state_dict", ckpt)
            model.load_state_dict(state, strict=False)
    elif strategy in model_classes:
        ModelClass = model_classes[strategy]
        model = ModelClass(num_classes=NUM_CLASSES)
        if ckpt_path:
            ckpt = torch.load(ckpt_path, map_location=DEVICE)
            state = ckpt.get("model_state_dict", ckpt)
            model.load_state_dict(state, strict=False)
    else:
        raise ValueError(f"未知模型策略: {strategy}")

    model = model.to(DEVICE)
    model.eval()
    return model


def get_model(strategy: str) -> torch.nn.Module:
    if strategy not in loaded_models:
        loaded_models[strategy] = _load_model(strategy)
    return loaded_models[strategy]


# ---------------------------------------------------------------------------
# FastAPI 应用
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(application: FastAPI):
    print(f"推理后端启动，设备: {DEVICE}")
    print(f"项目根目录: {PROJECT_ROOT}")
    yield
    loaded_models.clear()


app = FastAPI(title="肺炎CT影像识别系统 - 推理后端", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model: str = Form("unified"),
):
    """接收 CT 图像，返回预测结果"""
    content = await file.read()
    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="无法读取图片文件")

    input_tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)

    try:
        net = get_model(model)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"模型加载失败: {e}")

    t0 = time.perf_counter()
    with torch.no_grad():
        output = net(input_tensor)
        probs = F.softmax(output, dim=1)[0]
    inference_ms = (time.perf_counter() - t0) * 1000

    pred_class = int(probs.argmax())
    confidence = float(probs[pred_class])
    label = LABEL_DICT.get(pred_class, str(pred_class))

    probabilities = {LABEL_DICT[i]: float(probs[i]) for i in range(NUM_CLASSES)}

    return {
        "class_id": pred_class,
        "label": label,
        "confidence": confidence,
        "inference_ms": inference_ms,
        "probabilities": probabilities,
    }


@app.get("/health")
async def health():
    return {"status": "ok", "device": DEVICE}
