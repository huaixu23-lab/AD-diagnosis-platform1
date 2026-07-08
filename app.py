from __future__ import annotations

import base64
import importlib
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

from flask import Flask, jsonify, redirect, render_template, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
    static_url_path="/static",
)

# 页面路由：保留模块分区，便于后续各组员单独优化自己的前端文件。
PAGE_ROUTES = {
    "/": "index.html",
    "/patient/risk-check/": "patient/risk-check/index.html",
    "/doctor/": "doctor/index.html",
    "/doctor/basic-diagnosis/": "doctor/basic-diagnosis/index.html",
    "/doctor/clinical-diagnosis/": "doctor/clinical-diagnosis/index.html",
    "/doctor/imaging-diagnosis/": "doctor/imaging-diagnosis/index.html",
    "/doctor/treatment/": "doctor/treatment/index.html",
}


def render_page(template_name: str):
    return render_template(template_name)


for route, template_name in PAGE_ROUTES.items():
    endpoint = "page_" + route.strip("/").replace("/", "_").replace("-", "_") or "page_home"
    app.add_url_rule(route, endpoint, lambda template_name=template_name: render_page(template_name))

# 兼容旧版静态写法，例如 /doctor/index.html、/patient/risk-check/index.html。
HTML_ALIASES = {
    "/index.html": "/",
    "/patient/risk-check/index.html": "/patient/risk-check/",
    "/doctor/index.html": "/doctor/",
    "/doctor/basic-diagnosis/index.html": "/doctor/basic-diagnosis/",
    "/doctor/clinical-diagnosis/index.html": "/doctor/clinical-diagnosis/",
    "/doctor/imaging-diagnosis/index.html": "/doctor/imaging-diagnosis/",
    "/doctor/treatment/index.html": "/doctor/treatment/",
}


for old_path, new_path in HTML_ALIASES.items():
    endpoint = "alias_" + old_path.strip("/").replace("/", "_").replace(".", "_").replace("-", "_")
    app.add_url_rule(old_path, endpoint, lambda new_path=new_path: redirect(new_path, code=302))


# ---------------------------
# 临床检查辅助诊断 API
# ---------------------------
_clinical_service = None
_clinical_import_error: Optional[str] = None


def get_clinical_service():
    """按需加载 joblib 临床模型，避免网站首页启动时被模型依赖拖慢。"""
    global _clinical_service, _clinical_import_error
    if _clinical_service is not None:
        return _clinical_service
    try:
        module = importlib.import_module("backend.clinical.model_service")
        _clinical_service = module.model_service
        _clinical_import_error = None
        return _clinical_service
    except Exception as exc:  # noqa: BLE001
        _clinical_import_error = str(exc)
        raise


@app.post("/api/ad/predict")
def clinical_predict():
    try:
        payload: Dict[str, Any] = request.get_json(silent=True) or {}
        features = payload.get("features", payload)
        service = get_clinical_service()
        return jsonify(service.predict(features))
    except Exception as exc:  # noqa: BLE001
        return jsonify({
            "success": False,
            "message": f"临床模型预测失败：{exc}",
        }), 500


@app.get("/api/ad/health")
def clinical_health():
    try:
        service = get_clinical_service()
        return jsonify({
            "status": "ok",
            "model": "loaded",
            "message": "AD clinical diagnosis model backend is running.",
            "schema": service.schema(),
        })
    except Exception as exc:  # noqa: BLE001
        return jsonify({
            "status": "error",
            "model": "not_loaded",
            "message": f"临床模型未能加载：{exc}",
        }), 500


@app.get("/api/ad/schema")
def clinical_schema():
    try:
        service = get_clinical_service()
        return jsonify(service.schema())
    except Exception as exc:  # noqa: BLE001
        return jsonify({
            "success": False,
            "message": f"临床模型结构读取失败：{exc}",
        }), 500


# ---------------------------
# MRI 影像辅助诊断 API
# ---------------------------
_imaging_state: Dict[str, Any] = {
    "model": None,
    "class_names": None,
    "img_size": 224,
    "device": None,
    "target_layer": None,
    "error": None,
}

CLASS_CN = {
    "NonDemented": "非痴呆 / 正常",
    "VeryMildDemented": "极轻度老年痴呆",
    "MildDemented": "轻度老年痴呆",
    "ModerateDemented": "中度老年痴呆",
}

ANALYSIS_TEMPLATES = {
    "NonDemented": "【AI诊断反馈】：影像学评估表明，受检者脑部核磁共振（MRI）切片未见明显病变信号。海马体形态规则完整，无空洞化，脑室占位空间正常，未见阿尔茨海默病引起的退行性萎缩体征。建议按期做脑力随访体检即可。",
    "VeryMildDemented": "【AI诊断反馈】：模型特征热力图于海马旁回或侧脑室周缘有极微弱聚集点，提示受检者该脑区可能存在早期灰质密度缩减。当前属于临床前早期阶段。建议临床结合 MMSE 或 MoCA 量表进行认知评估。",
    "MildDemented": "【AI诊断反馈】：影像切片热力图显示，热力聚焦区域位于海马体及颞叶边缘。形态学上，受检者海马区呈现轻微形态萎缩与脑室局限性空腔代偿扩大。符合轻度认知障碍（MCI）退化特质，建议及时防范演变。",
    "ModerateDemented": "【AI诊断反馈】：模型在全脑皮层及侧脑室产生了高强度的热图分布。图像显示受检者海马区体积重度缩小，两侧脑室呈现明显的对称性扩大，脑深沟槽显著增宽。高度符合中度阿尔茨海默病特征，建议临床立即进行干预。",
}


def get_imaging_model():
    """按需加载 PyTorch 影像模型，避免打开普通网页时立即占用大量内存。"""
    if _imaging_state["model"] is not None:
        return _imaging_state

    try:
        from backend.imaging.predict import build_transform, load_model  # noqa: F401

        checkpoint_path = BASE_DIR / "backend" / "imaging" / "weights" / "best_efficientnet_b0_rgb224_patient.pt"
        model, class_names, img_size, device = load_model(checkpoint_path, device_name="auto")
        _imaging_state.update({
            "model": model,
            "class_names": class_names,
            "img_size": img_size,
            "device": device,
            "target_layer": model.features[-1],
            "error": None,
        })
        return _imaging_state
    except Exception as exc:  # noqa: BLE001
        _imaging_state["error"] = str(exc)
        raise


@app.post("/api/imaging/predict")
@app.post("/api/predict")  # 兼容旧版影像模块接口名
def imaging_predict():
    temp_path = None
    try:
        state = get_imaging_model()
        model = state["model"]
        class_names = state["class_names"]
        img_size = state["img_size"]
        device = state["device"]
        target_layer = state["target_layer"]

        if "file" not in request.files:
            return jsonify({"success": False, "message": "参数错误：表单未携带 file 文件。"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"success": False, "message": "未选择任何有效的图片文件。"}), 400

        suffix = Path(file.filename).suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = temp_file.name
            file.save(temp_path)

        import cv2
        import numpy as np
        import torch
        from PIL import Image
        from backend.imaging.gradcam import GradCAM, overlay_heatmap
        from backend.imaging.predict import build_transform

        transform = build_transform(img_size)
        image = Image.open(temp_path).convert("RGB")
        x = transform(image).unsqueeze(0).to(device)

        start_time = time.time()
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().detach().numpy()
        latency_ms = int((time.time() - start_time) * 1000)

        pred_idx = int(np.argmax(probs))
        pred_class = class_names[pred_idx]
        confidence = float(probs[pred_idx])

        gcam = GradCAM(model, target_layer)
        heatmap = gcam.generate_heatmap(x, class_idx=pred_idx)
        overlay_img, orig_img_resized = overlay_heatmap(temp_path, heatmap, alpha=0.45)

        _, overlay_buf = cv2.imencode(".jpg", overlay_img)
        overlay_b64 = "data:image/jpeg;base64," + base64.b64encode(overlay_buf).decode("utf-8")

        _, orig_buf = cv2.imencode(".jpg", orig_img_resized)
        orig_b64 = "data:image/jpeg;base64," + base64.b64encode(orig_buf).decode("utf-8")

        probabilities_list = [
            {
                "class_name": cname,
                "class_name_cn": CLASS_CN.get(cname, cname),
                "probability": float(probs[i]),
            }
            for i, cname in enumerate(class_names)
        ]

        return jsonify({
            "success": True,
            "prediction": CLASS_CN.get(pred_class, pred_class),
            "prediction_en": pred_class,
            "confidence": f"{confidence * 100:.2f}%",
            "latency": f"{latency_ms}ms",
            "analysis": ANALYSIS_TEMPLATES.get(pred_class, "未识别到对应的临床判定文本模板。"),
            "raw_image": orig_b64,
            "overlay_image": overlay_b64,
            "probabilities": probabilities_list,
        })
    except Exception as exc:  # noqa: BLE001
        return jsonify({"success": False, "message": f"影像模型处理失败：{exc}"}), 500
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


@app.get("/api/imaging/health")
def imaging_health():
    try:
        get_imaging_model()
        return jsonify({"status": "ok", "model": "loaded"})
    except Exception as exc:  # noqa: BLE001
        return jsonify({"status": "error", "model": "not_loaded", "message": str(exc)}), 500


# 兼容未完全替换的旧相对路径。真实前端建议使用 /static/...。
@app.get("/<path:filename>")
def compatibility_static(filename: str):
    candidate = BASE_DIR / "static" / filename
    if candidate.exists() and candidate.is_file():
        return send_from_directory(BASE_DIR / "static", filename)
    return jsonify({"success": False, "message": "页面或静态资源不存在。"}), 404


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)
