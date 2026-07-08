# 阿尔茨海默病辅助诊疗平台 Flask 统一部署版

本版本已经整理为 Flask 标准项目结构：

```text
AD-diagnosis-platform1/
├─ app.py                    # Flask 统一入口
├─ requirements.txt          # Python 依赖
├─ templates/                # 各页面 HTML，按模块分开
├─ static/                   # CSS、JS、图片、Excel、前端 CSV 数据
├─ backend/                  # 临床模型与影像模型后端代码
├─ data/                     # 原始/训练相关数据，供保留和复核
└─ docs/                     # 原模块说明文档
```

## 本地运行

```bash
pip install -r requirements.txt
python app.py
```

浏览器打开：

```text
http://127.0.0.1:5000/
```

## 主要访问路径

- 首页：`/`
- 患病风险自测：`/patient/risk-check/`
- 医生工作台：`/doctor/`
- 初步诊断：`/doctor/basic-diagnosis/`
- 进一步诊断：`/doctor/clinical-diagnosis/`
- 影像诊断：`/doctor/imaging-diagnosis/`
- 治疗方案：`/doctor/treatment/`

## 后端接口

- 临床检查模型：`POST /api/ad/predict`
- 临床模型健康检查：`GET /api/ad/health`
- 影像模型：`POST /api/imaging/predict`
- 影像模型健康检查：`GET /api/imaging/health`

## 说明

1. 前端仍然按模块拆分在 `templates/doctor/...` 与 `static/doctor/...`，后续每个小组成员可以继续单独优化自己的模块。
2. 治疗建议模块的 Excel 已放在 `static/doctor/treatment/` 下，并在 JS 中改成 Flask 静态路径读取。
3. 影像诊断模块已从 `localhost:5001` 改为调用统一 Flask 接口 `/api/imaging/predict`。
4. 深度学习依赖较重，如果部署到 Render 免费环境时安装或启动失败，建议答辩时本地运行影像模块，或改成演示版接口。
