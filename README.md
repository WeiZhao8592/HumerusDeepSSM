# Humers DeepSSM 模块

该模块将预训练的肱骨远端 DeepSSM 模型集成到 3D Slicer 中，实现自动化粒子预测与几何测量。

## 功能概览

- **CT 导入**：从场景中选择肱骨远端的 CT Volume 作为输入。
- **模型推理**：调用 `models/final_model_ft.torch` 和 `models/ssm_model.npz` 完成粒子预测。
- **结果展示**：
  - 自动创建 `HumersDeepSSM_Particles` 标记节点，展示 1024 个粒子点。
  - 自动生成 `HumersDeepSSM_Surface` 网格模型（使用模板变形或 ShapeWorks Surface Reconstruction）。
- **自动测量**：
  - 计算 `particles_416` 与 `particles_737` 间距离，并生成对应的直线标记。
  - 使用指定 9 个粒子点拟合球面，输出球面曲率半径并生成可视化模型。

## 资源准备

| 文件 | 说明 |
| --- | --- |
| `models/final_model_ft.torch` | 预训练的 DeepSSM PyTorch 权重 |
| `models/ssm_model.npz` | 由 `mean.particles` 与 `pcamode*.particles` 打包生成的 PCA 模型 |
| `models/mean_PCA.npy` | 推理时使用的 PCA 分数均值 |
| `models/std_PCA.npy` | 推理时使用的 PCA 分数标准差 |
| `models/mean_img.npy` | 训练集图像的整体平均值（来源于 `deepssm/torch_loaders/mean_img.npy`） |
| `models/std_img.npy` | 训练集图像的整体标准差（来源于 `deepssm/torch_loaders/std_img.npy`） |
| `models/mean_shape_template_1024.vtk` | （可选）1024 顶点的模板网格，用于网格重建 |
| `models/mean.particles` | （可选）平均形状粒子文件，用于 ShapeWorks Surface Reconstruction |

请确保这些文件放置在 `HumersDeepSSM/models/` 目录下。

### 网格重建方法

插件支持两种网格重建方法：

1. **模板变形方法**（默认）：
   - 使用 `mean_shape_template_1024.vtk` 作为模板
   - 直接用预测的粒子坐标替换模板顶点
   - 要求模板网格必须有 1024 个顶点

2. **ShapeWorks Surface Reconstruction**（可选）：
   - 如果 ShapeWorks Python API 可用，且找到 `mean.particles` 文件
   - 使用 ShapeWorks 的 Mesh Warping 方法进行更精确的重建
   - 需要 ShapeWorks 环境：`conda activate shapeworks`
   - 如果 ShapeWorks 方法不可用，会自动回退到模板变形方法

## 运行流程

1. 在 Slicer 的 “Modules” 面板中选择 `Humers DeepSSM`。
2. 在 “输入数据” 中选择待分析的 CT Volume。
3. 点击 `Run Analysis` 按钮。
4. 模块会在左侧 “分析结果” 区域显示距离与球面半径，同时在 3D 视图中生成粒子、直线与球面模型。

## 注意事项

- 预处理流程需与模型训练阶段一致，可根据实际需求调整 `DeepSSMLogic.preprocess_volume`。
- 如果环境中缺少 PyTorch 或 SimpleITK 等依赖，请先在 Slicer Python 环境中安装。
- 若需要批量运行，可借助项目根目录中的 `run_analysis.bat` 脚本。


