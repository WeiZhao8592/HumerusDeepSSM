import logging
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import slicer
import vtk
from slicer.ScriptedLoadableModule import ScriptedLoadableModuleLogic

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
if MODULE_DIR not in sys.path:
    sys.path.append(MODULE_DIR)

try:
    import torch
except ImportError:
    torch = None

try:
    from deepssm_model import DeepSSMNet  # type: ignore[assignment]
except Exception as exc:  # noqa: BLE001
    DeepSSMNet = None
    logging.error("无法导入DeepSSM网络定义，请确认PyTorch是否正确安装。异常: %s", exc, exc_info=True)


class DeepSSMLogic(ScriptedLoadableModuleLogic):
    """
    逻辑层：完成数据预处理、模型推理、可视化与测量。
    """

    PARTICLE_COUNT = 1024
    MODEL_INPUT_SHAPE = (79, 69, 96)  # (Z, Y, X)
    
    # 新的测量指标定义
    WTEL_PAIR = (16, 1002)  # Wtel: 16点到1002点的距离
    WCLINE_PAIR = (550, 792)  # WCline: 550点到792点的距离
    RCAP_INDICES = [326, 582, 70, 934, 678, 166, 886, 54, 422, 484, 354, 566, 822, 374, 310, 996, 866, 226, 228, 740, 438, 118, 790, 950, 356, 868, 182, 534, 260, 482, 100, 612, 150, 534, 662, 420, 676, 406, 918, 726, 164, 932, 4, 694, 534, 618, 278, 22, 994, 738, 610, 98, 772, 630, 806, 742, 358, 102, 614, 838, 214, 86, 246, 502, 1014, 294]  # Rcap: 66个点拟合球面
    R1_INDICES = [271, 495, 175, 92, 623, 111, 692, 508, 892, 780, 444, 188, 588, 677, 124, 500]  # R1: 16个点拟合圆环（已删除550）
    R2_INDICES = [898, 840, 767, 399, 404, 20, 980, 468, 46, 596, 302, 174, 750, 485, 940, 32, 352, 224, 1015]  # R2: 19个点拟合圆环
    R3_INDICES = [642, 258, 831, 644, 990, 222, 94, 878, 964, 542, 798, 286, 382, 5]  # R3: 14个点拟合圆环（已删除398和766，增加382）

    def __init__(self):
        ScriptedLoadableModuleLogic.__init__(self)

        self.module_dir = self._resolve_module_dir()
        self.models_dir = os.path.join(self.module_dir, "models")

        self.model: Optional["torch.nn.Module"] = None
        self.pca_mean_shape: Optional[np.ndarray] = None
        self.pca_basis: Optional[np.ndarray] = None
        self.pca_scores_mean: Optional[np.ndarray] = None
        self.pca_scores_std: Optional[np.ndarray] = None
        self.latent_dim: Optional[int] = None
        self.image_mean: Optional[float] = None
        self.image_std: Optional[float] = None
        self.model_input_shape: Tuple[int, int, int] = self.MODEL_INPUT_SHAPE

        self.created_nodes: List[slicer.vtkMRMLNode] = []
        self.current_run_nodes: List[slicer.vtkMRMLNode] = []  # 当前运行创建的节点
        self.run_counter: int = 0  # 运行计数器，用于生成唯一节点名称
        self.current_run_suffix: str = ""  # 当前运行的后缀，用于生成唯一节点名称
        # 测量结果
        self.wtel: float = 0.0
        self.wcline: float = 0.0
        self.rcap: float = 0.0
        self.r1: float = 0.0
        self.r2: float = 0.0
        self.r3: float = 0.0
        self.markups_node: Optional["vtkMRMLMarkupsFiducialNode"] = None
        self._display_observers: List[Tuple[vtk.vtkObject, int]] = []
        self._hover_active_index: Dict[str, Optional[int]] = {}
        self.template_polydata: Optional[vtk.vtkPolyData] = None

        self.load_resources()

    # ------------------------------------------------------------------
    # 资源加载
    # ------------------------------------------------------------------
    def _resolve_module_dir(self) -> str:
        module_name = "HumersDeepSSM"
        try:
            module = getattr(slicer.modules, module_name.lower())
            return os.path.dirname(module.path)
        except Exception:  # noqa: BLE001
            # 回退：按照当前文件位置推断
            return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def load_resources(self):
        """加载模型与PCA资源。"""
        logging.info("加载HumersDeepSSM资源...")

        if torch is None:
            logging.warning("未检测到PyTorch环境，请在Slicer Python环境中安装PyTorch。")
            return

        model_path = os.path.join(self.models_dir, "final_model_ft.torch")
        ssm_path = os.path.join(self.models_dir, "ssm_model.npz")
        pca_mean_path = os.path.join(self.models_dir, "mean_PCA.npy")
        pca_std_path = os.path.join(self.models_dir, "std_PCA.npy")
        img_mean_path = os.path.join(self.models_dir, "mean_img.npy")
        img_std_path = os.path.join(self.models_dir, "std_img.npy")

        template_candidates = [
            os.path.join(self.models_dir, "mean_shape_template.vtk"),
            os.path.join(self.models_dir, "mean_shape_template_1024.vtk"),
            os.path.join(self.models_dir, "mean_shape_template.vtp"),
            os.path.join(self.models_dir, "mean_shape_template_1024.vtp"),
            os.path.join(self.models_dir, "mean_shape_template.stl"),
            os.path.join(self.models_dir, "mean_shape_template_1024.stl"),
            os.path.join(self.models_dir, "meanshape.vtk"),
            os.path.join(self.models_dir, "meanshape.vtp"),
            os.path.join(self.models_dir, "meanshape.stl"),
        ]
        self.template_polydata = None

        state_dict = None
        if os.path.exists(model_path):
            try:
                loaded_obj = torch.load(model_path, map_location=torch.device("cpu"))
                if isinstance(loaded_obj, dict):
                    state_dict = loaded_obj
                else:
                    self.model = loaded_obj
                    self.model.eval()
                logging.info("DeepSSM模型权重已加载。")
            except Exception as exc:  # noqa: BLE001
                logging.error("加载DeepSSM模型失败: %s", exc)
        else:
            logging.warning("未找到模型权重文件: %s", model_path)

        if os.path.exists(ssm_path):
            try:
                ssm_bundle = np.load(ssm_path)
                self.pca_mean_shape = ssm_bundle["mean_shape"]
                self.pca_basis = ssm_bundle["pca_basis"]
                logging.info("SSM数据加载完成。")
            except Exception as exc:  # noqa: BLE001
                logging.error("加载ssm_model.npz失败: %s", exc)
        else:
            logging.warning("未找到SSM打包文件: %s", ssm_path)

        if os.path.exists(pca_mean_path):
            self.pca_scores_mean = np.load(pca_mean_path)
            self.latent_dim = int(self.pca_scores_mean.shape[0])
        else:
            logging.warning("未找到PCA均值文件: %s", pca_mean_path)

        if os.path.exists(pca_std_path):
            self.pca_scores_std = np.load(pca_std_path)
            if self.latent_dim is None:
                self.latent_dim = int(self.pca_scores_std.shape[0])
        else:
            logging.warning("未找到PCA标准差文件: %s", pca_std_path)

        if state_dict is not None and DeepSSMNet is not None:
            inferred_latent = int(state_dict["encoder.pca_pred.linear.weight"].shape[0])
            latent_dim = self.latent_dim or inferred_latent
            num_points = int(state_dict["decoder.fc_fine.weight"].shape[0] // 3)
            self.model = DeepSSMNet(latent_dim=latent_dim, num_points=num_points)
            missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                logging.warning("加载模型权重存在不匹配: missing=%s, unexpected=%s", missing, unexpected)
            self.model.eval()
            logging.info("DeepSSM模型实例化成功。")
            if self.latent_dim is None:
                self.latent_dim = latent_dim
        elif state_dict is not None and DeepSSMNet is None:
            logging.error("检测到模型权重，但DeepSSM网络定义不可用。请确认PyTorch安装无误并重新加载模块。")

        if os.path.exists(img_mean_path):
            try:
                self.image_mean = float(np.load(img_mean_path))
            except Exception as exc:  # noqa: BLE001
                logging.error("加载图像均值失败: %s", exc)
        else:
            logging.warning("未找到图像均值文件: %s", img_mean_path)

        if os.path.exists(img_std_path):
            try:
                self.image_std = float(np.load(img_std_path))
            except Exception as exc:  # noqa: BLE001
                logging.error("加载图像标准差失败: %s", exc)
        else:
            logging.warning("未找到图像标准差文件: %s", img_std_path)

        if self.model is None:
            logging.warning("模型未成功加载，推理将不可用。")

        for candidate in template_candidates:
            if not os.path.exists(candidate):
                continue
            logging.info("尝试加载模板网格: %s", candidate)
            extension = os.path.splitext(candidate)[1].lower()
            reader: Optional[vtk.vtkAlgorithm] = None
            if extension == ".vtk":
                reader = vtk.vtkPolyDataReader()
            elif extension == ".vtp":
                reader = vtk.vtkXMLPolyDataReader()
            elif extension == ".stl":
                reader = vtk.vtkSTLReader()
            else:
                logging.warning("不支持的模板文件格式: %s", candidate)
                continue
            try:
                reader.SetFileName(candidate)
                reader.Update()
                polydata = vtk.vtkPolyData()
                polydata.ShallowCopy(reader.GetOutput())
                point_count = polydata.GetNumberOfPoints()
                
                if point_count == self.PARTICLE_COUNT:
                    # 精确匹配，优先使用
                    self.template_polydata = polydata
                    logging.info(
                        "模板网格加载成功 (%d 个点，精确匹配)，用于重建预测表面: %s",
                        point_count,
                        candidate,
                    )
                    break
                elif point_count > 0:
                    # 顶点数不匹配，但可以作为备选（使用最近邻匹配）
                    if self.template_polydata is None:
                        # 保存第一个找到的模板作为备选
                        self.template_polydata = polydata
                        logging.info(
                            "加载备选模板网格: %s (顶点数: %d，将使用最近邻匹配方法)",
                            candidate,
                            point_count,
                        )
                    else:
                        # 如果已有备选模板，选择顶点数更接近的
                        current_count = self.template_polydata.GetNumberOfPoints()
                        if abs(point_count - self.PARTICLE_COUNT) < abs(current_count - self.PARTICLE_COUNT):
                            self.template_polydata = polydata
                            logging.info(
                                "更新为更接近的备选模板: %s (顶点数: %d)",
                                candidate,
                                point_count,
                            )
            except Exception as exc:  # noqa: BLE001
                logging.error("加载模板网格失败: %s", exc)

        if self.template_polydata is None:
            logging.warning("未能加载匹配的模板网格，将跳过Mesh重建。")
        else:
            final_count = self.template_polydata.GetNumberOfPoints()
            if final_count != self.PARTICLE_COUNT:
                logging.info(
                    "将使用备选模板网格 (顶点数: %d)，通过最近邻匹配方法进行变形。",
                    final_count,
                )

        logging.info("资源加载完成。")

    # ------------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------------
    def runAnalysis(self, inputVolume: "vtkMRMLScalarVolumeNode") -> bool:  # noqa: N802
        """执行完整流程。"""
        if torch is None:
            raise RuntimeError("当前环境未安装PyTorch，无法运行DeepSSM推理。")
        if self.model is None or self.pca_mean_shape is None or self.pca_basis is None:
            raise RuntimeError("模型或SSM资源未完全加载，请检查models目录。")
        if self.pca_scores_mean is None or self.pca_scores_std is None:
            raise RuntimeError("缺少PCA均值或标准差文件，无法进行得分反标准化。")

        # 为当前运行创建唯一的节点名称
        self.run_counter += 1
        volume_name = inputVolume.GetName() if inputVolume else "Unknown"
        # 清理节点名称中的特殊字符，使其适合作为节点名称
        safe_volume_name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in volume_name)
        self.current_run_suffix = f"_{self.run_counter}_{safe_volume_name}"
        
        # 清空当前运行的节点列表
        self.current_run_nodes = []

        # ========== 步骤1: 输入数据验证 ==========
        logging.info("验证输入数据...")
        is_valid, validation_reason = self.validate_input_volume(inputVolume)
        if not is_valid:
            error_msg = f"输入数据验证失败：{validation_reason}\n\n请确保输入的是肘关节CT数据。"
            logging.error(error_msg)
            slicer.util.errorDisplay(error_msg, windowTitle="数据验证失败")
            return False
        logging.debug("输入数据验证通过：%s", validation_reason)

        # ========== 步骤2: 预处理和推理 ==========
        processed_tensor = self.preprocess_volume(inputVolume)
        predicted_pdm, pca_scores = self.run_inference(processed_tensor)
        
        # ========== 步骤3: 输出合理性检查 ==========
        logging.info("验证输出结果...")
        is_valid, confidence_score, validation_reason = self.validate_output_particles(predicted_pdm, pca_scores)
        if not is_valid:
            error_msg = f"输出合理性检查失败：{validation_reason}\n\n置信度分数：{confidence_score:.3f}\n\n可能原因：\n1. 输入数据不是肘关节CT\n2. 深度学习模型过拟合，对非训练数据也输出了结果\n3. 模型输出异常\n\n建议：请确保输入的是肘关节CT数据。"
            logging.error(error_msg)
            slicer.util.errorDisplay(error_msg, windowTitle="输出验证失败")
            return False
        logging.debug("输出合理性检查通过 (置信度: %.3f)", confidence_score)

        # ========== 步骤4: 显示结果和测量 ==========
        logging.info("显示结果并执行测量...")
        self.markups_node = self.display_results(predicted_pdm)
        self.perform_measurements(self.markups_node)
        logging.info("分析完成")
        return True

    # ------------------------------------------------------------------
    # 数据验证
    # ------------------------------------------------------------------
    def validate_input_volume(self, volume_node: "vtkMRMLScalarVolumeNode") -> Tuple[bool, str]:
        """
        验证输入CT数据是否为肘关节CT。
        
        返回:
            Tuple[bool, str]: (是否有效, 验证原因)
        """
        import SimpleITK as sitk
        import sitkUtils
        
        try:
            sitk_image = sitkUtils.PullVolumeFromSlicer(volume_node)
            
            # 1. 检查尺寸
            size = sitk_image.GetSize()
            spacing = sitk_image.GetSpacing()
            physical_size = [s * sp for s, sp in zip(size, spacing)]
            
            logging.debug("输入数据尺寸: %s, 物理尺寸: %.1f x %.1f x %.1f mm", 
                        size, physical_size[0], physical_size[1], physical_size[2])
            
            # 肘关节CT的典型物理尺寸范围（可根据实际情况调整）
            # 一般肘关节CT的物理尺寸在50-200mm范围内
            min_size = 30.0  # mm
            max_size = 300.0  # mm
            avg_physical_size = np.mean(physical_size)
            
            if avg_physical_size < min_size or avg_physical_size > max_size:
                return False, f"物理尺寸异常 (平均: {avg_physical_size:.1f}mm, 期望范围: {min_size}-{max_size}mm)"
            
            # 2. 检查HU值范围（骨骼组织通常在200-3000 HU）
            array = sitk.GetArrayFromImage(sitk_image)
            hu_min = float(np.min(array))
            hu_max = float(np.max(array))
            hu_mean = float(np.mean(array))
            hu_std = float(np.std(array))
            
            logging.debug("HU值范围: [%.1f, %.1f], 均值: %.1f, 标准差: %.1f", 
                        hu_min, hu_max, hu_mean, hu_std)
            
            # 检查是否包含骨骼组织（HU值 > 200的体素应该占一定比例）
            bone_mask = array > 200
            bone_ratio = float(np.sum(bone_mask)) / array.size
            
            logging.info("骨骼组织比例 (HU>200): %.2f%%", bone_ratio * 100)
            
            # 分级检查骨骼组织比例
            # 如果骨骼组织比例太低，可能不是骨骼CT或只包含部分区域
            if bone_ratio < 0.02:  # 低于2%，严重异常
                # 检查骨骼组织的空间分布，如果是部分区域CT，骨骼可能集中在某个区域
                bone_coords = np.where(bone_mask)
                if len(bone_coords[0]) > 0:
                    # 计算骨骼组织的空间范围
                    bone_spread = [
                        np.max(bone_coords[i]) - np.min(bone_coords[i]) 
                        for i in range(3)
                    ]
                    bone_spread_ratio = [s / size[i] if size[i] > 0 else 0.0 
                                        for i, s in enumerate(bone_spread)]
                    avg_spread_ratio = np.mean(bone_spread_ratio)
                    
                    logging.info("骨骼组织空间分布: 平均占比 %.1f%%", avg_spread_ratio * 100)
                    
                    # 如果骨骼组织集中在某个区域（符合部分区域CT的特征），允许继续但警告
                    if avg_spread_ratio > 0.3:  # 骨骼组织至少占30%的空间范围
                        logging.warning(
                            "骨骼组织比例较低 (%.1f%%) 但空间分布合理 (%.1f%%)，可能是部分区域CT。"
                            "将允许继续处理，但请确认数据完整性。",
                            bone_ratio * 100, avg_spread_ratio * 100
                        )
                        # 允许继续，但会在后续验证中降低置信度
                    else:
                        return False, (
                            f"骨骼组织比例过低 ({bone_ratio*100:.1f}%, 期望>2%) "
                            f"且空间分布异常 ({avg_spread_ratio*100:.1f}%)，可能不是骨骼CT。"
                            f"请确认输入的是完整的肘关节CT数据。"
                        )
                else:
                    return False, (
                        f"未检测到骨骼组织 (HU>200的体素为0%)，可能不是骨骼CT。"
                        f"请确认输入的是肘关节CT数据，且HU值范围正常。"
                    )
            elif bone_ratio < 0.05:  # 2-5%，警告但允许继续
                logging.warning(
                    "骨骼组织比例较低 (%.1f%%)，可能是部分区域CT或数据质量问题。"
                    "将允许继续处理，但请确认数据完整性。",
                    bone_ratio * 100
                )
            
            # 输出详细的HU值分布统计（用于诊断）
            hu_percentiles = np.percentile(array, [1, 5, 25, 50, 75, 95, 99])
            logging.debug(
                "HU值分布: 1%%=%.1f, 5%%=%.1f, 25%%=%.1f, 50%%=%.1f, 75%%=%.1f, 95%%=%.1f, 99%%=%.1f",
                *hu_percentiles
            )
            
            # 如果检测到骨骼组织，输出骨骼组织的HU值统计
            if bone_ratio > 0:
                bone_hu_values = array[bone_mask]
                bone_hu_mean = float(np.mean(bone_hu_values))
                bone_hu_std = float(np.std(bone_hu_values))
                bone_hu_min = float(np.min(bone_hu_values))
                bone_hu_max = float(np.max(bone_hu_values))
                logging.debug(
                    "骨骼组织HU值: 均值=%.1f, 标准差=%.1f, 范围=[%.1f, %.1f], 体素数=%d",
                    bone_hu_mean, bone_hu_std, bone_hu_min, bone_hu_max, len(bone_hu_values)
                )
            
            # 3. 检查体素间距是否合理（CT的典型spacing在0.3-2.0mm）
            avg_spacing = np.mean(spacing)
            if avg_spacing < 0.1 or avg_spacing > 5.0:
                return False, f"体素间距异常 (平均: {avg_spacing:.2f}mm, 期望范围: 0.1-5.0mm)"
            
            return True, f"尺寸: {size}, 物理尺寸: {avg_physical_size:.1f}mm, 骨骼比例: {bone_ratio*100:.1f}%"
            
        except Exception as exc:
            logging.error("输入数据验证时发生错误: %s", exc)
            return False, f"验证过程出错: {exc}"

    def validate_output_particles(self, point_cloud: np.ndarray, pca_scores: np.ndarray) -> Tuple[bool, float, str]:
        """
        验证输出的粒子点云是否合理。
        
        返回:
            Tuple[bool, float, str]: (是否有效, 置信度分数(0-1), 验证原因)
        """
        confidence_score = 1.0
        reasons = []
        
        # 1. 检查粒子点分布范围
        point_min = np.min(point_cloud, axis=0)
        point_max = np.max(point_cloud, axis=0)
        point_range = point_max - point_min
        point_center = np.mean(point_cloud, axis=0)
        
        logging.debug("粒子点分布范围: [%.1f, %.1f, %.1f] 到 [%.1f, %.1f, %.1f]",
                    point_min[0], point_min[1], point_min[2],
                    point_max[0], point_max[1], point_max[2])
        logging.debug("粒子点分布尺寸: %.1f x %.1f x %.1f mm",
                    point_range[0], point_range[1], point_range[2])
        
        # 肘关节的典型尺寸范围（可根据实际情况调整）
        # 一般肘关节的尺寸在30-150mm范围内
        avg_range = np.mean(point_range)
        if avg_range < 20.0 or avg_range > 200.0:
            return False, 0.0, f"粒子点分布尺寸异常 (平均: {avg_range:.1f}mm, 期望范围: 20-200mm)"
        
        reasons.append(f"分布尺寸: {avg_range:.1f}mm")
        
        # 2. 检查关键测量点的合理性（快速检查）
        try:
            # 检查Wtel距离（点16和1002）
            if len(point_cloud) > max(self.WTEL_PAIR):
                p1 = point_cloud[self.WTEL_PAIR[0]]
                p2 = point_cloud[self.WTEL_PAIR[1]]
                wtel_dist = np.linalg.norm(p2 - p1)
                
                logging.debug("Wtel距离 (快速检查): %.2f mm", wtel_dist)
                
                # 肘关节Wtel的典型范围（可根据实际情况调整）
                if wtel_dist < 20.0 or wtel_dist > 150.0:
                    confidence_score *= 0.5
                    reasons.append(f"Wtel异常: {wtel_dist:.1f}mm")
                else:
                    reasons.append(f"Wtel: {wtel_dist:.1f}mm")
        except Exception as exc:
            logging.warning("快速检查Wtel时出错: %s", exc)
        
        # 3. 检查PCA分数是否在合理范围内（使用3-sigma规则）
        if self.pca_scores_std is not None and pca_scores.shape[-1] == self.pca_scores_std.shape[0]:
            # 计算标准化后的PCA分数的异常程度
            # 标准化分数应该在[-3, 3]范围内（3-sigma规则）
            abs_scores = np.abs(pca_scores.flatten())
            max_abs_score = np.max(abs_scores)
            mean_abs_score = np.mean(abs_scores)
            
            logging.debug("PCA分数统计: 最大绝对值: %.3f, 平均绝对值: %.3f", 
                        max_abs_score, mean_abs_score)
            
            # 如果PCA分数超出3-sigma范围，降低置信度
            if max_abs_score > 5.0:  # 5-sigma，非常异常
                confidence_score *= 0.3
                reasons.append(f"PCA异常(最大: {max_abs_score:.2f})")
            elif max_abs_score > 3.0:  # 3-sigma，可能异常
                confidence_score *= 0.7
                reasons.append(f"PCA可能异常(最大: {max_abs_score:.2f})")
            else:
                reasons.append(f"PCA正常(最大: {max_abs_score:.2f})")
        
        # 4. 检查与平均形状的偏差
        if self.pca_mean_shape is not None:
            mean_shape = self.pca_mean_shape.reshape(self.PARTICLE_COUNT, 3)
            deviation = point_cloud - mean_shape
            deviation_distances = np.linalg.norm(deviation, axis=1)
            max_deviation = np.max(deviation_distances)
            mean_deviation = np.mean(deviation_distances)
            
            logging.debug("与平均形状的偏差: 最大: %.2f mm, 平均: %.2f mm",
                        max_deviation, mean_deviation)
            
            # 如果偏差过大，降低置信度
            if max_deviation > 50.0:  # 50mm，非常大
                confidence_score *= 0.4
                reasons.append(f"偏差过大(最大: {max_deviation:.1f}mm)")
            elif max_deviation > 30.0:  # 30mm，较大
                confidence_score *= 0.7
                reasons.append(f"偏差较大(最大: {max_deviation:.1f}mm)")
            else:
                reasons.append(f"偏差正常(最大: {max_deviation:.1f}mm)")
        
        # 综合判断
        is_valid = confidence_score >= 0.5  # 置信度阈值
        
        reason_str = ", ".join(reasons)
        if not is_valid:
            reason_str = f"置信度不足: {reason_str}"
        
        return is_valid, confidence_score, reason_str

    # ------------------------------------------------------------------
    # 预处理
    # ------------------------------------------------------------------
    def preprocess_volume(self, volume_node: "vtkMRMLScalarVolumeNode") -> "torch.Tensor":
        """
        将输入CT转换为模型所需的正态化体素张量。
        注意：需要与训练阶段的流程严格一致，可根据实际需求自定义。
        """
        import SimpleITK as sitk
        import sitkUtils

        logging.debug("预处理输入Volume...")

        sitk_image = sitkUtils.PullVolumeFromSlicer(volume_node)
        sitk_image = sitk.Cast(sitk_image, sitk.sitkFloat32)

        target_shape = self.model_input_shape
        target_size_xyz = np.array(
            [target_shape[2], target_shape[1], target_shape[0]],
            dtype=np.int32,
        )

        resample = sitk.ResampleImageFilter()
        resample.SetInterpolator(sitk.sitkLinear)
        resample.SetOutputDirection(sitk_image.GetDirection())
        resample.SetOutputOrigin(sitk_image.GetOrigin())
        original_size = np.array(sitk_image.GetSize(), dtype=np.float32)
        original_spacing = np.array(sitk_image.GetSpacing(), dtype=np.float32)
        new_spacing = original_spacing * (original_size / target_size_xyz)
        resample.SetOutputSpacing(new_spacing.tolist())
        resample.SetSize([int(s) for s in target_size_xyz])

        resampled = resample.Execute(sitk_image)
        volume_array = sitk.GetArrayFromImage(resampled).astype(np.float32)  # z, y, x

        volume_tensor = torch.from_numpy(volume_array)
        volume_tensor = volume_tensor.unsqueeze(0).unsqueeze(0)  # (1,1,D,H,W)

        if self.image_mean is not None and self.image_std is not None:
            volume_tensor = (volume_tensor - self.image_mean) / (self.image_std + 1e-5)
        else:
            mean = torch.mean(volume_tensor)
            std = torch.std(volume_tensor)
            volume_tensor = (volume_tensor - mean) / (std + 1e-5)

        return volume_tensor

    # ------------------------------------------------------------------
    # 推理
    # ------------------------------------------------------------------
    def run_inference(self, image_tensor: "torch.Tensor") -> Tuple[np.ndarray, np.ndarray]:
        """通过DeepSSM模型推理获得粒子点云。
        
        返回:
            Tuple[np.ndarray, np.ndarray]: (粒子点云, PCA分数)
        """
        logging.info("执行DeepSSM推理...")
        with torch.no_grad():
            outputs = self.model(image_tensor)

        if isinstance(outputs, (list, tuple)):
            standardized_scores = outputs[0]
        else:
            standardized_scores = outputs

        scores = standardized_scores.cpu().numpy()
        # 保存标准化后的分数用于验证
        standardized_scores_for_validation = scores.copy()

        # 处理维度不匹配的情况（优化：减少日志）
        if self.pca_basis is not None and scores.shape[-1] != self.pca_basis.shape[0]:
            logging.debug(
                "推理输出维度(%d)与PCA基向量数(%d)不一致，尝试匹配。",
                scores.shape[-1],
                self.pca_basis.shape[0],
            )
            if (
                self.pca_scores_mean is not None
                and self.pca_scores_std is not None
                and self.pca_scores_mean.shape[0] == scores.shape[-1]
            ):
                if self.pca_basis is not None and self.pca_basis.shape[0] != scores.shape[-1]:
                    self.pca_basis = self.pca_basis[: scores.shape[-1], :]
                    logging.debug("截取PCA基前%d行。", scores.shape[-1])
            else:
                logging.warning("PCA维度无法匹配，跳过截断。")

        # 反标准化PCA分数（优化：合并条件判断）
        if self.pca_scores_std is not None:
            if self.pca_scores_std.shape[0] == scores.shape[-1]:
                scores = scores * self.pca_scores_std
            else:
                logging.warning(
                    "PCA标准差长度(%d)与得分维度(%d)不一致，跳过反标准化。",
                    self.pca_scores_std.shape[0],
                    scores.shape[-1],
                )

        if self.pca_scores_mean is not None:
            if self.pca_scores_mean.shape[0] == scores.shape[-1]:
                scores = scores + self.pca_scores_mean
            else:
                logging.warning(
                    "PCA均值长度(%d)与得分维度(%d)不一致，跳过反均值处理。",
                    self.pca_scores_mean.shape[0],
                    scores.shape[-1],
                )

        if self.pca_basis is None or self.pca_mean_shape is None:
            raise RuntimeError("缺少PCA基础数据，无法恢复粒子云。")

        if scores.shape[-1] != self.pca_basis.shape[0]:
            raise RuntimeError(
                f"PCA得分维度({scores.shape[-1]})与基向量行数({self.pca_basis.shape[0]})不匹配，请检查资源文件。"
            )

        # 重建粒子点云（优化：使用更高效的矩阵运算）
        shape_offset = np.dot(scores, self.pca_basis)
        point_cloud_flat = self.pca_mean_shape + shape_offset.squeeze(axis=0)
        point_cloud = point_cloud_flat.reshape(self.PARTICLE_COUNT, 3)
        logging.debug("推理完成，获得粒子数：%d", point_cloud.shape[0])
        return point_cloud, standardized_scores_for_validation

    # ------------------------------------------------------------------
    # 可视化
    # ------------------------------------------------------------------
    def display_results(self, point_cloud: np.ndarray) -> "vtkMRMLMarkupsFiducialNode":
        logging.debug("在场景中显示粒子与网格结果...")
        markups_node = self._display_particles(point_cloud, "HumersDeepSSM_Particles")
        if self.template_polydata is not None:
            self._display_mesh(point_cloud, "HumersDeepSSM_Surface")
        else:
            logging.info("未加载模板拓扑，跳过网格显示。")
        return markups_node

    def _display_particles(self, point_cloud: np.ndarray, name: str) -> "vtkMRMLMarkupsFiducialNode":
        # 使用唯一的节点名称
        unique_name = name + self.current_run_suffix
        markups_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", unique_name)
        slicer.util.updateMarkupsControlPointsFromArray(markups_node, point_cloud)
        display_node = markups_node.GetDisplayNode()
        if display_node:
            try:
                display_node.SetGlyphTypeFromString("Sphere3D")
            except AttributeError:
                pass
            display_node.SetUseGlyphScale(True)
            display_node.SetGlyphScale(1.6)
            display_node.SetGlyphSize(1.6)
            if hasattr(display_node, "SetUnselectedColor"):
                display_node.SetUnselectedColor(0.2, 0.6, 0.9)
            if hasattr(display_node, "SetSelectedColor"):
                display_node.SetSelectedColor(0.9, 0.3, 0.1)
            if hasattr(display_node, "SetActiveColor"):
                display_node.SetActiveColor(1.0, 1.0, 0.0)
            display_node.SetPointLabelsVisibility(True)
            display_node.SetTextScale(4.0)
            if hasattr(display_node, "SetHandlesInteractive"):
                display_node.SetHandlesInteractive(False)

        markups_node.SetFixedNumberOfControlPoints(True)
        markups_node.SetLocked(False)
        for idx in range(markups_node.GetNumberOfControlPoints()):
            markups_node.SetNthControlPointLabel(idx, "")
            markups_node.SetNthControlPointLocked(idx, True)

        self._configure_hover_labels(markups_node)
        self.created_nodes.append(markups_node)
        self.current_run_nodes.append(markups_node)
        return markups_node

    def _display_mesh(self, point_cloud: np.ndarray, name: str) -> Optional["vtkMRMLModelNode"]:
        """
        显示重建的网格。
        
        使用模板变形方法重建网格。
        """
        if point_cloud.shape[0] != self.PARTICLE_COUNT:
            logging.warning(
                "预测点数量 %d 与期望粒子数 %d 不匹配，无法生成网格。",
                point_cloud.shape[0],
                self.PARTICLE_COUNT,
            )
            return None

        # 使用模板变形方法重建网格
        if self.template_polydata is None:
            logging.warning("未加载模板网格，无法生成表面。")
            return None
        
        logging.debug("使用模板变形方法重建网格...")
        mesh_polydata = self._deform_template_mesh(point_cloud)

        if mesh_polydata is None:
            return None

        # 在 Slicer 中显示网格，使用唯一的节点名称
        unique_name = name + self.current_run_suffix
        mesh_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", unique_name)
        mesh_node.SetAndObservePolyData(mesh_polydata)
        mesh_node.CreateDefaultDisplayNodes()
        display_node = mesh_node.GetDisplayNode()
        if display_node:
            if hasattr(display_node, "SetColor"):
                display_node.SetColor(0.9, 0.7, 0.5)
            if hasattr(display_node, "SetBackfaceCulling"):
                display_node.SetBackfaceCulling(False)
            if hasattr(display_node, "SetOpacity"):
                display_node.SetOpacity(0.6)
            if hasattr(display_node, "SetVisibility2D"):
                display_node.SetVisibility2D(True)
            elif hasattr(display_node, "SetSliceIntersectionVisibility"):
                display_node.SetSliceIntersectionVisibility(True)
            display_node.SetScalarVisibility(False)
        self.created_nodes.append(mesh_node)
        self.current_run_nodes.append(mesh_node)
        return mesh_node

    def _deform_template_mesh(self, point_cloud: np.ndarray) -> Optional[vtk.vtkPolyData]:
        """
        使用模板变形方法重建网格。
        
        支持两种模式：
        1. 如果模板顶点数 == 粒子数：直接一一对应替换（零误差）
        2. 如果模板顶点数 != 粒子数：使用最近邻匹配更新顶点（会产生误差）
        
        注意：最近邻匹配模式会产生误差，因为模板顶点会被移动到最近的粒子点位置。
        误差大小 = 模板顶点原始位置到最近粒子点的距离。
        建议使用1024顶点的模板以避免误差。
        
        增强验证：
        - 检查最近邻匹配距离是否过大（可能表示粒子点分布异常）
        - 检查mesh的几何特征是否合理
        """
        if self.template_polydata is None:
            return None
        
        template_point_count = self.template_polydata.GetNumberOfPoints()
        
        new_polydata = vtk.vtkPolyData()
        new_polydata.DeepCopy(self.template_polydata)
        points = new_polydata.GetPoints()
        
        max_matching_distance = 0.0  # 记录最大匹配距离
        
        if template_point_count == self.PARTICLE_COUNT:
            # 情况1：顶点数完全匹配，直接替换（零误差，最佳方案）
            logging.info("模板顶点数与粒子数匹配，使用直接替换方法（零误差）。")
            
            # 直接替换顶点位置（最快速的方法，完全无误差）
            for idx in range(self.PARTICLE_COUNT):
                points.SetPoint(idx, point_cloud[idx])
        else:
            # 情况2：顶点数不匹配，使用最近邻匹配
            logging.info(
                "模板顶点数 (%d) 与粒子数 (%d) 不匹配，使用最近邻匹配方法。",
                template_point_count,
                self.PARTICLE_COUNT,
            )
            
            # 获取模板顶点坐标
            template_points = np.zeros((template_point_count, 3))
            for i in range(template_point_count):
                template_points[i] = points.GetPoint(i)
            
            # 使用 KDTree 找到每个模板顶点最近的粒子
            from scipy.spatial import KDTree
            particle_tree = KDTree(point_cloud)
            distances, nearest_indices = particle_tree.query(template_points)
            
            max_matching_distance = float(np.max(distances))
            mean_matching_distance = float(np.mean(distances))
            std_matching_distance = float(np.std(distances))
            
            logging.info(
                "最近邻匹配完成 - 误差统计: 平均: %.3f mm, 最大: %.3f mm, 标准差: %.3f mm",
                mean_matching_distance,
                max_matching_distance,
                std_matching_distance,
            )
            logging.info(
                "注意：Mesh顶点位置与粒子点位置存在误差（模板顶点移动到最近粒子点）。"
                "建议使用1024顶点的模板以获得零误差。"
            )
            
            # 验证：如果最近邻匹配距离过大，说明粒子点分布异常
            # 肘关节的典型尺寸在30-150mm，如果匹配距离超过这个范围，可能有问题
            if max_matching_distance > 100.0:  # 100mm，非常大的距离
                logging.error(
                    "错误：最近邻匹配的最大距离过大 (%.3f mm)，说明粒子点分布异常，可能不是肘关节数据。",
                    max_matching_distance,
                )
                return None  # 拒绝重建mesh
            
            if mean_matching_distance > 30.0:  # 30mm，较大的平均距离
                logging.warning(
                    "警告：最近邻匹配的平均距离较大 (%.3f mm)，Mesh与粒子点的误差较大。"
                    "建议使用1024顶点的模板以获得更好的精度。",
                    mean_matching_distance,
                )
            elif mean_matching_distance > 5.0:  # 5mm，中等误差
                logging.info(
                    "提示：最近邻匹配的平均距离为 %.3f mm，Mesh与粒子点存在中等误差。"
                    "建议使用1024顶点的模板以获得零误差。",
                    mean_matching_distance,
                )
            
            # 更新模板顶点位置为最近粒子的位置
            for i in range(template_point_count):
                nearest_particle_idx = nearest_indices[i]
                points.SetPoint(i, point_cloud[nearest_particle_idx])
        
        points.Modified()
        new_polydata.Modified()
        
        # 验证：检查重建后mesh的几何特征（仅在最近邻匹配模式下，用于诊断）
        if template_point_count != self.PARTICLE_COUNT:
            try:
                bounds = new_polydata.GetBounds()
                mesh_size = [
                    bounds[1] - bounds[0],  # x范围
                    bounds[3] - bounds[2],  # y范围
                    bounds[5] - bounds[4],  # z范围
                ]
                avg_mesh_size = np.mean(mesh_size)
                
                logging.debug(
                    "重建mesh的尺寸: %.1f x %.1f x %.1f mm (平均: %.1f mm)",
                    mesh_size[0], mesh_size[1], mesh_size[2], avg_mesh_size,
                )
                
                # 如果mesh尺寸异常，发出警告
                if avg_mesh_size < 20.0 or avg_mesh_size > 200.0:
                    logging.warning(
                        "警告：重建mesh的尺寸异常 (平均: %.1f mm)，可能表示输入数据或模型输出不合理。",
                        avg_mesh_size,
                    )
            except Exception as exc:
                logging.debug("检查mesh几何特征时出错: %s", exc)
        
        return new_polydata

    # ------------------------------------------------------------------
    # 测量
    # ------------------------------------------------------------------
    def perform_measurements(self, markups_node: "vtkMRMLMarkupsFiducialNode"):
        """
        执行5个新的测量指标：
        1. Wtel: 16点到1022点的距离
        2. WCline: 550点到792点的距离
        3. Rcap: 48个点拟合球面半径
        4. R1: 15个点拟合圆环半径
        5. R2: 19个点拟合圆环半径
        """
        logging.debug("执行测量指标...")
        max_index = markups_node.GetNumberOfControlPoints() - 1

        # 验证所有索引
        all_indices = list(self.WTEL_PAIR) + list(self.WCLINE_PAIR) + self.RCAP_INDICES + self.R1_INDICES + self.R2_INDICES + self.R3_INDICES
        for idx in all_indices:
            if idx > max_index:
                raise IndexError(f"粒子索引{idx}超出范围 (0-{max_index})。")

        # ========== 1. Wtel: 16点到1002点的距离 ==========
        logging.info("测量 Wtel (16-1002)...")
        p1_wtel = np.array(markups_node.GetNthControlPointPositionWorld(self.WTEL_PAIR[0]))
        p2_wtel = np.array(markups_node.GetNthControlPointPositionWorld(self.WTEL_PAIR[1]))
        self.wtel = float(np.linalg.norm(p1_wtel - p2_wtel))
        
        # 高亮两点
        self._highlight_points(markups_node, list(self.WTEL_PAIR), (1.0, 1.0, 0.0), "Wtel")  # 黄色
        
        # 画黄色线
        unique_line_name = "Wtel_Line" + self.current_run_suffix
        line_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", unique_line_name)
        line_node.AddControlPointWorld(p1_wtel.tolist())
        line_node.AddControlPointWorld(p2_wtel.tolist())
        # 确保不显示标签和名称
        if line_node.GetNumberOfControlPoints() > 0:
            line_node.SetNthControlPointLabel(0, "")
        if line_node.GetNumberOfControlPoints() > 1:
            line_node.SetNthControlPointLabel(1, "")
        # 禁用距离测量显示
        # 尝试禁用自动测量显示（如果API可用）
        try:
            if hasattr(line_node, "GetMeasurementNames"):
                measurements = line_node.GetMeasurementNames()
                for meas_name in measurements:
                    if hasattr(line_node, "SetMeasurementVisible"):
                        line_node.SetMeasurementVisible(meas_name, False)
        except (AttributeError, TypeError):
            # API不可用，跳过
            pass
        display_node = line_node.GetDisplayNode()
        if display_node:
            display_node.SetColor(1.0, 1.0, 0.0)  # 黄色
            display_node.SetLineWidth(3.0)
            # 设置端点颜色为黄色
            if hasattr(display_node, "SetUnselectedColor"):
                display_node.SetUnselectedColor(1.0, 1.0, 0.0)  # 黄色端点
            if hasattr(display_node, "SetSelectedColor"):
                display_node.SetSelectedColor(1.0, 1.0, 0.0)  # 黄色端点
            if hasattr(display_node, "SetActiveColor"):
                display_node.SetActiveColor(1.0, 1.0, 0.0)  # 黄色端点
            display_node.SetPointLabelsVisibility(False)  # 隐藏标签
            display_node.SetTextScale(0.0)  # 设置文本大小为0，完全隐藏
            if hasattr(display_node, "SetNameVisibility"):
                display_node.SetNameVisibility(False)  # 隐藏节点名称
            if hasattr(display_node, "SetVisibility"):
                display_node.SetVisibility(True)  # 保持线可见
        self.created_nodes.append(line_node)
        self.current_run_nodes.append(line_node)
        
        # 悬浮文字（在线段中点）
        mid_point = (p1_wtel + p2_wtel) / 2
        self._create_text_annotation(mid_point, f"Wtel={self.wtel:.2f}mm", "Wtel_Text" + self.current_run_suffix)

        # ========== 2. WCline: 550点到792点的距离 ==========
        logging.info("测量 WCline (550-792)...")
        p1_wcline = np.array(markups_node.GetNthControlPointPositionWorld(self.WCLINE_PAIR[0]))
        p2_wcline = np.array(markups_node.GetNthControlPointPositionWorld(self.WCLINE_PAIR[1]))
        self.wcline = float(np.linalg.norm(p1_wcline - p2_wcline))
        
        # 高亮两点
        self._highlight_points(markups_node, list(self.WCLINE_PAIR), (1.0, 1.0, 0.0), "WCline")  # 黄色
        
        # 画黄色线
        unique_line_name = "WCline_Line" + self.current_run_suffix
        line_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", unique_line_name)
        line_node.AddControlPointWorld(p1_wcline.tolist())
        line_node.AddControlPointWorld(p2_wcline.tolist())
        # 确保不显示标签和名称
        if line_node.GetNumberOfControlPoints() > 0:
            line_node.SetNthControlPointLabel(0, "")
        if line_node.GetNumberOfControlPoints() > 1:
            line_node.SetNthControlPointLabel(1, "")
        # 禁用距离测量显示
        # 尝试禁用自动测量显示（如果API可用）
        try:
            if hasattr(line_node, "GetMeasurementNames"):
                measurements = line_node.GetMeasurementNames()
                for meas_name in measurements:
                    if hasattr(line_node, "SetMeasurementVisible"):
                        line_node.SetMeasurementVisible(meas_name, False)
        except (AttributeError, TypeError):
            # API不可用，跳过
            pass
        display_node = line_node.GetDisplayNode()
        if display_node:
            display_node.SetColor(1.0, 1.0, 0.0)  # 黄色
            display_node.SetLineWidth(3.0)
            # 设置端点颜色为黄色
            if hasattr(display_node, "SetUnselectedColor"):
                display_node.SetUnselectedColor(1.0, 1.0, 0.0)  # 黄色端点
            if hasattr(display_node, "SetSelectedColor"):
                display_node.SetSelectedColor(1.0, 1.0, 0.0)  # 黄色端点
            if hasattr(display_node, "SetActiveColor"):
                display_node.SetActiveColor(1.0, 1.0, 0.0)  # 黄色端点
            display_node.SetPointLabelsVisibility(False)  # 隐藏标签
            display_node.SetTextScale(0.0)  # 设置文本大小为0，完全隐藏
            if hasattr(display_node, "SetNameVisibility"):
                display_node.SetNameVisibility(False)  # 隐藏节点名称
            if hasattr(display_node, "SetVisibility"):
                display_node.SetVisibility(True)  # 保持线可见
        self.created_nodes.append(line_node)
        self.current_run_nodes.append(line_node)
        
        # 悬浮文字 - 向下方移动以避免与R2重合
        mid_point = (p1_wcline + p2_wcline) / 2
        # 向下偏移（Z轴负方向）
        text_pos = mid_point + np.array([0, 0, -10.0])  # 向下移动10mm
        self._create_text_annotation(text_pos, f"WCline={self.wcline:.2f}mm", "WCline_Text" + self.current_run_suffix)

        # ========== 3. Rcap: 66个点拟合球面 ==========
        logging.info("测量 Rcap (66个点拟合球面)...")
        rcap_points = np.array(
            [markups_node.GetNthControlPointPositionWorld(i) for i in self.RCAP_INDICES],
            dtype=np.float64,
        )
        rcap_radius, rcap_center = self._fit_sphere_algorithm(rcap_points)
        self.rcap = float(rcap_radius)
        
        # 高亮点（天蓝色）
        self._highlight_points(markups_node, self.RCAP_INDICES, (0.5, 0.8, 1.0), "Rcap")  # 天蓝色
        
        # 创建蓝色球面
        unique_sphere_name = "Rcap_Sphere" + self.current_run_suffix
        sphere_model = self._create_sphere_model(rcap_center, rcap_radius, unique_sphere_name, color=(0.1, 0.6, 0.9))  # 蓝色
        
        # 画半径线（天蓝色）
        # 计算从球心到第一个拟合点的方向，然后在球面上找到对应的点
        direction_to_point = rcap_points[0] - rcap_center
        direction_norm = np.linalg.norm(direction_to_point)
        if direction_norm > 1e-6:
            # 归一化方向向量
            direction_unit = direction_to_point / direction_norm
            # 在球面上找到对应的点（球心 + 半径 * 方向）
            radius_end = rcap_center + rcap_radius * direction_unit
        else:
            # 如果方向为零，使用Z轴方向
            radius_end = rcap_center + rcap_radius * np.array([0.0, 0.0, 1.0])
        unique_radius_line = "Rcap_Radius" + self.current_run_suffix
        radius_line = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", unique_radius_line)
        radius_line.AddControlPointWorld(rcap_center.tolist())
        radius_line.AddControlPointWorld(radius_end.tolist())
        # 锁定整个节点和所有控制点，防止鼠标移动
        radius_line.SetLocked(True)
        if radius_line.GetNumberOfControlPoints() > 0:
            radius_line.SetNthControlPointLocked(0, True)
            radius_line.SetNthControlPointLabel(0, "")
        if radius_line.GetNumberOfControlPoints() > 1:
            radius_line.SetNthControlPointLocked(1, True)
            radius_line.SetNthControlPointLabel(1, "")
        # 禁用距离测量显示
        # 尝试禁用自动测量显示（如果API可用）
        try:
            if hasattr(radius_line, "GetMeasurementNames"):
                measurements = radius_line.GetMeasurementNames()
                for meas_name in measurements:
                    if hasattr(radius_line, "SetMeasurementVisible"):
                        radius_line.SetMeasurementVisible(meas_name, False)
        except (AttributeError, TypeError):
            # API不可用，跳过
            pass
        display_node = radius_line.GetDisplayNode()
        if display_node:
            display_node.SetColor(0.5, 0.8, 1.0)  # 天蓝色（线段）
            display_node.SetLineWidth(2.0)
            display_node.SetPointLabelsVisibility(False)  # 隐藏标签
            display_node.SetTextScale(0.0)  # 设置文本大小为0，完全隐藏
            # 设置端点颜色为天蓝色
            if hasattr(display_node, "SetUnselectedColor"):
                display_node.SetUnselectedColor(0.5, 0.8, 1.0)  # 天蓝色端点
            if hasattr(display_node, "SetSelectedColor"):
                display_node.SetSelectedColor(0.5, 0.8, 1.0)  # 天蓝色端点
            if hasattr(display_node, "SetActiveColor"):
                display_node.SetActiveColor(0.5, 0.8, 1.0)  # 天蓝色端点
            # 禁用交互式手柄
            if hasattr(display_node, "SetHandlesInteractive"):
                display_node.SetHandlesInteractive(False)
            if hasattr(display_node, "SetNameVisibility"):
                display_node.SetNameVisibility(False)  # 隐藏节点名称
            if hasattr(display_node, "SetVisibility"):
                display_node.SetVisibility(True)  # 保持线可见
        self.created_nodes.append(radius_line)
        self.current_run_nodes.append(radius_line)
        
        # 悬浮文字（在球心上方，黄色）
        text_pos = rcap_center + np.array([0, 0, rcap_radius * 1.2])
        self._create_text_annotation(text_pos, f"Rcap={self.rcap:.2f}mm", "Rcap_Text" + self.current_run_suffix)

        # ========== 4. R1: 17个点拟合圆环 ==========
        logging.info("测量 R1 (17个点拟合圆环)...")
        
        # 验证所有索引是否有效
        max_index = markups_node.GetNumberOfControlPoints() - 1
        invalid_indices = [i for i in self.R1_INDICES if i > max_index or i < 0]
        if invalid_indices:
            raise IndexError(f"R1拟合点索引无效: {invalid_indices} (有效范围: 0-{max_index})")
        
        # 获取拟合点坐标
        r1_points_list = []
        for point_idx in self.R1_INDICES:
            try:
                pos = markups_node.GetNthControlPointPositionWorld(point_idx)
                r1_points_list.append([pos[0], pos[1], pos[2]])
            except Exception as e:
                raise ValueError(f"无法获取R1拟合点索引{point_idx}的坐标: {e}")
        
        r1_points = np.array(r1_points_list, dtype=np.float64)
        
        # 调试：输出拟合点的坐标
        logging.info("R1拟合点索引: %s", self.R1_INDICES)
        logging.info("R1拟合点数量: %d", len(r1_points))
        for idx, point_idx in enumerate(self.R1_INDICES):
            if idx < len(r1_points):
                logging.info("R1点[%d] (索引%d): (%.2f, %.2f, %.2f)", idx, point_idx, 
                            r1_points[idx][0], r1_points[idx][1], r1_points[idx][2])
        
        # 计算拟合点的质心
        r1_centroid = np.mean(r1_points, axis=0)
        logging.info("R1拟合点质心: (%.2f, %.2f, %.2f)", r1_centroid[0], r1_centroid[1], r1_centroid[2])
        
        r1_radius, r1_center, r1_normal = self._fit_circle_algorithm(r1_points)
        self.r1 = float(r1_radius)
        
        # 调试：输出拟合结果
        logging.info("R1拟合结果: 半径=%.2fmm, 圆心=(%.2f, %.2f, %.2f)", 
                    r1_radius, r1_center[0], r1_center[1], r1_center[2])
        logging.info("R1法向量: (%.3f, %.3f, %.3f)", r1_normal[0], r1_normal[1], r1_normal[2])
        
        # 验证：计算每个拟合点到圆心的距离
        for idx, point_idx in enumerate(self.R1_INDICES):
            if idx < len(r1_points):
                dist = np.linalg.norm(r1_points[idx] - r1_center)
                logging.info("R1点[%d] (索引%d) 到圆心距离: %.3fmm (半径=%.3fmm, 差值=%.3fmm)", 
                           idx, point_idx, dist, r1_radius, abs(dist - r1_radius))
        
        # 高亮点（绿色）
        self._highlight_points(markups_node, self.R1_INDICES, (0.0, 1.0, 0.0), "R1")  # 绿色
        
        # 创建绿色圆环
        unique_circle_name = "R1_Circle" + self.current_run_suffix
        circle_model = self._create_circle_model(r1_center, r1_radius, r1_normal, unique_circle_name, color=(0.0, 1.0, 0.0))
        
        # 画半径线（绿色）
        # 计算从圆心到第一个拟合点的方向，然后在圆环上找到对应的点
        direction_to_point = r1_points[0] - r1_center
        # 将方向投影到圆环平面上（减去沿法向量方向的分量）
        direction_in_plane = direction_to_point - np.dot(direction_to_point, r1_normal) * r1_normal
        direction_norm = np.linalg.norm(direction_in_plane)
        if direction_norm > 1e-6:
            # 归一化方向向量
            direction_unit = direction_in_plane / direction_norm
            # 在圆环上找到对应的点（圆心 + 半径 * 方向）
            radius_end = r1_center + r1_radius * direction_unit
        else:
            # 如果方向与法向量平行，选择一个在平面上的任意方向
            # 使用u1作为方向（从局部坐标系构建中获取）
            if abs(r1_normal[0]) < 0.9:
                u1 = np.array([1.0, 0.0, 0.0])
            else:
                u1 = np.array([0.0, 1.0, 0.0])
            u1 = u1 - np.dot(u1, r1_normal) * r1_normal
            u1 = u1 / np.linalg.norm(u1)
            radius_end = r1_center + r1_radius * u1
        unique_radius_line = "R1_Radius" + self.current_run_suffix
        radius_line = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", unique_radius_line)
        radius_line.AddControlPointWorld(r1_center.tolist())
        radius_line.AddControlPointWorld(radius_end.tolist())
        # 确保不显示标签和名称
        if radius_line.GetNumberOfControlPoints() > 0:
            radius_line.SetNthControlPointLabel(0, "")
        if radius_line.GetNumberOfControlPoints() > 1:
            radius_line.SetNthControlPointLabel(1, "")
        # 禁用距离测量显示
        # 尝试禁用自动测量显示（如果API可用）
        try:
            if hasattr(radius_line, "GetMeasurementNames"):
                measurements = radius_line.GetMeasurementNames()
                for meas_name in measurements:
                    if hasattr(radius_line, "SetMeasurementVisible"):
                        radius_line.SetMeasurementVisible(meas_name, False)
        except (AttributeError, TypeError):
            # API不可用，跳过
            pass
        display_node = radius_line.GetDisplayNode()
        if display_node:
            display_node.SetColor(0.0, 1.0, 0.0)  # 绿色（线段）
            display_node.SetLineWidth(2.0)
            # 设置端点颜色为绿色
            if hasattr(display_node, "SetUnselectedColor"):
                display_node.SetUnselectedColor(0.0, 1.0, 0.0)  # 绿色端点
            if hasattr(display_node, "SetSelectedColor"):
                display_node.SetSelectedColor(0.0, 1.0, 0.0)  # 绿色端点
            if hasattr(display_node, "SetActiveColor"):
                display_node.SetActiveColor(0.0, 1.0, 0.0)  # 绿色端点
            display_node.SetPointLabelsVisibility(False)  # 隐藏标签
            display_node.SetTextScale(0.0)  # 设置文本大小为0，完全隐藏
            if hasattr(display_node, "SetNameVisibility"):
                display_node.SetNameVisibility(False)  # 隐藏节点名称
            if hasattr(display_node, "SetVisibility"):
                display_node.SetVisibility(True)  # 保持线可见
        # 锁定半径线段，防止移动
        radius_line.SetLocked(True)
        if hasattr(radius_line, "SetNthControlPointLocked"):
            try:
                radius_line.SetNthControlPointLocked(0, True)
                radius_line.SetNthControlPointLocked(1, True)
            except Exception:
                pass
        self.created_nodes.append(radius_line)
        self.current_run_nodes.append(radius_line)
        
        # 悬浮文字（黄色）
        text_pos = r1_center + r1_normal * r1_radius * 0.5
        self._create_text_annotation(text_pos, f"R1={self.r1:.2f}mm", "R1_Text" + self.current_run_suffix)

        # ========== 5. R2: 19个点拟合圆环 ==========
        logging.info("测量 R2 (19个点拟合圆环)...")
        r2_points = np.array(
            [markups_node.GetNthControlPointPositionWorld(i) for i in self.R2_INDICES],
            dtype=np.float64,
        )
        r2_radius, r2_center, r2_normal = self._fit_circle_algorithm(r2_points)
        self.r2 = float(r2_radius)
        
        # 高亮点（粉红色）
        self._highlight_points(markups_node, self.R2_INDICES, (1.0, 0.4, 0.8), "R2")  # 粉红色
        
        # 创建粉红色圆环
        unique_circle_name = "R2_Circle" + self.current_run_suffix
        circle_model = self._create_circle_model(r2_center, r2_radius, r2_normal, unique_circle_name, color=(1.0, 0.4, 0.8))
        
        # 画半径线（粉红色）
        # 计算从圆心到第一个拟合点的方向，然后在圆环上找到对应的点
        direction_to_point = r2_points[0] - r2_center
        # 将方向投影到圆环平面上（减去沿法向量方向的分量）
        direction_in_plane = direction_to_point - np.dot(direction_to_point, r2_normal) * r2_normal
        direction_norm = np.linalg.norm(direction_in_plane)
        if direction_norm > 1e-6:
            # 归一化方向向量
            direction_unit = direction_in_plane / direction_norm
            # 在圆环上找到对应的点（圆心 + 半径 * 方向）
            radius_end = r2_center + r2_radius * direction_unit
        else:
            # 如果方向与法向量平行，选择一个在平面上的任意方向
            if abs(r2_normal[0]) < 0.9:
                u1 = np.array([1.0, 0.0, 0.0])
            else:
                u1 = np.array([0.0, 1.0, 0.0])
            u1 = u1 - np.dot(u1, r2_normal) * r2_normal
            u1 = u1 / np.linalg.norm(u1)
            radius_end = r2_center + r2_radius * u1
        unique_radius_line = "R2_Radius" + self.current_run_suffix
        radius_line = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", unique_radius_line)
        radius_line.AddControlPointWorld(r2_center.tolist())
        radius_line.AddControlPointWorld(radius_end.tolist())
        # 确保不显示标签和名称
        if radius_line.GetNumberOfControlPoints() > 0:
            radius_line.SetNthControlPointLabel(0, "")
        if radius_line.GetNumberOfControlPoints() > 1:
            radius_line.SetNthControlPointLabel(1, "")
        # 禁用距离测量显示
        # 尝试禁用自动测量显示（如果API可用）
        try:
            if hasattr(radius_line, "GetMeasurementNames"):
                measurements = radius_line.GetMeasurementNames()
                for meas_name in measurements:
                    if hasattr(radius_line, "SetMeasurementVisible"):
                        radius_line.SetMeasurementVisible(meas_name, False)
        except (AttributeError, TypeError):
            # API不可用，跳过
            pass
        display_node = radius_line.GetDisplayNode()
        if display_node:
            display_node.SetColor(1.0, 0.4, 0.8)  # 粉红色
            display_node.SetLineWidth(2.0)
            # 设置端点颜色为粉红色
            if hasattr(display_node, "SetUnselectedColor"):
                display_node.SetUnselectedColor(1.0, 0.4, 0.8)  # 粉红色端点
            if hasattr(display_node, "SetSelectedColor"):
                display_node.SetSelectedColor(1.0, 0.4, 0.8)  # 粉红色端点
            if hasattr(display_node, "SetActiveColor"):
                display_node.SetActiveColor(1.0, 0.4, 0.8)  # 粉红色端点
            display_node.SetPointLabelsVisibility(False)  # 隐藏标签
            display_node.SetTextScale(0.0)  # 设置文本大小为0，完全隐藏
            if hasattr(display_node, "SetNameVisibility"):
                display_node.SetNameVisibility(False)  # 隐藏节点名称
            if hasattr(display_node, "SetVisibility"):
                display_node.SetVisibility(True)  # 保持线可见
        # 锁定半径线段，防止移动
        radius_line.SetLocked(True)
        if hasattr(radius_line, "SetNthControlPointLocked"):
            try:
                radius_line.SetNthControlPointLocked(0, True)
                radius_line.SetNthControlPointLocked(1, True)
            except Exception:
                pass
        self.created_nodes.append(radius_line)
        self.current_run_nodes.append(radius_line)
        
        # 悬浮文字（黄色）- 向左上方移动以避免与WCline重合
        # 计算一个向左上方的偏移向量（在圆环平面上）
        if abs(r2_normal[0]) < 0.9:
            u1 = np.array([1.0, 0.0, 0.0])
        else:
            u1 = np.array([0.0, 1.0, 0.0])
        u1 = u1 - np.dot(u1, r2_normal) * r2_normal
        u1 = u1 / np.linalg.norm(u1)
        u2 = np.cross(r2_normal, u1)
        u2 = u2 / np.linalg.norm(u2)
        # 向左上方偏移（-u1方向 + u2方向，向上）
        offset = -u1 * r2_radius * 0.3 + u2 * r2_radius * 0.3
        text_pos = r2_center + r2_normal * r2_radius * 0.5 + offset
        self._create_text_annotation(text_pos, f"R2={self.r2:.2f}mm", "R2_Text" + self.current_run_suffix)

        # ========== 6. R3: 14个点拟合圆环 ==========
        logging.info("测量 R3 (14个点拟合圆环)...")
        r3_points = np.array(
            [markups_node.GetNthControlPointPositionWorld(i) for i in self.R3_INDICES],
            dtype=np.float64,
        )
        r3_radius, r3_center, r3_normal = self._fit_circle_algorithm(r3_points)
        self.r3 = float(r3_radius)
        
        # 高亮点（紫色）
        self._highlight_points(markups_node, self.R3_INDICES, (0.5, 0.0, 0.5), "R3")  # 紫色
        
        # 创建紫色圆环
        unique_circle_name = "R3_Circle" + self.current_run_suffix
        circle_model = self._create_circle_model(r3_center, r3_radius, r3_normal, unique_circle_name, color=(0.5, 0.0, 0.5))
        
        # 画半径线（紫色）
        # 计算从圆心到第一个拟合点的方向，然后在圆环上找到对应的点
        direction_to_point = r3_points[0] - r3_center
        # 将方向投影到圆环平面上（减去沿法向量方向的分量）
        direction_in_plane = direction_to_point - np.dot(direction_to_point, r3_normal) * r3_normal
        direction_norm = np.linalg.norm(direction_in_plane)
        if direction_norm > 1e-6:
            # 归一化方向向量
            direction_unit = direction_in_plane / direction_norm
            # 在圆环上找到对应的点（圆心 + 半径 * 方向）
            radius_end = r3_center + r3_radius * direction_unit
        else:
            # 如果方向与法向量平行，选择一个在平面上的任意方向
            if abs(r3_normal[0]) < 0.9:
                u1 = np.array([1.0, 0.0, 0.0])
            else:
                u1 = np.array([0.0, 1.0, 0.0])
            u1 = u1 - np.dot(u1, r3_normal) * r3_normal
            u1 = u1 / np.linalg.norm(u1)
            radius_end = r3_center + r3_radius * u1
        unique_radius_line = "R3_Radius" + self.current_run_suffix
        radius_line = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", unique_radius_line)
        radius_line.AddControlPointWorld(r3_center.tolist())
        radius_line.AddControlPointWorld(radius_end.tolist())
        # 确保不显示标签和名称
        if radius_line.GetNumberOfControlPoints() > 0:
            radius_line.SetNthControlPointLabel(0, "")
        if radius_line.GetNumberOfControlPoints() > 1:
            radius_line.SetNthControlPointLabel(1, "")
        # 禁用距离测量显示
        # 尝试禁用自动测量显示（如果API可用）
        try:
            if hasattr(radius_line, "GetMeasurementNames"):
                measurements = radius_line.GetMeasurementNames()
                for meas_name in measurements:
                    if hasattr(radius_line, "SetMeasurementVisible"):
                        radius_line.SetMeasurementVisible(meas_name, False)
        except (AttributeError, TypeError):
            # API不可用，跳过
            pass
        display_node = radius_line.GetDisplayNode()
        if display_node:
            display_node.SetColor(0.5, 0.0, 0.5)  # 紫色
            display_node.SetLineWidth(2.0)
            # 设置端点颜色为紫色
            if hasattr(display_node, "SetUnselectedColor"):
                display_node.SetUnselectedColor(0.5, 0.0, 0.5)  # 紫色端点
            if hasattr(display_node, "SetSelectedColor"):
                display_node.SetSelectedColor(0.5, 0.0, 0.5)  # 紫色端点
            if hasattr(display_node, "SetActiveColor"):
                display_node.SetActiveColor(0.5, 0.0, 0.5)  # 紫色端点
            display_node.SetPointLabelsVisibility(False)  # 隐藏标签
            display_node.SetTextScale(0.0)  # 设置文本大小为0，完全隐藏
            if hasattr(display_node, "SetNameVisibility"):
                display_node.SetNameVisibility(False)  # 隐藏节点名称
            if hasattr(display_node, "SetVisibility"):
                display_node.SetVisibility(True)  # 保持线可见
        # 锁定半径线段，防止移动
        radius_line.SetLocked(True)
        if hasattr(radius_line, "SetNthControlPointLocked"):
            try:
                radius_line.SetNthControlPointLocked(0, True)
                radius_line.SetNthControlPointLocked(1, True)
            except Exception:
                pass
        self.created_nodes.append(radius_line)
        self.current_run_nodes.append(radius_line)
        
        # 悬浮文字（黄色）
        text_pos = r3_center + r3_normal * r3_radius * 0.5
        self._create_text_annotation(text_pos, f"R3={self.r3:.2f}mm", "R3_Text" + self.current_run_suffix)
        
        logging.info("所有测量完成: Wtel=%.2f, WCline=%.2f, Rcap=%.2f, R1=%.2f, R2=%.2f, R3=%.2f", 
                    self.wtel, self.wcline, self.rcap, self.r1, self.r2, self.r3)

    # ------------------------------------------------------------------
    # 清理
    # ------------------------------------------------------------------
    def cleanup(self, cleanup_all: bool = False):
        """
        清理节点。
        
        Args:
            cleanup_all: 如果为 True，清理所有历史节点；如果为 False，只清理当前运行创建的节点
        """
        if cleanup_all:
            logging.info("清理所有历史节点...")
            nodes_to_clean = self.created_nodes
        else:
            logging.info("清理当前运行的节点...")
            nodes_to_clean = self.current_run_nodes
        
        for node in nodes_to_clean:
            if node and slicer.mrmlScene.IsNodePresent(node):
                slicer.mrmlScene.RemoveNode(node)
        
        # 从列表中移除已清理的节点
        for node in nodes_to_clean:
            if node in self.created_nodes:
                self.created_nodes.remove(node)
        
        if cleanup_all:
            self.created_nodes = []
            self.current_run_nodes = []
            self.wtel = 0.0
            self.wcline = 0.0
            self.rcap = 0.0
            self.r1 = 0.0
            self.r2 = 0.0
            self.r3 = 0.0
            self.markups_node = None
            for obj, tag in self._display_observers:
                if obj:
                    obj.RemoveObserver(tag)
            self._display_observers = []
            self._hover_active_index = {}
        else:
            # 只清理当前运行的节点列表
            self.current_run_nodes = []

    # ------------------------------------------------------------------
    # 辅助函数
    # ------------------------------------------------------------------
    def _fit_sphere_algorithm(self, points: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        使用最小二乘法拟合球面。
        返回 (半径, 球心)
        """
        if points.shape[0] < 4:
            raise ValueError("球面拟合至少需要4个点。")

        A = np.hstack((2 * points, np.ones((points.shape[0], 1))))
        f = np.sum(points**2, axis=1)
        sol, _, _, _ = np.linalg.lstsq(A, f, rcond=None)
        center = sol[:3]
        radius = np.sqrt(sol[3] + np.dot(center, center))
        return float(radius), center

    def _fit_circle_algorithm(self, points: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        使用最小二乘法拟合圆环（3D空间中的圆）。
        
        步骤：
        1. 拟合最佳平面
        2. 将点投影到平面上
        3. 在平面上拟合圆
        
        返回 (半径, 圆心, 法向量)
        """
        if points.shape[0] < 3:
            raise ValueError("圆环拟合至少需要3个点。")
        
        # 1. 拟合最佳平面（使用SVD）
        centroid = np.mean(points, axis=0)
        centered_points = points - centroid
        
        logging.info("圆拟合算法 - 输入点数: %d", points.shape[0])
        logging.info("圆拟合算法 - 质心: (%.2f, %.2f, %.2f)", centroid[0], centroid[1], centroid[2])
        
        # 使用SVD找到最佳拟合平面
        U, s, Vt = np.linalg.svd(centered_points, full_matrices=False)
        # Vt 的最后一行是最小奇异值对应的右奇异向量，即法向量
        normal = Vt[-1, :].copy()
        normal = normal / np.linalg.norm(normal)
        
        # 确保法向量方向一致性
        if normal[2] < 0:
            normal = -normal
        
        logging.info("圆拟合算法 - 法向量: (%.6f, %.6f, %.6f)", normal[0], normal[1], normal[2])
        
        # 2. 将点投影到平面上
        projected_points_centered = []
        for p in centered_points:
            proj = p - np.dot(p, normal) * normal
            projected_points_centered.append(proj)
        projected_points_centered = np.array(projected_points_centered)
        
        # 3. 建立局部坐标系（在平面上）
        if abs(normal[0]) < 0.9:
            u1 = np.array([1.0, 0.0, 0.0])
        else:
            u1 = np.array([0.0, 1.0, 0.0])
        
        u1 = u1 - np.dot(u1, normal) * normal
        u1 = u1 / np.linalg.norm(u1)
        u2 = np.cross(normal, u1)
        u2 = u2 / np.linalg.norm(u2)
        
        # 将投影点转换到局部坐标系（2D）
        local_points = np.array([[np.dot(p, u1), np.dot(p, u2)] for p in projected_points_centered])
        
        # 4. 在局部坐标系中拟合圆（使用最小二乘法）
        x = local_points[:, 0]
        y = local_points[:, 1]
        n = len(x)
        
        # 圆的方程: (x - cx)^2 + (y - cy)^2 = r^2
        # 展开: x^2 + y^2 - 2*cx*x - 2*cy*y + (cx^2 + cy^2 - r^2) = 0
        # 设 u = -2*cx, v = -2*cy, w = cx^2 + cy^2 - r^2
        # 则: x^2 + y^2 + u*x + v*y + w = 0
        z = x**2 + y**2
        A = np.column_stack([x, y, np.ones(n)])
        b = -z
        
        # 使用最小二乘法求解
        sol, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
        
        # 圆心（局部坐标系，2D）
        cx_local = -sol[0] / 2
        cy_local = -sol[1] / 2
        
        # 计算半径平方
        r_sq = sol[2] + cx_local**2 + cy_local**2
        
        # 如果r_sq为负数，使用几何方法重新计算
        if r_sq < 0:
            center_local_2d = np.array([cx_local, cy_local])
            distances = np.linalg.norm(local_points - center_local_2d, axis=1)
            radius = np.mean(distances)
            logging.info("半径平方为负数 (%.6f)，使用点到圆心的平均距离作为半径: %.2f", r_sq, radius)
        else:
            radius = np.sqrt(r_sq)
        
        # 5. 将圆心从局部坐标系转换回全局坐标系
        center_centered = cx_local * u1 + cy_local * u2
        center_global = centroid + center_centered
        
        logging.info("圆拟合算法 - 局部坐标圆心: (%.3f, %.3f)", cx_local, cy_local)
        logging.info("圆拟合算法 - 全局坐标圆心: (%.3f, %.3f, %.3f)", center_global[0], center_global[1], center_global[2])
        logging.info("圆拟合算法 - 半径: %.3fmm", radius)
        
        # 验证：计算拟合误差
        center_local_2d = np.array([cx_local, cy_local])
        distances_to_circle = np.abs(np.linalg.norm(local_points - center_local_2d, axis=1) - radius)
        mean_error = np.mean(distances_to_circle)
        max_error = np.max(distances_to_circle)
        
        logging.info("圆环拟合完成: 半径=%.2fmm, 平均拟合误差=%.3fmm, 最大误差=%.3fmm",
                    radius, mean_error, max_error)
        
        return float(radius), center_global, normal

    def _fit_circle_4points(self, points: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        专门用于4个点的圆拟合方法，使用更精确的几何算法。
        
        步骤：
        1. 使用4个点确定最佳平面
        2. 将点投影到平面上
        3. 在平面上使用精确的几何方法拟合圆
        
        返回 (半径, 圆心, 法向量)
        """
        # 1. 拟合最佳平面（使用4个点）
        # 对于4个点，使用更稳健的方法：计算所有可能的3点组合的法向量，然后平均
        centroid = np.mean(points, axis=0)
        centered_points = points - centroid
        
        # 使用SVD找到最佳拟合平面
        U, s, Vt = np.linalg.svd(centered_points, full_matrices=False)
        normal = Vt[-1, :].copy()
        normal = normal / np.linalg.norm(normal)
        
        # 确保法向量方向一致
        if normal[2] < 0:
            normal = -normal
        
        # 2. 将点投影到平面上
        projected_points_centered = []
        for p in centered_points:
            proj = p - np.dot(p, normal) * normal
            projected_points_centered.append(proj)
        projected_points_centered = np.array(projected_points_centered)
        
        # 3. 建立局部坐标系（使用更稳健的方法）
        # 选择两个正交向量作为平面基
        if abs(normal[0]) < 0.9:
            u1 = np.array([1.0, 0.0, 0.0])
        else:
            u1 = np.array([0.0, 1.0, 0.0])
        
        u1 = u1 - np.dot(u1, normal) * normal
        u1 = u1 / np.linalg.norm(u1)
        u2 = np.cross(normal, u1)
        u2 = u2 / np.linalg.norm(u2)
        
        # 将投影点转换到局部坐标系（2D）
        local_points = np.array([[np.dot(p, u1), np.dot(p, u2)] for p in projected_points_centered])
        
        # 4. 在局部坐标系中拟合圆（使用精确的几何方法）
        # 对于4个点，使用前3个点确定圆，然后使用第4个点进行验证和优化
        x = local_points[:, 0]
        y = local_points[:, 1]
        
        # 使用所有4个点进行最小二乘拟合
        # 圆的方程: (x - cx)^2 + (y - cy)^2 = r^2
        # 展开: x^2 + y^2 - 2*cx*x - 2*cy*y + (cx^2 + cy^2 - r^2) = 0
        # 设 u = -2*cx, v = -2*cy, w = cx^2 + cy^2 - r^2
        # 则: x^2 + y^2 + u*x + v*y + w = 0
        
        # 计算均值（用于数值稳定性）
        x_mean = np.mean(x)
        y_mean = np.mean(y)
        x_centered = x - x_mean
        y_centered = y - y_mean
        
        # 构建最小二乘系统
        z = x_centered**2 + y_centered**2
        A = np.column_stack([x_centered, y_centered, np.ones(4)])
        b = -z
        
        # 求解
        sol, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
        
        # 圆心（局部坐标系，2D，相对于中心化后的坐标）
        cx_centered = -sol[0] / 2
        cy_centered = -sol[1] / 2
        
        # 将圆心从中心化坐标系转换回原始坐标系
        cx_local = cx_centered + x_mean
        cy_local = cy_centered + y_mean
        
        # 计算半径：使用投影点到圆心的实际距离的平均值
        # 这是最准确的方法，确保半径反映实际点到圆心的距离
        center_local_2d = np.array([cx_local, cy_local])
        distances_to_center = np.linalg.norm(local_points - center_local_2d, axis=1)
        radius = np.mean(distances_to_center)
        
        # 记录每个点到圆心的距离，用于调试
        logging.info("4点圆拟合：各点到圆心的距离: %s", [f"{d:.3f}" for d in distances_to_center])
        logging.info("4点圆拟合：平均距离（半径）= %.3fmm, 标准差= %.3fmm", radius, np.std(distances_to_center))
        
        # 5. 将圆心从局部坐标系转换回全局坐标系
        center_centered = cx_local * u1 + cy_local * u2
        center_global = centroid + center_centered
        
        # 6. 验证
        center_local_2d = np.array([cx_local, cy_local])
        distances_to_circle = np.abs(np.linalg.norm(local_points - center_local_2d, axis=1) - radius)
        mean_error = np.mean(distances_to_circle)
        max_error = np.max(distances_to_circle)
        
        # 验证：计算原始点到圆心的距离（在3D空间中）
        distances_3d_original = np.array([np.linalg.norm(p - center_global) for p in points])
        mean_distance_3d = np.mean(distances_3d_original)
        
        # 验证：计算投影点到圆心的距离（在3D空间中）
        distances_3d_projected = np.array([np.linalg.norm(p - center_global) for p in (centroid + projected_points_centered)])
        mean_distance_3d_proj = np.mean(distances_3d_projected)
        
        center_to_plane_dist = abs(np.dot(center_centered, normal))
        
        logging.info("4点圆环拟合完成: 半径=%.2fmm, 平均拟合误差=%.3fmm, 最大误差=%.3fmm", 
                    radius, mean_error, max_error)
        logging.info("原始点到圆心距离: %s, 平均值=%.3fmm", [f"{d:.3f}" for d in distances_3d_original], mean_distance_3d)
        logging.info("投影点到圆心距离: %s, 平均值=%.3fmm", [f"{d:.3f}" for d in distances_3d_projected], mean_distance_3d_proj)
        logging.info("圆心位置: (%.2f, %.2f, %.2f), 法向量: (%.3f, %.3f, %.3f)", 
                    center_global[0], center_global[1], center_global[2],
                    normal[0], normal[1], normal[2])
        logging.info("圆心到平面距离: %.6fmm, 局部坐标: (%.3f, %.3f)", 
                    center_to_plane_dist, cx_local, cy_local)
        
        # 如果原始点到圆心的距离明显大于半径，说明点不完全共面
        # 在这种情况下，我们可以使用原始点到圆心的距离来调整半径
        radius_original = radius  # 保存原始半径
        if mean_distance_3d > radius * 1.1:  # 如果平均距离大于半径的110%
            logging.warning("警告：原始点到圆心的距离(%.3fmm)明显大于拟合半径(%.3fmm)，点可能不完全共面。", 
                          mean_distance_3d, radius)
            # 使用原始点到圆心的平均距离作为半径（这样圆环可以包含所有原始点）
            radius = mean_distance_3d
            logging.info("调整半径: %.3fmm -> %.3fmm (使用原始点到圆心的平均距离)", 
                        radius_original, radius)
        
        return float(radius), center_global, normal

    def _create_sphere_model(self, center: np.ndarray, radius: float, name: str, color: Tuple[float, float, float] = (0.1, 0.6, 0.9)):
        """
        使用VTK创建球面模型节点。
        
        Args:
            center: 球心坐标
            radius: 半径
            name: 节点名称
            color: RGB颜色 (0-1范围)
        """
        if radius <= 0:
            logging.warning("拟合球面半径非正，跳过模型创建。")
            return None

        sphere_source = vtk.vtkSphereSource()
        sphere_source.SetCenter(center.tolist())
        sphere_source.SetRadius(radius)
        sphere_source.SetPhiResolution(48)
        sphere_source.SetThetaResolution(48)
        sphere_source.Update()

        model_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", name)
        model_node.SetAndObservePolyData(sphere_source.GetOutput())

        display_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelDisplayNode")
        display_node.SetColor(color[0], color[1], color[2])
        display_node.SetOpacity(0.3)
        model_node.SetAndObserveDisplayNodeID(display_node.GetID())

        self.created_nodes.append(model_node)
        self.current_run_nodes.append(model_node)
        return model_node

    def _create_circle_model(self, center: np.ndarray, radius: float, normal: np.ndarray, name: str, color: Tuple[float, float, float] = (1.0, 0.0, 1.0)):
        """
        创建圆环模型（3D空间中的圆）。
        
        Args:
            center: 圆心坐标
            radius: 半径
            normal: 法向量（垂直于圆所在平面）
            name: 节点名称
            color: RGB颜色 (0-1范围)
        """
        if radius <= 0:
            logging.warning("拟合圆环半径非正，跳过模型创建。")
            return None
        
        # 创建圆环（使用vtkRegularPolygonSource）
        circle_source = vtk.vtkRegularPolygonSource()
        circle_source.SetNumberOfSides(64)
        circle_source.SetRadius(radius)
        circle_source.SetCenter(0, 0, 0)
        circle_source.SetNormal(0, 0, 1)  # 默认在XY平面
        circle_source.Update()
        
        # 创建变换矩阵，将圆环从XY平面变换到目标平面
        # 使用更直接的方法：构建旋转矩阵和平移向量
        
        # 目标：将Z轴(0,0,1)旋转到法向量方向
        z_axis = np.array([0.0, 0.0, 1.0])
        normal_norm = normal / np.linalg.norm(normal)
        
        # 构建旋转矩阵（使用Rodrigues旋转公式）
        # 如果法向量已经与Z轴对齐，不需要旋转
        dot_product = np.dot(z_axis, normal_norm)
        
        if abs(dot_product - 1.0) < 1e-6:
            # 法向量与Z轴完全一致，不需要旋转
            rotation_matrix = np.eye(3)
        elif abs(dot_product + 1.0) < 1e-6:
            # 法向量与Z轴完全相反，旋转180度（绕任意垂直于Z轴的轴）
            rotation_matrix = np.array([[-1.0, 0.0, 0.0],
                                        [0.0, -1.0, 0.0],
                                        [0.0, 0.0, 1.0]])
        else:
            # 使用Rodrigues旋转公式
            rotation_axis = np.cross(z_axis, normal_norm)
            rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)
            angle = np.arccos(np.clip(dot_product, -1.0, 1.0))
            
            # Rodrigues旋转公式
            K = np.array([[0, -rotation_axis[2], rotation_axis[1]],
                         [rotation_axis[2], 0, -rotation_axis[0]],
                         [-rotation_axis[1], rotation_axis[0], 0]])
            rotation_matrix = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * np.dot(K, K)
        
        # 创建VTK变换
        transform = vtk.vtkTransform()
        
        # 构建4x4齐次变换矩阵
        transform_matrix = np.eye(4)
        transform_matrix[0:3, 0:3] = rotation_matrix
        transform_matrix[0:3, 3] = center
        
        # 设置变换矩阵
        transform_matrix_vtk = vtk.vtkMatrix4x4()
        for i in range(4):
            for j in range(4):
                transform_matrix_vtk.SetElement(i, j, transform_matrix[i, j])
        transform.SetMatrix(transform_matrix_vtk)
        
        transform_filter = vtk.vtkTransformPolyDataFilter()
        transform_filter.SetInputConnection(circle_source.GetOutputPort())
        transform_filter.SetTransform(transform)
        transform_filter.Update()
        
        model_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", name)
        model_node.SetAndObservePolyData(transform_filter.GetOutput())
        
        display_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelDisplayNode")
        display_node.SetColor(color[0], color[1], color[2])
        display_node.SetOpacity(0.8)
        display_node.SetLineWidth(2.0)
        model_node.SetAndObserveDisplayNodeID(display_node.GetID())
        
        self.created_nodes.append(model_node)
        self.current_run_nodes.append(model_node)
        return model_node

    def _highlight_points(self, markups_node: "vtkMRMLMarkupsFiducialNode", indices: List[int], color: Tuple[float, float, float], highlight_name_suffix: str = ""):
        """
        高亮显示指定的点（改变颜色）。
        
        Args:
            markups_node: Markups节点
            indices: 要高亮的点索引列表
            color: RGB颜色 (0-1范围)
            highlight_name_suffix: 高亮节点名称后缀（用于区分不同的测量指标）
        """
        # 注意：Slicer的Markups节点不支持单独设置每个点的颜色
        # 我们可以通过创建额外的Markups节点来高亮显示这些点
        if not indices:
            return None
        
        # 创建高亮节点（使用唯一名称）
        if highlight_name_suffix:
            highlight_name = f"{markups_node.GetName()}_Highlight_{highlight_name_suffix}" + self.current_run_suffix
        else:
            highlight_name = f"{markups_node.GetName()}_Highlight" + self.current_run_suffix
        highlight_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", highlight_name)
        
        for idx in indices:
            if idx < markups_node.GetNumberOfControlPoints():
                pos = markups_node.GetNthControlPointPositionWorld(idx)
                highlight_node.AddControlPointWorld(pos)
        
        display_node = highlight_node.GetDisplayNode()
        if display_node:
            display_node.SetGlyphTypeFromString("Sphere3D")
            display_node.SetUseGlyphScale(True)
            display_node.SetGlyphScale(2.0)  # 高亮点稍大一些
            display_node.SetGlyphSize(2.0)
            if hasattr(display_node, "SetUnselectedColor"):
                display_node.SetUnselectedColor(color[0], color[1], color[2])
            if hasattr(display_node, "SetSelectedColor"):
                display_node.SetSelectedColor(color[0], color[1], color[2])
            display_node.SetPointLabelsVisibility(False)
        
        highlight_node.SetFixedNumberOfControlPoints(False)
        highlight_node.SetLocked(True)
        
        self.created_nodes.append(highlight_node)
        self.current_run_nodes.append(highlight_node)
        return highlight_node

    def _create_text_annotation(self, position: np.ndarray, text: str, name: str) -> Optional["vtkMRMLMarkupsFiducialNode"]:
        """
        创建3D文本标注（悬浮文字）。
        
        使用 MarkupsFiducialNode 并设置标签来显示文本。
        
        Args:
            position: 文本位置（世界坐标）
            text: 文本内容
            name: 节点名称
        """
        try:
            # 使用 MarkupsFiducialNode 来显示文本标注
            # 创建一个小的点，并设置标签为文本内容
            text_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", name)
            text_node.AddControlPointWorld(position.tolist())
            
            # 设置标签文本
            if text_node.GetNumberOfControlPoints() > 0:
                text_node.SetNthControlPointLabel(0, text)
            
            display_node = text_node.GetDisplayNode()
            if display_node:
                # 设置点的大小和颜色
                display_node.SetGlyphTypeFromString("Sphere3D")
                display_node.SetUseGlyphScale(True)
                display_node.SetGlyphScale(0.5)  # 很小的点，几乎不可见
                display_node.SetGlyphSize(0.5)
                # 设置标签可见
                display_node.SetPointLabelsVisibility(True)
                display_node.SetTextScale(5.0)  # 文字大小
                if hasattr(display_node, "SetUnselectedColor"):
                    display_node.SetUnselectedColor(1.0, 1.0, 0.0)  # 黄色文字
                if hasattr(display_node, "SetSelectedColor"):
                    display_node.SetSelectedColor(1.0, 1.0, 0.0)
                # 隐藏点的球体，只显示文字
                display_node.SetGlyphScale(0.0)
                display_node.SetGlyphSize(0.0)
            
            text_node.SetLocked(True)
            self.created_nodes.append(text_node)
            self.current_run_nodes.append(text_node)
            return text_node
        except Exception as exc:  # noqa: BLE001
            logging.warning("无法创建文本标注节点: %s", exc)
            return None

    def _configure_hover_labels(self, markups_node: "vtkMRMLMarkupsFiducialNode"):
        display_node = markups_node.GetDisplayNode()
        if not display_node:
            return

        node_id = markups_node.GetID()
        self._hover_active_index[node_id] = None

        def on_display_modified(caller, event):  # noqa: ANN001
            self._update_hover_labels(markups_node)

        tag = display_node.AddObserver(vtk.vtkCommand.ModifiedEvent, on_display_modified)
        self._display_observers.append((display_node, tag))
        self._update_hover_labels(markups_node)

    def _update_hover_labels(self, markups_node: "vtkMRMLMarkupsFiducialNode"):
        display_node = markups_node.GetDisplayNode()
        if not display_node:
            return

        try:
            component_point = slicer.vtkMRMLMarkupsDisplayNode.ComponentControlPoint
        except AttributeError:
            component_point = slicer.vtkMRMLDisplayNode.ComponentControlPoint

        active_index = -1
        if display_node.GetActiveComponentType() == component_point:
            active_index = display_node.GetActiveComponentIndex()

        node_id = markups_node.GetID()
        previous_index = self._hover_active_index.get(node_id)

        if previous_index is not None and previous_index >= 0:
            if previous_index < markups_node.GetNumberOfControlPoints():
                markups_node.SetNthControlPointLabel(previous_index, "")

        if active_index >= 0 and active_index < markups_node.GetNumberOfControlPoints():
            markups_node.SetNthControlPointLabel(active_index, str(active_index))
            self._hover_active_index[node_id] = active_index
        else:
            self._hover_active_index[node_id] = None


