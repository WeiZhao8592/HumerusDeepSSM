"""
HumersDeepSSM
=============
在3D Slicer中集成DeepSSM肱骨远端骨骼自动化分析流程。
"""

import os
import sys

import slicer
from slicer.ScriptedLoadableModule import ScriptedLoadableModule

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGIC_DIR = os.path.join(MODULE_DIR, "Logic")
WIDGET_DIR = os.path.join(MODULE_DIR, "Widgets")
for path in (MODULE_DIR, LOGIC_DIR, WIDGET_DIR):
    if path not in sys.path:
        sys.path.append(path)

from HumersDeepSSMWidget import HumersDeepSSMWidget  # noqa: F401
from DeepSSMLogic import DeepSSMLogic  # noqa: F401  确保Slicer能够发现逻辑类


class HumersDeepSSM(ScriptedLoadableModule):
    """模块元信息配置。"""

    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "Distal Humerus Analysis"
        self.parent.categories = ["DeepSSM", "Bone Analysis"]
        self.parent.dependencies = []
        self.parent.contributors = [
            "Your Name (Institution)",
        ]
        self.parent.helpText = """
模块用于：
1. 导入肱骨远端CT体数据；
2. 使用DeepSSM模型推理预测1024个粒子点；
3. 自动显示并测量指定点间距离与球面半径。
"""
        self.parent.acknowledgementText = """
感谢ShapeWorks与3D Slicer社区提供的工具与技术支持。
"""



