import logging
import os
import sys

import qt
import slicer
from slicer.ScriptedLoadableModule import ScriptedLoadableModuleWidget
from slicer.util import VTKObservationMixin

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGIC_DIR = os.path.join(os.path.dirname(MODULE_DIR), "Logic")
if LOGIC_DIR not in sys.path:
    sys.path.append(LOGIC_DIR)

from DeepSSMLogic import DeepSSMLogic


class HumersDeepSSMWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    """UI 层：负责用户交互与结果展示。"""

    def __init__(self, parent=None):
        safe_parent = parent if parent is None or hasattr(parent, "layout") else None
        ScriptedLoadableModuleWidget.__init__(self, safe_parent)
        VTKObservationMixin.__init__(self)
        self.logic = None
        self.ui = None

    # ------------------------------------------------------------------
    # Slicer 框架钩子
    # ------------------------------------------------------------------
    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)

        ui_path = self.resourcePath("UI/HumersDeepSSM.ui")
        if not os.path.exists(ui_path):
            raise RuntimeError(f"未找到UI文件: {ui_path}")

        ui_widget = slicer.util.loadUI(ui_path)
        self.layout.addWidget(ui_widget)
        self.ui = slicer.util.childWidgetVariables(ui_widget)

        if hasattr(self.ui, "inputVolumeSelector"):
            self.ui.inputVolumeSelector.setMRMLScene(slicer.mrmlScene)
            selection_node = slicer.app.applicationLogic().GetSelectionNode()
            if selection_node:
                try:
                    current_volume_id = selection_node.GetReferenceActiveVolumeID()
                except AttributeError:
                    current_volume_id = selection_node.GetActiveVolumeID()
                if current_volume_id:
                    self.ui.inputVolumeSelector.setCurrentNodeID(current_volume_id)

        self.logic = DeepSSMLogic()

        self.ui.runButton.connect("clicked(bool)", self.onRunButton)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndCloseEvent, self.onSceneClosed)

    def cleanup(self):
        if self.logic:
            self.logic.cleanup(cleanup_all=True)
        self.removeObservers()

    # ------------------------------------------------------------------
    # UI 事件
    # ------------------------------------------------------------------
    def onRunButton(self):
        if not self.logic:
            slicer.util.errorDisplay("逻辑层尚未初始化。")
            return

        input_volume = self.ui.inputVolumeSelector.currentNode()
        if input_volume is None:
            slicer.util.warningDisplay("请选择一个CT体数据。")
            return

        # 不清理历史结果，每次运行使用唯一的节点名称，不会互相干扰
        # 如果需要清理，可以手动删除节点或调用 self.logic.cleanup(cleanup_all=True)

        slicer.app.setOverrideCursor(qt.Qt.WaitCursor)
        try:
            success = self.logic.runAnalysis(input_volume)
            if success:
                self.updateDisplay()
            else:
                slicer.util.errorDisplay("分析失败，详情请查看Python Console。")
        except Exception as exc:  # noqa: BLE001
            logging.exception("运行HumersDeepSSM分析时出现异常")
            slicer.util.errorDisplay(f"运行失败: {exc}")
        finally:
            slicer.app.restoreOverrideCursor()

    def updateDisplay(self):
        if self.logic is None:
            return
        self.ui.wtelLabel.setText(f"{self.logic.wtel:.2f}")
        self.ui.wclineLabel.setText(f"{self.logic.wcline:.2f}")
        self.ui.rcapLabel.setText(f"{self.logic.rcap:.2f}")
        self.ui.r1Label.setText(f"{self.logic.r1:.2f}")
        self.ui.r2Label.setText(f"{self.logic.r2:.2f}")
        self.ui.r3Label.setText(f"{self.logic.r3:.2f}")

    # ------------------------------------------------------------------
    # 场景事件
    # ------------------------------------------------------------------
    def onSceneClosed(self, caller=None, event=None):  # noqa: D401, ANN001, D417
        """Slicer场景关闭时自动清理所有节点。"""
        if self.logic:
            self.logic.cleanup(cleanup_all=True)

    # ------------------------------------------------------------------
    # 工具函数
    # ------------------------------------------------------------------
    def resourcePath(self, relative_path: str) -> str:
        try:
            module_dir = os.path.dirname(slicer.util.modulePath(self.moduleName))
        except AttributeError:
            module_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(module_dir, "Resources", relative_path)


