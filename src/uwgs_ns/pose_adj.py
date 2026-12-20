"""相机位姿修正的精确梯度：不改相机，改高斯。

nerfstudio CameraOptimizer 的修正形式：c2w' = [A_R·R | t + A_t]（旋转在世界系左乘，相机中心平移 A_t）。
WaterSplatting 的 project_gaussians 对 viewmat 的反向只给出平移精确、旋转忽略协方差项的近似梯度。这里用等价变换，
让梯度经 means、quats 的完整反向传回（T007 实测两种梯度几乎相同，差 < 4%，所以早期用相机路径训练的结果仍然有效）：
    用 c2w' 渲染点 X  ≡  用原相机渲染  X̃ = A_Rᵀ (X − t − A_t) + t，高斯朝向 R̃_g = A_Rᵀ R_g，
梯度经 means、quats 由 project_gaussians 的精确反向传回 A_R、A_t。
近似：介质 MLP 的输入视线方向仍用原相机旋转（差 A_R，通常 < 1°；介质随方向变化很平缓）。
"""

import torch


def rotmat_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    """3x3 -> (w,x,y,z)，可微（R 接近单位阵时数值稳定）。"""
    w = torch.sqrt(torch.clamp(1 + R[0, 0] + R[1, 1] + R[2, 2], min=1e-12)) / 2
    x = (R[2, 1] - R[1, 2]) / (4 * w)
    y = (R[0, 2] - R[2, 0]) / (4 * w)
    z = (R[1, 0] - R[0, 1]) / (4 * w)
    return torch.stack([w, x, y, z])


def quat_mul_wxyz(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a ⊗ b，a: [4]，b: [N,4]。"""
    aw, ax, ay, az = a
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


class PoseAdjMixin:
    """放在 WaterSplattingModel 前面继承。设置 self._pose_adj = (A_R[3,3], A_t[3], t[3]) 后，
    self.means / self.quats 返回变换后的值（只在 get_outputs 期间设置）。"""

    _pose_adj = None

    @property
    def means(self):
        m = self.gauss_params["means"]
        if self._pose_adj is None:
            return m
        A_R, A_t, t = self._pose_adj
        return (m - t - A_t) @ A_R + t  # 行向量形式：A_Rᵀ(X - t - A_t) + t

    @property
    def quats(self):
        q = self.gauss_params["quats"]
        if self._pose_adj is None:
            return q
        A_R = self._pose_adj[0]
        return quat_mul_wxyz(rotmat_to_quat_wxyz(A_R.T), q)

    def get_outputs_with_adj(self, camera, adj34: torch.Tensor):
        """adj34: [3,4]（A_R | A_t），与 CameraOptimizer 输出同形式。"""
        t = camera.camera_to_worlds[0, :3, 3].to(adj34)
        self._pose_adj = (adj34[:3, :3], adj34[:3, 3], t)
        try:
            return self.get_outputs(camera)
        finally:
            self._pose_adj = None


def attach_mixin(model):
    """给已加载的 WaterSplatting 模型动态加上 PoseAdjMixin（测试视角位姿对齐用）。"""
    if isinstance(model, PoseAdjMixin):
        return model
    model.__class__ = type("PoseAdj" + type(model).__name__, (PoseAdjMixin, type(model)), {})
    return model
