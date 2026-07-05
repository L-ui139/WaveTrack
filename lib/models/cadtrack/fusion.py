import torch
import torch.nn as nn
import torch.nn.functional as F

class WaveInteraction(nn.Module):
    """
    物理波动交互算子 (Coupled Wave Dynamics)
    核心创新：将 RGB 和 Thermal 视为相互耦合的动力学系统，
    通过解析波动方程实现跨模态能量交换。
    """
    def __init__(self, dim):
        super().__init__()
        # 可学习物理参数 (标量初始化，保持物理规律的全局一致性)
        self.c = nn.Parameter(torch.tensor([0.5]))      # 波速
        self.alpha = nn.Parameter(torch.tensor([0.1]))  # 阻尼系数
        
        # 相位预测器：决定每个 Token 的震荡相位
        self.phase_gate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )
        
        # 模态对齐映射
        self.x_to_xi = nn.Linear(dim, dim)
        self.xi_to_x = nn.Linear(dim, dim)

    def forward(self, x, xi):
        # x: [B, L, 8], xi: [B, L, 8]
        
        # 1. 计算自适应相位 t
        t = self.phase_gate(x + xi)
        c_t = self.c * t
        
        # 2. 计算波动算子 (Cos & Sin)
        cos_t = torch.cos(c_t)
        
        # 数值稳定性优化：当 c 极小时，sin(ct)/c 趋于 t
        # 使用 epsilon 保护，确保在低波速下不会产生梯度爆炸
        eps = 1e-8
        sin_t = torch.sin(c_t) / (self.c + eps)
        
        # 3. 跨模态物理交互方程
        # RGB 侧：x_new = cos(ct)x + [sin(ct)/c] * (v_xi + alpha/2 * x)
        # 物理含义：RGB 模态受 T 模态的动力学引导进行位置校正
        v_xi = self.x_to_xi(xi)
        x_new = cos_t * x + sin_t * (v_xi + (self.alpha / 2.0) * x)
        
        # Thermal 侧：xi_new = cos(ct)xi - [sin(ct)/c] * v_x
        # 物理含义：T 模态吸收 RGB 的高频纹理分量
        v_x = self.xi_to_x(x)
        xi_new = cos_t * xi - sin_t * v_x
        
        return x_new, xi_new



class MCILayer(nn.Module):
    """
    物理引导的多模态交互层 (PureWave-MCI)
    """
    def __init__(self, dim):
        super().__init__()
        low_dim = 8  # Bottleneck 维度，保持计算量极低
        
        # 1. 维度压缩支路
        self.decline_x = nn.Linear(dim, low_dim)
        self.decline_xi = nn.Linear(dim, low_dim)
        
        # 2. 核心物理算子
        self.wave_op = WaveInteraction(low_dim)
        
        # 3. 特征精炼映射
        self.act = nn.GELU()
        self.fusion_refine = nn.Linear(low_dim, low_dim)
        
        # 4. 升维还原支路
        self.incline_x = nn.Linear(low_dim, dim)
        self.incline_xi = nn.Linear(low_dim, dim)
        
        # 5. LayerScale (优化点：初始化为一个极小值，有助于深层网络稳定收敛)
        self.gamma_x = nn.Parameter(1e-5 * torch.ones(dim))
        self.gamma_xi = nn.Parameter(1e-5 * torch.ones(dim))

    def forward(self, x, xi):
        # x, xi: [B, L, C] (ViT 输出的序列格式)
        
        # Step 1: 降维到低维物理空间
        x_l = self.decline_x(x)
        xi_l = self.decline_xi(xi)
        
        # Step 2: 物理波动交互 (核心干涉融合)
        x_w, xi_w = self.wave_op(x_l, xi_l)

        
        # Step 3: 非线性精炼
        x_ref = self.fusion_refine(self.act(x_w))
        xi_ref = self.fusion_refine(self.act(xi_w))
        
        # Step 4: 残差连接与升维还原
        # 加入 LayerScale 乘子，让模型自适应调整融合权重的介入时机
        x_out = x + self.gamma_x * self.incline_x(x_ref)
        xi_out = xi + self.gamma_xi * self.incline_xi(xi_ref)

        return x_out, xi_out

# 测试代码
if __name__ == "__main__":
    # 模拟 ViT 输入: Batch=2, Length=321, Dim=768
    x_rgb = torch.randn(2, 321, 768)
    x_t = torch.randn(2, 321, 768)
    
    mci = MCILayer(dim=768)
    out_rgb, out_t = mci(x_rgb, x_t)
    
    print(f"Input shape: {x_rgb.shape}")
    print(f"Output RGB shape: {out_rgb.shape}")
    print(f"Output T shape: {out_t.shape}")