import torch
import torch.nn as nn
import torch.nn.functional as F
from ..base_model import BaseModel
from ..modules import SetBlockWrapper, PackSequenceWrapper, SeparateFCs, SeparateBNNecks, MultiScaleHPP, ECALayer
from ..modules import MSTA, MSTA_ATW  
from einops import rearrange

class Baseline(BaseModel):

    def build_network(self, model_cfg):
        # 1. Backbone 部分
        self.Backbone = self.get_backbone(model_cfg['backbone_cfg'])
        self.Backbone = SetBlockWrapper(self.Backbone)

        # 2. MSTA 模块 (时间维度建模)
        in_c = model_cfg['backbone_cfg']['channels'][-1]
        self.MSTA1 = MSTA(in_channels=in_c, out_channels=in_c, dilation=2, flag=True)
        self.MSTA2 = MSTA_ATW(in_channels=in_c, out_channels=in_c, dilation=4, flag=True)

        # 3. Temporal Pooling 基础算子
        self.TP = PackSequenceWrapper(torch.max)

        # =========================================================
        # [核心优化]: 通道级可学习池化权重
        # 初始化为 0，sigmoid(0) = 0.5。维度 [1, C, 1, 1] 支持通道级广播
        # =========================================================
        self.pool_alpha = nn.Parameter(torch.zeros(1, in_c, 1, 1))

        # 4. ECA 通道注意力 
        self.ECA = ECALayer(channels=in_c)

        # 5. 多粒度特征映射 (HPP [1, 2, 4, 16])
        # 总分块数: 1 + 2 + 4 + 16 = 23
        self.bin_list = [1, 2, 4, 16] 
        self.HPP = MultiScaleHPP(bin_list=self.bin_list)
        total_parts = sum(self.bin_list)
        
        print(f">>> New Architecture: MSTA + Channel-wise Alpha Pooling + HHP{self.bin_list}")
        print(f">>> Total Parts Count: {total_parts}")

        
        fc_cfg = model_cfg['SeparateFCs'].copy()
        bn_cfg = model_cfg['SeparateBNNecks'].copy()
        fc_cfg['parts_num'] = total_parts
        bn_cfg['parts_num'] = total_parts
        
        self.FCs = SeparateFCs(**fc_cfg)
        self.BNNecks = SeparateBNNecks(**bn_cfg)

    def forward(self, inputs):
        ipts, labs, _, _, seqL = inputs

        sils = ipts[0]
        if len(sils.size()) == 4:
            sils = sils.unsqueeze(1)
        else:
            sils = rearrange(sils, 'n s c h w -> n c s h w')
        
        del ipts
        
        # --- 1. Backbone & Temporal Modeling ---
        outs = self.Backbone(sils)  # [n, c, s, h, w]
        outs = self.MSTA1(outs)
        outs = self.MSTA2(outs)
        
        # --- 2. Learnable Temporal Pooling Fusion ---
        tp_max = self.TP(outs, seqL, options={"dim": 2})[0] # [n, c, h, w]
        tp_avg = outs.mean(dim=2) # [n, c, h, w]
        
        # alpha = torch.sigmoid(self.pool_alpha) * 0.8 + 0.1  
        alpha = torch.sigmoid(self.pool_alpha) 
        
        outs = alpha * tp_max + (1.0 - alpha) * tp_avg  # [n, c, h, w]

        # --- 3. Attention & Mapping ---
        outs = self.ECA(outs)
        feat = self.HPP(outs)  # [n, c, 23]
        
        # --- 4. Independent Projection ---
        embed_1 = self.FCs(feat)  # [n, c, 23]
        embed_2, logits = self.BNNecks(embed_1)  # [n, c, 23]
        
        retval = {
            'training_feat': {
                'triplet': {'embeddings': embed_1, 'labels': labs},
                'softmax': {'logits': logits, 'labels': labs}
            },
            'visual_summary': {
                'image/sils': rearrange(sils, 'n c s h w -> (n s) c h w')
            },
            'inference_feat': {
                'embeddings': embed_1
            }
        }
        return retval
