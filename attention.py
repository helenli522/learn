import torch
import torch.nn as nn
import math


class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k):
        super(ScaledDotProductAttention, self).__init__()
        self.d_k = d_k
    
    def forward(self, Q, K, V, mask=None):
        # scaled dot product
        scores = torch.matmul(Q, K.transpose(-2, -1))
        scores = scores / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask==0, -1e9)

        # softmax
        attn_weights = torch.softmax(scores, dim=-1)

        # attn_weights*V
        output = torch.matmul(attn_weights, V)

        return attn_weights, output


batch_size = 2
seq_len_q = 3   # 查询序列长度（如解码器当前生成的词数）
seq_len_k = 4   # 键/值序列长度（如编码器输入长度）
d_k = 64        # Query 和 Key 的维度
d_v = 64        # Value 的维度

Q = torch.rand(batch_size, seq_len_q, d_k)
K = torch.rand(batch_size, seq_len_k, d_k)
V = torch.rand(batch_size, seq_len_k, d_v)

attention = ScaledDotProductAttention(d_k)

output, attn_weights = attention.forward(Q, K, V)
print("Output shape:", output.shape)
print("Attention weights shape:", attn_weights.shape)
