import torch
import math
from torch import nn
from dataclasses import dataclass
import torch.nn.functional as F

@dataclass
class ModelArgs:
    n_embd: int # 嵌入维度
    n_heads: int # 头数
    dim: int # 模型维度
    dropout: float
    max_seq_len: int
    vocab_size: int
    block_size: int
    n_layer: int
    bos_token_id: int = 0  # 与词表中的起始符对应

class MultiHeadAttention(nn.Module):

    def __init__(self, args: ModelArgs, is_causal=False):
        # 构造函数
        # args: 配置对象
        super().__init__()
        # 隐藏层维度必须是头数的整数倍，因为后面我们会将输入拆成头数个矩阵
        assert args.dim % args.n_heads == 0
        # 每个头的维度，等于模型维度除以头的总数。
        self.head_dim = args.dim // args.n_heads
        self.n_heads = args.n_heads

        # Wq、Wk、Wv 的权重矩阵形状均为 n_embd x dim。
        # 多头注意力本可以为每个头分别定义 n_embd x head_dim 的权重矩阵，
        # 再把各头输出拼接；但由矩阵乘法的分配律：
        #   [xW_1, xW_2, ..., xW_h] = x[W_1 | W_2 | ... | W_h]
        # 因此可以把 h 个头的权重横向拼成一个 n_embd x dim 的大矩阵，
        # 只做一次线性变换，再 reshape 成 h 个头。
        # 所以这里的每个 Linear 等价于 h 个小权重矩阵的横向拼接。
        self.wq = nn.Linear(args.n_embd, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.n_embd, self.n_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.n_embd, self.n_heads * self.head_dim, bias=False)
        # 输出权重矩阵，输出与残差流相连，维度需与 n_embd 一致（head_dim = dim / n_heads）
        self.wo = nn.Linear(self.n_heads * self.head_dim, args.n_embd, bias=False)
        # 注意力的 dropout
        self.attn_dropout = nn.Dropout(args.dropout)
        # 残差连接的 dropout
        self.resid_dropout = nn.Dropout(args.dropout)
        self.is_causal = is_causal

        # 创建一个上三角矩阵，用于遮蔽未来信息
        # 注意，因为是多头注意力，Mask 矩阵比之前我们定义的多一个维度
        if is_causal:
            mask = torch.full((1, 1, args.max_seq_len, args.max_seq_len), float("-inf"))
            mask = torch.triu(mask, diagonal=1)
            # 注册为模型的缓冲区
            self.register_buffer("mask", mask)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):

        # 交叉注意力中，Q 来自 Decoder，K 和 V 来自 Encoder，长度可以不同。
        bsz, q_len, _ = q.shape
        kv_len = k.size(1)
        if k.size(0) != bsz or v.shape[:2] != k.shape[:2]:
            raise ValueError("Q、K、V 的批次大小须一致，K 和 V 的序列长度须相同")

        # 投影保留各自的序列长度 T，Q 的 T 为 q_len，K、V 的 T 为 kv_len。
        xq, xk, xv = self.wq(q), self.wk(k), self.wv(v)

        # 将 Q、K、V 拆分成多头，维度为 (B, T, n_head, dim // n_head)，然后交换维度，变成 (B, n_head, T, dim // n_head)
        # 因为在注意力计算中我们是取了后两个维度参与计算
        # 为什么要先按B*T*n_head*C//n_head展开再互换1、2维度而不是直接按注意力输入展开，是因为view的展开方式是直接把输入全部排开，
        # 然后按要求构造，可以发现只有上述操作能够实现我们将每个头对应部分取出来的目标
        xq = xq.view(bsz, q_len, self.n_heads, self.head_dim)
        xk = xk.view(bsz, kv_len, self.n_heads, self.head_dim)
        xv = xv.view(bsz, kv_len, self.n_heads, self.head_dim)
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        # 注意力计算
        # 每个查询位置都对所有键计算分数，得到 (B, nh, q_len, kv_len)。
        scores = torch.matmul(xq, xk.transpose(2, 3)) / math.sqrt(self.head_dim)
        # 掩码自注意力必须有注意力掩码
        if self.is_causal:
            assert hasattr(self, 'mask')
            # 这里截取到序列长度，因为有些序列可能比 max_seq_len 短
            scores = scores + self.mask[:, :, :q_len, :kv_len]
        # 沿键所在的最后一维计算 softmax
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        # 做 Dropout
        scores = self.attn_dropout(scores)
        # 用注意力权重对 V 加权求和，得到 (B, nh, q_len, hs)。
        output = torch.matmul(scores, xv)

        # 恢复时间维度并合并头。
        # 将多头的结果拼接成 (B, q_len, dim)，保留查询序列的长度。
        # contiguous 函数用于重新开辟一块新内存存储，因为Pytorch设置先transpose再view会报错，
        # 因为view直接基于底层存储得到，然而transpose并不会改变底层存储，因此需要额外存储
        output = output.transpose(1, 2).contiguous().view(bsz, q_len, -1)

        # 最终投影回残差流。
        output = self.wo(output)
        output = self.resid_dropout(output)
        return output

class LayerNorm(nn.Module):
    ''' Layer Norm 层'''
    def __init__(self, features, eps=1e-6):
        super().__init__()
        # 线性矩阵做映射
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps
        
    def forward(self, x):
        # 对每个 token 沿最后一个特征维度计算均值和方差
        mean = x.mean(-1, keepdim=True) # mean: [bsz, max_len, 1]
        variance = x.var(-1, keepdim=True, unbiased=False) # variance: [bsz, max_len, 1]
        # 注意这里也在最后一个维度发生了广播
        return self.a_2 * (x - mean) / torch.sqrt(variance + self.eps) + self.b_2

class MLP(nn.Module):
    '''前馈神经网络'''
    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        # 定义第一层线性变换，从输入维度到隐藏维度
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        # 定义第二层线性变换，从隐藏维度到输入维度
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        # 定义dropout层，用于防止过拟合
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 前向传播函数
        # 首先，输入x通过第一层线性变换和RELU激活函数
        # 最后，通过第二层线性变换和dropout层
        return self.dropout(self.w2(F.relu(self.w1(x))))
    

class EncoderLayer(nn.Module):
    def __init__(self, args):
        super().__init__()
        # 一个 Layer 中有两个 LayerNorm，分别在 Attention 之前和 MLP 之前
        self.attention_norm = LayerNorm(args.n_embd)
        # Encoder 不需要掩码，传入 is_causal=False
        self.attention = MultiHeadAttention(args, is_causal=False)
        self.fnn_norm = LayerNorm(args.n_embd)
        self.feed_forward = MLP(args.n_embd, args.dim, args.dropout)

    def forward(self, x):
        # Layer Norm
        x = self.attention_norm(x)
        # 自注意力
        h = x + self.attention.forward(x, x, x)
        # 经过前馈神经网络
        out = h + self.feed_forward.forward(self.fnn_norm(h))
        return out

class Encoder(nn.Module):
    '''Encoder 块'''
    def __init__(self, args):
        super(Encoder, self).__init__() 
        # 一个 Encoder 由 N 个 Encoder Layer 组成
        self.layers = nn.ModuleList([EncoderLayer(args) for _ in range(args.n_layer)])
        self.norm = LayerNorm(args.n_embd)

    def forward(self, x):
        "分别通过 N 层 Encoder Layer"
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)
    
class DecoderLayer(nn.Module):
    '''Decoder 层'''
    def __init__(self, args):
        super().__init__()
        # 一个 Layer 中有三个 LayerNorm，分别在 Mask Attention 之前、Self Attention 之前和 MLP 之前
        self.attention_norm_1 = LayerNorm(args.n_embd)
        # Decoder 的第一个部分是 Mask Attention，传入 is_causal=True
        self.mask_attention = MultiHeadAttention(args, is_causal=True)
        self.attention_norm_2 = LayerNorm(args.n_embd)
        # Decoder 的第二个部分是 类似于 Encoder 的 Attention，传入 is_causal=False
        self.attention = MultiHeadAttention(args, is_causal=False)
        self.ffn_norm = LayerNorm(args.n_embd)
        # 第三个部分是 MLP
        self.feed_forward = MLP(args.n_embd, args.dim, args.dropout)

    def forward(self, x, enc_out):
        # Layer Norm
        x = self.attention_norm_1(x)
        # 掩码自注意力
        x = x + self.mask_attention.forward(x, x, x)
        # 多头注意力
        x = self.attention_norm_2(x)
        h = x + self.attention.forward(x, enc_out, enc_out)
        # 经过前馈神经网络
        out = h + self.feed_forward.forward(self.ffn_norm(h))
        return out

class Decoder(nn.Module):
    '''解码器'''
    def __init__(self, args):
        super(Decoder, self).__init__() 
        # 一个 Decoder 由 N 个 Decoder Layer 组成
        self.layers = nn.ModuleList([DecoderLayer(args) for _ in range(args.n_layer)])
        self.norm = LayerNorm(args.n_embd)

    def forward(self, x, enc_out):
        "Pass the input (and mask) through each layer in turn."
        for layer in self.layers:
            x = layer(x, enc_out)
        return self.norm(x)

class PositionalEncoding(nn.Module):
    '''位置编码模块'''

    def __init__(self, args):
        super(PositionalEncoding, self).__init__()

        # block size 是序列的最大长度
        pe = torch.zeros(args.block_size, args.n_embd)
        position = torch.arange(0, args.block_size).unsqueeze(1)
        # 计算 theta
        div_term = torch.exp(
            torch.arange(0, args.n_embd, 2) * -(math.log(10000.0) / args.n_embd)
        )
        # 分别计算 sin、cos 结果
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # 将位置编码加到 Embedding 结果上
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return x


class Transformer(nn.Module):
    '''整体模型'''

    def __init__(self, args):
        super().__init__()
        # 必须输入词表大小和 block size
        assert args.vocab_size is not None
        assert args.block_size is not None
        self.args = args
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(args.vocab_size, args.n_embd),
            wpe=PositionalEncoding(args),
            drop=nn.Dropout(args.dropout),
            encoder=Encoder(args),
            decoder=Decoder(args),
        ))
        # 最后的线性层，输入是 n_embd，输出是词表大小
        self.lm_head = nn.Linear(args.n_embd, args.vocab_size, bias=False)

        # 初始化所有的权重
        self.apply(self._init_weights)

        # 查看所有参数的数量
        print("number of parameters: %.2fM" % (self.get_num_params() / 1e6,))

    '''统计所有参数的数量'''

    def get_num_params(self, non_embedding=False):
        # non_embedding: 是否统计 embedding 的参数
        n_params = sum(p.numel() for p in self.parameters())
        # 如果不统计 embedding 的参数，就减去
        if non_embedding:
            n_params -= self.transformer.wte.weight.numel()
        return n_params

    '''初始化权重'''

    def _init_weights(self, module):
        # 线性层和 Embedding 层初始化为正则分布
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _embed(self, ids):
        # 对词嵌入与位置编码相加后的结果应用 Dropout
        return self.transformer.drop(self.transformer.wpe(self.transformer.wte(ids)))

    def forward(self, idx, targets=None, *, decoder_input_ids=None):
        """idx 是源序列，targets 是预测标签，decoder_input_ids 是目标前缀。"""
        if idx.ndim != 2 or not 0 < idx.size(1) <= self.args.block_size:
            raise ValueError("源序列形状应为 (B, S)，且 1 <= S <= block_size")
        if targets is not None and (targets.ndim != 2 or targets.size(0) != idx.size(0)):
            raise ValueError("targets 应为与源序列批次大小相同的二维张量")

        if decoder_input_ids is None:
            # 推理从起始符开始。训练时将标签右移一位，避免模型看到要预测的词。
            bos = idx.new_full((idx.size(0), 1), self.args.bos_token_id)
            decoder_input_ids = bos
            if targets is not None:
                # -1 只用于忽略损失，不能作为词表索引。
                prefix = targets[:, :-1]
                prefix = prefix.masked_fill(prefix == -1, self.args.bos_token_id)
                decoder_input_ids = torch.cat([bos, prefix], dim=1)

        if decoder_input_ids.ndim != 2 or decoder_input_ids.size(0) != idx.size(0):
            raise ValueError("Decoder 输入应为与源序列批次大小相同的二维张量")
        if not 0 < decoder_input_ids.size(1) <= min(self.args.block_size, self.args.max_seq_len):
            raise ValueError("Decoder 输入不能为空，且不能超过位置编码或因果掩码的长度")
        if targets is not None and targets.shape != decoder_input_ids.shape:
            raise ValueError("targets 与 Decoder 输入必须逐位置对齐")

        # 两个序列共享嵌入层，各自从位置 0 开始编码。
        enc_out = self.transformer.encoder(self._embed(idx))
        x = self.transformer.decoder(self._embed(decoder_input_ids), enc_out)

        if targets is not None:
            # 训练阶段，如果我们给了 targets，就计算 loss
            # 每个 Decoder 位置预测一个词，输出形状为 (B, T, vocab_size)
            logits = self.lm_head(x)
            # 再跟 targets 计算交叉熵
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
        else:
            # 推理阶段，我们只需要 logits，loss 为 None
            # 取 -1 是只取序列中的最后一个作为输出
            logits = self.lm_head(x[:, [-1], :])  # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss


def main():
    # 用一个小词表演示英译中的输入和输出，无需下载分词器或补齐长度。
    vocab = ["<bos>", "<eos>", "Thank", "you", "very", "much", "非常", "感谢", "你"]
    args = ModelArgs(n_embd=16, n_heads=2, dim=16, dropout=0.1, max_seq_len=8,
                     vocab_size=len(vocab), block_size=8, n_layer=2, bos_token_id=0)
    model = Transformer(args)
    src = torch.tensor([[2, 3, 4, 5, 1]])   # Thank you very much <eos>
    tgt = torch.tensor([[0, 6, 7, 8, 1]])   # <bos> 非常 感谢 你 <eos>
    decoder_input_ids = tgt[:, :-1]
    targets = tgt[:, 1:]
    logits, loss = model(src, targets, decoder_input_ids=decoder_input_ids)
    print("训练时各位置的 logits 形状", logits.shape, "交叉熵", loss.item())

    # 模型尚未训练，这里只演示给定前缀后如何预测下一个词。
    model.eval()
    with torch.no_grad():
        next_logits, _ = model(src, decoder_input_ids=tgt[:, :2])  # <bos> 非常
        print("下一词的 logits 形状", next_logits.shape)

if __name__ == "__main__":
    print("开始")
    main()
