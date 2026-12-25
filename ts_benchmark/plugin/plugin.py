import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange, repeat
import torch
import torch.nn as nn


def _compute_esd(act_data):
    original_shape = act_data.shape
    feature_dim = original_shape[-1]
    if act_data.dim() > 2:
        act_data = act_data.reshape(-1, feature_dim)
    n_samples = act_data.shape[0]
    try:
        U, S, Vh = torch.linalg.svd(act_data, full_matrices=False)
        eigenvalues = S ** 2 / (n_samples - 1)
    except:
        U, S, Vh = torch.linalg.svd(act_data * 0.1, full_matrices=False)
        eigenvalues = S ** 2 / (n_samples - 1) * 100
    eigenvectors = Vh.T
    if eigenvectors.shape[1] < feature_dim:
        full_eig = torch.eye(feature_dim, device=act_data.device, dtype=act_data.dtype)
        full_eig[:, :eigenvectors.shape[1]] = eigenvectors
        eigenvectors = full_eig
        full_eigenvalues = torch.zeros(feature_dim, device=eigenvalues.device, dtype=eigenvalues.dtype)
        full_eigenvalues[:len(eigenvalues)] = eigenvalues
        eigenvalues = full_eigenvalues
    sorted_indices = torch.argsort(eigenvalues, descending=True)
    eigenvectors = eigenvectors[:, sorted_indices]
    eigenvalues = eigenvalues[sorted_indices]
    return eigenvalues, eigenvectors

class Plugin(nn.Module):
    def __init__(self, backbone=None, configs=None, model_name=None):
        super().__init__()

        self.model_name = model_name
        self.top_k = configs.plugin.top_k
        self.ablation = configs.plugin.ablation
        self.margin = 1.0
        self.n_vars = configs.enc_in
        self.gama = configs.plugin.gama
        self.eps = 0

        self.init_fm(backbone, self.model_name)
        self.model_dim, self.patch_size, self.stride, self.patch_num, self.pre_len = self.fm.get_settings()

        self.beta_proj = nn.Linear(self.model_dim, self.top_k, bias=True)
        self.v_proj = nn.Linear(self.model_dim, self.top_k, bias=True)

        self.head = nn.Linear(self.patch_num * self.model_dim, self.pre_len)
        self.lamda = nn.Parameter(torch.tensor([configs.plugin.lamda] * self.n_vars))
        self.contrastive = Embed_contrastive(alpha=0.1, margin=self.margin)
        self.register_buffer('rep_means', torch.zeros(1, self.top_k, self.model_dim))
        self.register_buffer('eigenvalues', None)
        self.register_buffer('eigenvectors', None)
        self.register_buffer('pca_components', None)
        self.register_buffer('pca_mean', None)

        self.trans = torch.nn.ModuleList([torch.nn.Linear(self.model_dim, self.model_dim, bias=True) for _ in range(self.top_k)])

        self.config = configs

    def freeze_backbone(self, model_name):
        if model_name == 'Chronos':
            for param in self.fm.pipeline.model.parameters():
                param.requires_grad = False
        else:
            for param in self.fm.parameters():
                param.requires_grad = False

    def unfreeze_backbone(self, model_name):
        if model_name == 'Chronos':
            for param in self.fm.pipeline.model.parameters():
                param.requires_grad = True
        else:
            for param in self.fm.parameters():
                param.requires_grad = True

    def init_fm(self, fm, model_name):
        self.fm = fm
        self.freeze_backbone(model_name)

    def forward(self, inputs):
        B, _, K = inputs.shape

        if self.training:
            return self.fit(inputs)

        else:
            with torch.no_grad():
                return self.detect(inputs)

    def fit(self, input):
        '''
        ts: [batch_size x seqence x n_vars]
        z: [batch_size x n_vars x num_patch x model_dim]
        out: [batch_size x forcast_len n_vars x n_vars]
        '''
        output, embedding = self.fm.detect_for_plugin(input)

        embed = embedding[-1] #shape: [batch_size x n_vars x num_patch x model_dim]
        B, T, N, D = embed.shape
        embed = embed.reshape(-1, self.model_dim)
        evals, evecs = _compute_esd(embed)

        if self.eigenvectors is None:
            self.register_buffer('eigenvalues', evals.detach())
            self.register_buffer('eigenvectors', evecs.detach())
        else:
            self.eigenvalues.copy_(evals)
            self.eigenvectors.copy_(evecs)

        beta_logit = self.beta_proj(embed)
        v_logits = self.v_proj(embed)
        beta = 2.0 * torch.sigmoid(beta_logit)  # (0, 2)
        v = torch.sigmoid(v_logits)  # (0, 1)
        eps = 1e-6
        beta = torch.clamp(beta, min=eps, max=2.0)
        v = torch.clamp(v, min=eps, max=1.0)

        embed_trans = self.normality_transformation(embed, beta, v) # [n_patches, dim, n_trans]

        self.rep_means.copy_(torch.mean(embed_trans, dim=0).t().unsqueeze(0).detach())

        loss_tc = self.contrastive(embed_trans.permute(0, 2, 1))
        new_embed = torch.mean(embed_trans, dim=-1)
        new_embed = rearrange(new_embed, '(b t n) d -> b t (n d)', b=B, t=T, n=N)
        output_plugin = self.head(new_embed)

        output_plugin = output_plugin.permute(0, 2, 1)
        output = (output_plugin * self.lamda + output * (1 - self.lamda))

        return output, self.gama * loss_tc

    def detect(self, input):
        '''
        ts: [batch_size x seqence x n_vars]
        z: [batch_size x n_vars x num_patch x model_dim]
        out: [batch_size x forcast_len n_vars x n_vars]
        '''
        output, embedding = self.fm.detect_for_plugin(input)
        embed = embedding[-1] #shape: [batch_size x n_vars x num_patch x model_dim]
        B, T, N, D = embed.shape
        embed = embed.reshape(-1, self.model_dim)

        beta_logit = self.beta_proj(embed)
        v_logits = self.v_proj(embed)
        beta = 2.0 / (1.0 + torch.exp(-beta_logit))
        v = 1.0 / (1.0 + torch.exp(-v_logits))
        embed_trans = self.normality_transformation(embed, beta, v)

        embed_trans = embed_trans.permute(0, 2, 1)
        diffs = ((embed_trans.unsqueeze(2) - self.rep_means) ** 2).sum(-1).sqrt()
        diffs_eps = self.eps * torch.ones_like(diffs)
        diffs = torch.max(diffs, diffs_eps)

        logp_sz = torch.nn.functional.log_softmax(-diffs, dim=2)
        s = -torch.diagonal(logp_sz, 0, 1, 2)
        s = s.mean(1)

        scores = s.view(B, T, N)
        scores_flat = scores.view(B, -1)
        scores, flat_indices = scores_flat.max(dim=1)

        new_embed = torch.mean(embed_trans, dim=1)
        new_embed = rearrange(new_embed, '(b t n) d -> b t (n d)', b=B, t=T, n=N)
        output_plugin = self.head(new_embed)
        output_plugin = output_plugin.permute(0, 2, 1)
        output = (output_plugin * self.lamda + output * (1 - self.lamda))

        return output, self.gama * scores

    def normality_transformation(self, embed, beta, v):
        active_vec = self.eigenvectors[:, :self.top_k] # dim*num
        embed_trans = []
        for trans_index in range(self.top_k):
            k = active_vec[:, trans_index]
            beta_trans = beta[:, trans_index].unsqueeze(-1)
            v_trans = v[:, trans_index].unsqueeze(-1)
            proj = torch.sum(k * embed, dim=-1).unsqueeze(-1)
            delta_v = v_trans - proj
            update = (beta_trans * k) * delta_v
            embed_new = embed + update
            embed_trans.append(embed_new)
        embed_trans = torch.stack(embed_trans, dim=-1) # [n_patches, dim, n_trans]
        return embed_trans


class Embed_contrastive(torch.nn.Module):
    def __init__(self, alpha=0.1, margin=1., device='cuda'):
        super(Embed_contrastive, self).__init__()
        self.ce_criterion = torch.nn.CrossEntropyLoss()
        self.alpha = alpha
        self.margin = margin
        self.device = device

    def forward(self, rep):
        means = rep.mean(0).unsqueeze(0)
        res = ((rep.unsqueeze(2) - means.unsqueeze(1)) ** 2).sum(-1).sqrt()
        pos = torch.diagonal(res, dim1=1, dim2=2)
        offset = torch.diagflat(torch.ones(rep.size(1))).unsqueeze(0).to(self.device) * 1e6
        neg = (res + offset).min(-1)[0]
        loss_tc = torch.clamp(pos + self.margin - neg, min=0).mean()
        return loss_tc