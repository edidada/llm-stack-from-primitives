"""llm-stack-from-primitives: from-scratch LLM building blocks in pure Python/NumPy."""

from .attention import flash_attention, lse_reference, naive_attention, softmax
from .cleaning import clean_documents, exact_dedup, near_dedup, normalize_text, redact_pii
from .ddp import data_parallel_gradients, ring_all_reduce_mean, ring_all_reduce_sum
from .evaluation import EvalConfig, rouge_l, run_evaluation, token_f1
from .grpo import (
    clipped_surrogate_objective,
    grpo_loss,
    grpo_loss_and_grad,
    group_relative_advantages,
    k3_kl,
    train_bandit_grpo,
)
from .dify_client import DifyClient, DifyError
from .mcp_stdio import McpServer, McpStdioClient, serve_stdio
from .rag_agent import (
    AgentLoop,
    AgentResult,
    AgentStep,
    Document,
    IndexedChunk,
    KnowledgeBase,
    ModelReply,
    OpenAIChatModel,
    OpenAIEmbedder,
    RetrievedChunk,
    RuleBasedChatModel,
    ToolCall,
    ToolRegistry,
    build_rag_prompt,
    chunk_text,
    cosine_similarity,
    embed_text,
    lexical_rerank_score,
    reciprocal_rank_fusion,
    tokenize,
)
from .scaling_law import fit_joint_scaling, fit_power_law, optimal_n_d_allocation
from .tokenizer import ByteBPETokenizer, normalize_text as normalize_for_tokenizer
from .transformer import Adam, GPTConfig, MiniGPT, cross_entropy

__all__ = [
    "Adam",
    "AgentLoop",
    "AgentResult",
    "AgentStep",
    "ByteBPETokenizer",
    "DifyClient",
    "DifyError",
    "Document",
    "EvalConfig",
    "GPTConfig",
    "IndexedChunk",
    "KnowledgeBase",
    "McpServer",
    "McpStdioClient",
    "MiniGPT",
    "ModelReply",
    "OpenAIChatModel",
    "OpenAIEmbedder",
    "RetrievedChunk",
    "RuleBasedChatModel",
    "ToolCall",
    "ToolRegistry",
    "build_rag_prompt",
    "chunk_text",
    "clean_documents",
    "cosine_similarity",
    "embed_text",
    "lexical_rerank_score",
    "reciprocal_rank_fusion",
    "serve_stdio",
    "tokenize",
    "clipped_surrogate_objective",
    "cross_entropy",
    "data_parallel_gradients",
    "exact_dedup",
    "fit_joint_scaling",
    "fit_power_law",
    "flash_attention",
    "grpo_loss",
    "grpo_loss_and_grad",
    "group_relative_advantages",
    "k3_kl",
    "lse_reference",
    "naive_attention",
    "near_dedup",
    "normalize_for_tokenizer",
    "normalize_text",
    "optimal_n_d_allocation",
    "redact_pii",
    "ring_all_reduce_mean",
    "ring_all_reduce_sum",
    "rouge_l",
    "run_evaluation",
    "softmax",
    "token_f1",
    "train_bandit_grpo",
    "__version__",
]

__version__ = "0.1.0"