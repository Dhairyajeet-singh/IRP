this is the structure we need to follow


Tokenizer
   ↓
Embedding
   ↓
Positional Encoding
   ↓
┌───────────────────────────────┐
│ Transformer Block             │
│                               │
│ Multi-Head Attention          │
│       ↓                       │
│ Residual + LayerNorm          │
│       ↓                       │
│ Feed Forward Network          │
│       ↓                       │
│ Residual + LayerNorm          │
└───────────────────────────────┘
   ↓
repeat N times
   ↓
Linear projection
   ↓
Softmax / logits
   ↓
Loss
   ↓
Backpropagation
   ↓
Optimizer
   ↓
Updated parameters