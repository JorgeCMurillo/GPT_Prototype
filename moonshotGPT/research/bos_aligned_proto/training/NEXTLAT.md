# Minimal NextLat auxiliary objective

The causal trainer can optionally predict the next hidden state from the current
hidden state and the **observed** next-token embedding. It uses a two-layer
residual MLP and Smooth L1 loss at one-token horizon. The future hidden state is
detached, and transitions touching BOS, EOS, or PAD are excluded. Next-token
embeddings are also stop-gradient inputs to the predictor. The training loss is

`LM loss + nextlat_weight × next-hidden-state loss`.

The predictor starts at the persistence baseline (`h[t+1] = h[t]`) by
zero-initializing its final residual layer. Its separate logged persistence
loss makes later improvement over that baseline visible.

NextLat is disabled by default. It adds no tokens or inference-time model
layers. It does not generate future tokens without observing them. This small
version deliberately has no KL term or multi-step rollout; those should be
separate ablations only if the one-step objective gives a measurable benefit.

Use the existing training command and data arguments, adding, for example:

```bash
--nextlat_weight 0.1 \
--nextlat_learning_rate 0.0004 \
--nextlat_mlp_hidden_size 512
```

The predictor has its own AdamW parameter groups under either Moonshot AdamW or
Muon, with its own peak learning rate following the same warmup/cosine schedule.
`scalars.jsonl` records the LM loss, NextLat loss, a no-update persistence
baseline, and the number of valid transitions. Compare the predictor loss with
the persistence baseline; merely lowering the training loss does not show
better language modeling or spatial reasoning.

Each checkpoint saves the ordinary Hugging Face model plus
`nextlat_predictor.pt` and optimizer state. `--resume_from_run` restores both
and checks the NextLat settings. `--init_from_ckpt` initializes the language
model from a checkpoint but starts a fresh predictor. The NextLat option cannot
currently be combined with rho token masking, whose auxiliary-transition
selection rule has not been defined.

For an experiment, run a matched baseline with `--nextlat_weight 0` and the
same data, model, seed, token budget, and downstream evaluation. Treat EWoK or
custom spatial gains as provisional until they repeat across seeds. Hidden-state
loss and the persistence diagnostic are training checks, not downstream scores.
