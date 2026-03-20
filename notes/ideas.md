# Ideas

## First-pass hypotheses
- Eval-only gains may be the cheapest early wins locally:
  - document-isolated evaluation
  - sliding-window scoring
  - TTT hyperparameter sweeps
- Compression-aware gains matter:
  - fp16 tied embedding export
  - layerwise mixed precision
  - keep-float pattern tuning
- Training-side candidates worth structured follow-up:
  - 10 layers with lower learning rates
  - Muon weight decay
  - warmdown tuning
  - longer train or eval sequence lengths if memory allows

## Genesis-v1 rules
- One change family per branch.
- Put new behavior behind env flags when practical.
- Compare against both the root script and the closest record snapshot.
- Log size delta, runtime delta, and eval delta together.
