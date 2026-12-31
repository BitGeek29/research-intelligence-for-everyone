# Usage
```python
from hdc_dac_tool import HybridHDCDACAgent

# Instantiate with your existing model
model = UnifiedLoopedMoE(CFG, max_loops=8, bptt_steps=BPTT_STEPS).to(DEVICE)
agent = HybridHDCDACAgent(model, hv_dim=4096, max_episodes=512, device=DEVICE)

# Run a cognitive step
prompt = torch.randint(0, CFG["vocab_size"] - 2, (1, 16), device=DEVICE)
out = agent.step(prompt, max_new_tokens=16, max_loops=3, store_memory=True)

print("Hindbrain entropy :", round(out["hindbrain"]["entropy"], 3))
print("Loops selected    :", out["cerebrum"]["n_loops_used"])
print("HDC memory scores :", out["hippocampus"]["scores"])
print("Generated tokens  :", out["cerebrum"]["tokens"])
print("Memory size       :", out["consolidate"]["memory_size"])
```