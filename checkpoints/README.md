# Model Checkpoints Directory

Place your trained GraphSAGE model artifacts in this directory:

- `graphsage_impact.pt`: PyTorch checkpoint containing `model_state_dict` (saved via `torch.save({"model_state_dict": model.state_dict(), ...}, "graphsage_impact.pt")`).
- `config.json`: Configuration specifying architecture dimensions and feature normalization statistics (`mean` and `std`).

When loaded, the backend automatically sets `is_loaded: true` and executes live neural impact predictions.
If absent, the system displays an informative setup message and strictly avoids generating fake predictions.
