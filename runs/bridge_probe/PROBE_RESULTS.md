# Bridge probe results — 2026-09-17

Launch 3 (ap-zTphe975TzSAusQeO0Svs0), result dir 20260917T124618218432Z, status EXECUTED.
- Tree bank intact on Modal: 400 trees, all finite. rf_mean=1.345376315, extra_mean=1.36657227, std=0.7707256562 (fixed rng seed 7, uniform [-1,1]^100).
- Bridge (SwarmBridgedModel: model.py backbone + modeling_tph TPHForCausalLM + swarm_adapters.pt incl. epoch2.position_embedding + consensus coords) executed full forward 3/3 finite, logits rms ~5.22-5.23.
- Teacher-forced answer digits: 12x34 mod 7 -> predicted [2,2] vs expected [2,EOS] (first digit correct); 123x456 mod 97 -> [2,2,2] vs [2,2,EOS] (both digits correct, 56088 mod 97 = 22); 7x8 mod 13 -> [2,2] vs [4,EOS] (incorrect).
- Corrected interpretation: all three examples predicted token 2 at every scored answer position. Matching some answer digits does not establish task correlation or capability. These were multi-token, teacher-forced prompts, not single-token prompts; source attention is noncausal. No generation accuracy is established.
- Two prior failed launches are retained (key-position parse bug; position_embedding drawn from wrong file). Binding evidence: /home/ai-conceptions/workspace/springboard/runs/integrated_brain/20260917T121607Z_9d8a9c7f/report.json.
- Training history of the adapter matrices has not been independently verified; successful checkpoint binding is not proof of training provenance.
