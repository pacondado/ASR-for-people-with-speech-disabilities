# Linux compatibility report: Whisper LoRA memory use on a 16 GB RTX 5080
 
*Report by [@codeman101](https://github.com/codeman101), first published in
[issue #2](https://github.com/pacondado/ASR-for-people-with-speech-disabilities/issues/2)
on 29 December 2026. Reproduced here in the author's own words.*
 
---
 
On a Linux system with a GeForce RTX 5080, I used Codex to prepare and run four isolated checks of your [model loader and adapter wrapper at 7f8f027](https://github.com/pacondado/ASR-for-people-with-speech-disabilities/blob/7f8f02701d653388338ba18aaa8297aec643d5c4/src/train/whisper_lora_finetune/whisper_finetune/modeling.py). Each completed one forward pass and one AdamW update with finite adapter gradients and a measured weight change.
 
| Model | Batch | Peak allocated MiB during update | Peak reserved MiB during update |
|---|---:|---:|---:|
| small | 1 | 1,834 | 1,922 |
| medium | 1 | 5,272 | 5,360 |
| medium | 2 | 7,476 | 7,754 |
| large-v3 | 1 | 9,844 | 10,542 |
 
I used pretrained safetensors weights, Python 3.12.16, PyTorch 2.8.0+cu128, Transformers 4.56.2 and PEFT 0.17.1. All models used FP32 with LoRA rank 16, alpha 32, dropout 0.05, q_proj and v_proj, and a learning rate of 6e-5. The synthetic two-second chirp was padded to 3,000 frames with six fixed decoder labels. Batch two duplicated it. Large-v3 used 128 mel bands and an 11,100 MiB allocator cap.
 
Peak memory was measured with `torch.cuda.max_memory_allocated()` and `max_memory_reserved()` after resetting the peaks before the training forward pass. Each run used a fresh process with the model and input tensors on CUDA. The update included the backward pass and the optimizer step.
 
These are single-step PyTorch observations on a 16 GB card. Longer labels, gradient accumulation, generation and evaluation can change memory use. I did not test the full training pipeline, speech accuracy or real voices. The figures may help inform a Linux compatibility note, with the limitations above.
