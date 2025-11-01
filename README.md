# Toy_llm
A tiny GPT-style LLM for pedagogical purposes.


Quick start (example - up steps and play with params to get reasonable output).
1) Put some training text in `input.txt` (or use the default sample text)
2) Train:          python mini_gpt.py --steps 10000 --device cpu --block_size 64 --batch_size 64
3) Generate text:  python mini_gpt.py --generate --start "Once upon a " --tokens 600 --temperature 0.7 --top_k 40  

