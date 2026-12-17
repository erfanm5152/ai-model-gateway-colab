# Hugging Face CPU verification

This check extracts and runs the FastAPI service embedded in the notebook. It loads a deterministic, randomly initialized 24-dimensional BERT into CPU memory and sends in-process HTTP requests through FastAPI's test client. It creates the fixture in a temporary directory and runs offline. The fixture measures HTTP behavior and local inference timing for this workload.

Use a Python 3.13 virtual environment. The first two commands install the verified CPU-only PyTorch and the remaining dependencies. Run these commands from the project root.

    python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0
    python -m pip install -r benchmarks/hf-cpu/requirements.txt
    python benchmarks/hf-cpu/smoke_hf.py --notebook AI_Model_Gateway_Colab.ipynb

Pass --output to save a fresh summary. Pass --threads and --runs to control the workload. The bundled JSON and figure describe one two-thread run with 15 warm requests. Local timing varies with the hardware and runtime. The smoke check verifies health, model discovery, normalized batched embeddings, Base64 output and expected error responses.
