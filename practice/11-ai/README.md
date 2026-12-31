# Learning and simulation

A neural operator that guesses solutions, and a solver that finds a hidden source. The theory is in the lesson at https://vinhdxnguyen.github.io/Learning-GPU/#surrogates

## Run

    python3 -m venv ~/gpu && . ~/gpu/bin/activate
    pip install numpy scipy jax          # CPU. For an NVIDIA GPU: pip install "jax[cuda13]"
    python inverse_heat.py
    python learned_start.py

## Checked

Both scripts run on the CPU with JAX. The same files use a GPU if JAX finds one.

## Change it

1. Train with 200 and with 5000 cases. How does the error fall?
2. Add the residual to the loss. Does CG now save more iterations?
3. Use only 16 sensors in `inverse_heat.py`.
