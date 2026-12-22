# Deploy SolarSense for free

## Run locally

Run `uv sync`, then `uv run streamlit run app.py`.

The dashboard uses local files in `data/processed/` when available; otherwise, it uses the simulated bundle in `demo_data/`.

## Streamlit Community Cloud

Use the free tier at https://share.streamlit.io. Select this public repository, branch `main`, main file `app.py`, and Python 3.12.

The deployed app requires `pages/`, `demo_data/`, `requirements.txt`, and `runtime.txt`.

## Important limitation

SolarSense simulates a hypothetical plant near Bhadla. Its outputs are not measured plant data or verified real-world savings.