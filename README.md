# Regenerative racing suspension simulator

One corner of a car with a hydraulic regenerative damper and a nitrogen accumulator.

## Files
- `regen_suspension.py`: the simulation (unchanged). Also a command-line tool.
- `streamlit_app.py`: the Streamlit front end. It only imports the simulation.
- `requirements.txt`: `streamlit` and `matplotlib`.

## Run locally
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud
1. Put these three files at the root of a GitHub repository.
2. In Streamlit Community Cloud choose "New app", pick the repository and branch, and set the main file path to `streamlit_app.py`.
3. In the advanced settings choose Python 3.9 or newer.

## Vercel
Streamlit needs a server that keeps running, which Vercel's serverless platform is not designed for (check Vercel's current documentation). For Vercel, use the web version: put `index.html` alone in a repository and import it as a static site. No build command or framework is needed.
