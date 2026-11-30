# py50-streamlit

![py50_full.png](py50-streamlit/img/py50_full.png)

# py50: Generate Dose-Response Curves

[![py50](https://img.shields.io/pypi/v/py50.svg?label=py50&style=flat)](https://pypi.org/project/py50/)
[![DOI](https://zenodo.org/badge/716929963.svg)](https://zenodo.org/doi/10.5281/zenodo.10183912)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_red.svg)](https://py50-app.streamlit.app)

## Summary

The py50-streamlit application can be found here: https://py50-app.streamlit.app

The aim of this repository is to make py50 more accessible to those who may not be comfortable with coding.
As such, py50 has been converted into a Streamlit web application. Many of the same functions have been ported
over to the application, now powered by **py50 1.3.0** — including relative/absolute IC50 and pIC50 calculation,
single/multi/grid dose-response curve plotting, statistical testing with publication-ready figures (box, bar, violin,
swarm, strip, boxen, and the new **`Plots.pointplot()`** point plot), and interactive SMILES molecule drawing.

For anyone interested in the specifics of the py50 code, the repository can be found [here](https://github.com/tlint101/py50).

**NOTE:** It takes more time for me to update py50-streamlit. As such, more features and updates will be implemented
with the Python bindings before the web application. For those interested in updates and features, please follow the
main py50 repository [here](https://github.com/tlint101/py50).

## Local Development

This project uses [uv](https://docs.astral.sh/uv/) for Python environment and dependency management (Python 3.12).

```bash
# Install dependencies into a local virtual environment
uv sync

# Run the Streamlit application
uv run streamlit run py50-streamlit/py50-streamlit.py
```

## Future Work

Additional features are being implemented alongside ongoing py50 releases. Current "To-Do" items for py50-streamlit:

- [x] Refactor code for application maintainability
- [x] Upgrade to py50 1.3.0 and add `Plots.pointplot()` support
- [ ] Add replicate error-bar support for Grid Plot (`PlotCurve.grid_curve_plot()`) once supported in `py50`

## Citation

If you are interested in citing the project, I have generated a DOI link for the main py50 repository using Zenodo here: [![DOI](https://zenodo.org/badge/716929963.svg)](https://zenodo.org/doi/10.5281/zenodo.10183912)

Thanks for your interest!
