# Test report
## Run
- `pytest`: 10 passed (reproducibility, metrics, slate uniqueness, invalid settings).
- Notebook: all cells executed locally, including the app launch cell.
- Gradio app: launched, default simulation run in headless Chromium.
- Showcase at 1280px and 375px: controls operated, no console errors, overflow or broken images. axe-core at 375px session: no violations.

## Not run
Google Colab, a clean-environment install, Windows or macOS, CSV download click, app on a phone, other browsers, screen readers, live deployment.

## Note
The Colab cell clones the GitHub repository, so it works only after these files are pushed there.
