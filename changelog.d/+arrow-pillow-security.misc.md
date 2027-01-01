Updated AutoGluon, PyArrow, and Pillow to pick up security fixes. The full app and
Arrow-backed SDK extras now require Python 3.11 or newer. The standalone MCP CLI and
base SDK still support Python 3.10.
Models trained with AutoGluon 1.5.0 need to be retrained before serving with 1.6.4.
