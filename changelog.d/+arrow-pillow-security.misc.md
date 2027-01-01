Updated AutoGluon and raised the PyArrow and Pillow dependency floors to pick up
security fixes on Python 3.11 and newer. Python 3.10 installations continue to use
compatible releases, which still have outstanding advisories.
Models trained with AutoGluon 1.5.0 need to be retrained before serving with 1.6.4.
