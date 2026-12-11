"""__NAME__: Python library generated with Skeleton.

Design patterns, declared where they are used:
- Registry (registry.py): data generators and models are registered by name and built from the config.
- Strategy (data.py): each generator is an interchangeable way to produce a series.
- Template Method (model.py): Lightning calls the hooks (training_step, ...) in a fixed order.
- Facade (train.py, tune.py): one function per use case hides data, model and trainer wiring.
- Configuration as dependency injection (conf/, Hydra): the config decides which objects are built.
"""

__version__ = "0.1.0"
