"""Fit and population events for the recorder bound to the current search."""
from contextlib import contextmanager
from contextvars import ContextVar


_history = ContextVar('epde_candidate_history', default=None)
active_history = _history.get


@contextmanager
def capture(history):
    token = _history.set(history)
    try:
        yield
    finally:
        _history.reset(token)


def set_epoch(number):
    history = active_history()
    if history is not None:
        history.epoch = number


def offer(system, source):
    history = active_history()
    if history is not None:
        history.offer(system, source)


def fitted(system, source):
    history = active_history()
    if history is not None:
        history.fitted(system, source)


def outcome(system, action, source):
    history = active_history()
    if history is not None:
        history.outcome(system, action, source)


def link_variant(parent, variant):
    history = active_history()
    if history is not None:
        history.link(parent, variant, same_fit=False)


def link_copy(original, copied):
    history = active_history()
    if history is not None:
        history.link(original, copied, same_fit=True)
