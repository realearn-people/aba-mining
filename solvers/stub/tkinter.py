"""Empty stand-in for tkinter: MS-DIS imports it only for its optional drawing window."""
def __getattr__(name):
    if name.startswith('__'): raise AttributeError(name)
    return type(name, (), {})
