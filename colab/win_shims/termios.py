# Import-only shim for running google-colab-cli headlessly on native Windows.
TCSADRAIN = 1
TCSANOW = 0
TCSAFLUSH = 2


def _unsupported(*a, **k):
    raise OSError("termios shim: real terminal control is not available on Windows")


tcgetattr = _unsupported
tcsetattr = _unsupported
tcdrain = _unsupported
tcflush = _unsupported
tcsendbreak = _unsupported
tcflow = _unsupported


class error(Exception):
    pass
